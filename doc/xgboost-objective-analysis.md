# XGBoost Objective 源码分析与后端适配指南

本文介绍 XGBoost 的 objective（目标函数）负责什么、如何参与训练和预测、主要数据结构和接口、现有目标函数的实现家族，以及 CPU/CUDA/SYCL 的实际代码路径。最后给出为新计算后端适配 objective 的具体工作清单。

主要源码入口：

- 接口：`include/xgboost/objective.h`、`include/xgboost/task.h`、`include/xgboost/gradient.h`
- 目标注册/创建：`src/objective/objective.cc`
- 训练与预测调用：`src/learner.cc`
- 回归/二分类：`src/objective/regression_obj.cu`、`regression_loss.h`、`regression_param.h`
- 多分类：`src/objective/multiclass_obj.cu`、`multiclass_param.h`
- 排序：`src/objective/lambdarank_obj.cc/.cu/.cuh`
- Quantile、Hinge、AFT、生存：`src/objective/quantile_obj.cu`、`hinge.cu`、`aft_obj.cu`
- 初始截距：`src/objective/init_estimation.h/.cc`
- 后端通用计算：`src/common/transform.h`、`src/common/linalg_op.h`
- SYCL 计算入口：`plugin/sycl/common/linalg_op.h/.cc`

后端设备管理和 `Context` 的整体边界见[设备管理分析](xgboost-device-management.md)；梯度容器及主机/设备向量见[HostDeviceVector 分析](xgboost-host-device-vector.md)。

---

## 1. Objective 是什么

假设模型给一位客户打了 2 分。这个分数是金额、概率，还是用于排序的分数？知道客户的真实结果后，下一棵树应当怎样修正这个分数？这两个问题由 **Objective（目标函数）** 回答。`objective` 是配置项，`binary:logistic` 是可选的注册名，[`ObjFunction`](../include/xgboost/objective.h) 是 C++ 抽象基类。比如 `reg:squarederror` 创建的是 `RegLossObj<LinearSquareLoss>`；`SquaredLossRegression` 是注册宏的标识符，并非实现类名。

**快速阅读**：第 1–2 章用一轮二分类训练解释数据如何流动；第 3–4 章讲接口和不同任务；第 5–7 章用于定位后端代码、设计插件并验证结果。

训练时，损失函数衡量预测错了多少。树模型需要更具体的信息：把分数稍微提高一点，损失会如何变化？对每个样本的每个输出，Objective 通常计算：

- **梯度 `g`**：损失对当前原始分数的一阶导。`g < 0` 表示小幅提高分数有助于降低损失，`g > 0` 则相反。
- **二阶信息 `h`**：梯度随分数变化的快慢。它帮助估算修正幅度。源码也会使用近似值、代理值或数值下限，并非所有 `h` 都是严格的二阶导。

然后 GradientBooster/TreeUpdater 使用 `(g,h)` 决定分裂增益和叶子权重。Objective 通常不负责建树，也不决定 histogram 数据格式；它负责损失/任务语义、梯度构造、输出变换、初始截距和默认评估指标等。

典型例子：

- `reg:squarederror`：raw margin 就是回归值，梯度为 `pred-label`，Hessian 常数为 1；
- `binary:logistic`：先由 margin 算出概率，再用概率表达损失对 **margin** 的导数；
- `multi:softprob`：一行预测包含多个类别分数，经 softmax 变成概率分布，并输出各类梯度对；
- `rank:ndcg`：基于同一 query/group 内排序关系生成 LambdaRank 梯度。

### 1.1 新手术语：raw margin、prediction、label、gradient

| 术语 | 在 XGBoost 中的意思 | 例子 |
|---|---|---|
| label / 标签 `y` | `DMatrix::Info()` 中用户提供的训练目标值 | 回归目标值 `12.5`；二分类标签 `0/1`；排序相关性等级 |
| raw margin / margin | Booster 当前给每行、每个输出组累加得到的**模型原始分数**，也称 raw prediction。它由初始化分数和树贡献组成；若数据提供逐行 `base_margin`，该值作为该行的初始化分数，否则使用由 `base_score` 转成 margin 的全局初值。它尚未必转换成概率或目标量纲 | binary logistic 的 margin `2.0` 不是概率；通过 sigmoid 后约为 `0.881` |
| `preds` 输入 | Learner 在当前迭代开始前调用 `PredictRaw` 得到的 raw margin 缓存；不是原始特征，也通常不是用户最终看到的值 | `binary:logistic` 的 `GetGradient` 收到 margin，再在内部做 sigmoid 得到概率用于损失导数 |
| prediction / 预测值 | 需要按场景区分 raw prediction 与 transformed prediction。训练时 objective 收到 raw prediction；普通用户预测通常经过 `PredTransform` | logistic 返回概率；平方误差回归通常 identity 变换 |
| gradient `g` | 损失对当前 raw margin 的一阶导，告诉训练器预测该往哪个方向调整 | 平方误差下常为 `margin - label` |
| Hessian `h` | 损失对 raw margin 的二阶导或可用近似，描述局部曲率，影响分裂增益和叶子步长 | 平方误差常为 `1`；logistic 使用概率相关的曲率并设置数值下限 |
| `GradientPair` | 一条训练位置的 `(g,h)` 二元组 | 每个样本/输出目标有一个 gradient pair |
| `base_score` / intercept | 全局起点，可以每个输出一个值。由用户指定或根据训练数据估计；Learner 通过 `ProbToMargin` 将其转换到内部 margin 空间 | logistic `base_score=0.5` 转换成 margin `0` |
| `base_margin` | 数据集逐行、逐输出提供的 margin 起点。预测器发现它非空时，将它复制到初始 raw prediction，而不使用全局 `base_score`；之后再累加树贡献 | logistic `base_margin=0.5` 是 margin，对应概率约 `0.622`，不是概率 `0.5` |
| `weight` | 样本对训练的影响程度，常规逐样本损失未提供时取 1。排序通常按组给权重 | 同一条样本权重翻倍，普通 logistic 的 `g` 和 `h` 同时翻倍 |

本文的 `margin`、`raw margin`、`raw prediction` 指同一个量 `m`。以普通加法树模型为例，`m = 初始化分数 + 已有树对该输出的贡献之和`。初始化分数在有 `base_margin` 时取对应行的值，否则取转换后的全局 `base_score`。第一轮尚无树，起点就是当前分数。二分类的 `m` 可取任意实数，概率 `p` 则在 0 到 1 之间。`GetGradient` 不再重复加 base score 或 base margin。可对照 [Learner 截距处理](../src/learner.cc#L377-L480) 和 [预测缓冲区初始化](../src/predictor/predictor.cc#L64-L90)。

所以 `raw margin` 不是另一份输入数据，也不是梯度；它是树模型目前对样本给出的分数。Objective 读取该分数与标签，算出 `(g,h)`；这些数值交给 booster/updater 建下一轮模型。

### 1.2 一个具体例子：二分类 logistic

假设一行的标签是 `y=1`，当前模型 raw margin 是 `m=2`：

1. Learner 把 `m` 作为 `preds` 传给 `GetGradient`。
2. objective 用 sigmoid 算概率 `p = 1 / (1 + exp(-m)) ≈ 0.881`。
3. binary logistic 的逐样本梯度约为 `g = p - y ≈ -0.119`，Hessian 约为 `h = p(1-p) ≈ 0.105`（实现会带稳定数值处理和样本权重）。
4. 写入输出 `GradientPair(g,h)`；booster/updater 按所有样本的梯度统计训练树。
5. 用户普通预测时，模型得到新的 raw margin 后，`PredTransform` 再将其转换为概率；`output_margin=true` 则返回 raw margin。

这里求导的量是二分类对数损失 `L = -y·log(p) - (1-y)·log(1-p)`。把 `p = sigmoid(m)` 代入后，才有 `dL/dm = p-y`。若误把概率 `0.881` 当原始输入，内部会再做一次 sigmoid，得到约 `0.707`，整轮梯度都会改变。

### 1.3 两条样本如何决定一片叶子的分数

仍用 `binary:logistic`。固定 `base_score=0.5`，不给 `base_margin`，`scale_pos_weight=1`。第一轮两条记录的 `m` 均为 0。假设它们落在同一片叶子：

| 行 | 标签 y | 权重 w | 概率 p | g = w(p-y) | h = wp(1-p) |
|---|---:|---:|---:|---:|---:|
| 0 | 1 | 2 | 0.5 | -1 | 0.50 |
| 1 | 0 | 1 | 0.5 | +0.5 | 0.25 |

`GetGradient` 写出 **2 行 × 1 列**的 `GradientPair` 矩阵：`[(-1, 0.5), (0.5, 0.25)]`。此时还没有把两行相加，因为建树代码需要按不同特征尝试把两行分开。

树更新器按候选节点聚合 `G = Σg = -0.5`、`H = Σh = 0.75`。同一叶子给两行增加相同分数 `s`。在只有 L2 正则化（惩罚过大的叶分数）的简化情形下，局部损失变化约为 `G·s + (H+λ)·s²/2`，最小值在 `s = -G/(H+λ)`。取 `reg_lambda=1`、`min_child_weight=0`、`reg_alpha=0`、`max_delta_step=0`，得到 `s≈0.286`。若学习率为 `0.3`，这棵树贡献约 `+0.086`，下一轮两条记录的概率约为 `0.521`。这是固定叶子归属的演算，不是说实际一定不分裂。

若尝试分裂，更新器对左右子集分别汇总 `(G,H)`，比较拆分前后的收益，再决定是否分裂。`g` 和 `h` 因而同时服务于**选分裂点和算叶值**。实际约束见 [`CalcWeight` / `CalcGain`](../src/tree/param.h)。`Metric` 则另外计算例如 logloss 的评估值，不能拿这个标量替代每行的梯度对。

---

## 2. 一轮训练和预测中的位置

一轮标准训练在 `src/learner.cc` 的 `LearnerImpl::UpdateOneIter` 中大致如下：

```text
Learner::UpdateOneIter
  ├─ FitIntercept / 初始化模型参数（需要时）
  ├─ PredictRaw：booster 产生 raw margin
  ├─ ObjFunction::GetGradient(predictions, MetaInfo, iteration)
  │    └─ 输出 GradientPair(g, h)
  └─ GradientBooster::DoBoost(DMatrix, gradients, objective)
       └─ 树模型调用 TreeUpdater 建树/更新树
```

更具体地说，输入不是由 Objective 自己从 DMatrix 读取所有内容，而是 Learner 先组织传入：

| `GetGradient` 参数 | 数据来源 | 对 objective 的意义 |
|---|---|---|
| `preds` (`HostDeviceVector<float> const&`) | `prediction_container_` 缓存；由 `PredictRaw(train, ...)` 计算。首次训练会含 base margin/base score，后续还包含之前 boosting rounds 的模型分数 | 当前模型对每个 row/output 的 raw margin；常见布局是 row-major 展平，具体 shape 由 Learner 模型输出组和 objective 的 `Targets` 协调 |
| `info` (`MetaInfo const&`) | 训练 DMatrix 的 `Info()` | labels、weights、group pointer、survival bounds、feature/target metadata 等；目标函数只用其任务所需字段 |
| `iter` | 当前 boosting iteration | 用于只在首轮验证标签、按轮改变采样/随机逻辑或 objective 特有迭代行为 |
| `out_gpair` | Learner 的梯度矩阵成员 `gpair_.gpair` | objective 负责填充每个 row/output 的 `(g,h)`；Learner 预先设置 `(num_rows, OutputLength)`，objective 可进一步设置设备、校验/reshape |

简化理解，特征 `X` 通常已由 Booster/TreeUpdater 通过 DMatrix 用于模型预测或建树；Objective 在一次 `GetGradient` 调用中主要接收**预测分数和目标元信息**，不会再次从文件读取 `X`。排序 objective 另用 `group_ptr_` 分组；AFT 使用上下界；多分类用类别标签与 `num_class`；样本权重参与每行损失缩放。

### 2.1 顺着一次 `GetGradient` 看每个数组

在 [Learner 的训练调用点](../src/learner.cc#L1118-L1155)，`predt->predictions` 来自预测缓存，`train->Info()` 来自数据集。下面是[接口原型](../include/xgboost/objective.h#L41-L51)：

```cpp
virtual void GetGradient(HostDeviceVector<float> const& preds, MetaInfo const& info,
                         std::int32_t iter, linalg::Matrix<GradientPair>* out_gpair) = 0;
```

`void` 表示函数不通过返回值交付结果；它把结果写入调用者提供的 `*out_gpair`。以 [`RegLossObj<Loss>::GetGradient`](../src/objective/regression_obj.cu#L145-L197) 为例：

1. `CheckRegInputs` 检查行数、权重长度和标签元素数；`iter == 0` 时 `ValidateLabel<Loss>` 进一步检查标签值域。其他目标的形状规则不同。
2. `SetDevice` 和 `Reshape` 准备输出。`N` 为样本数，`K` 为每行原始分数个数。该模板按 `idx = i*K+j` 取第 `i` 行第 `j` 个分数；CPU 路径按连续区块划分工作，设备路径通常每个工作项处理一个位置。
3. `Loss::PredTransform` 在局部变量上变换当前分数；平方误差直接使用 `m`，logistic 算 `sigmoid(m)`。输入缓存仍保存 `m`。
4. 取 `weights[idx / K]` 或默认值 1。这个模板仅在 `label == 1.0f` 时乘 `scale_pos_weight`。写入 `GradientPair{w * g, w * h}`，其中 logistic 的 `h` 在乘权重前取 `max(p*(1-p), 1e-16)`。
5. [Learner](../src/learner.cc#L1324-L1336) 把写好的 `gpair_.gpair` 连同所属 `GradientContainer` 交给 `DoBoost`。树更新器把第 `i` 行梯度与特征页第 `i` 行对齐；按特征分箱累加的是梯度对，不是概率或标签。

| 任务 | 标签或其他监督信号 | `preds` 元素数 → 梯度矩阵 | 普通预测输出 |
|---|---|---|---|
| 平方误差 / 二分类 | 每行一个标签 | `N → N×1` | 回归值 / 正类概率 |
| K 类分类 | 每行一个整数类别，非独热向量 | `N*K → N×K` | `softprob` 每行 K 个概率；`softmax` 每行一个类别编号 |
| K 目标平方误差 | 每行 K 个标签，权重按行共享 | `N*K → N×K` | 每行 K 个回归值 |
| K 个分位数 | 每行一个标签，配置 K 个 alpha | `N*K → N×K` | 每行 K 个按序排列的估计值 |
| 排序 / AFT | 相关性和组边界 / 生存时间上下界 | `N → N×1` | 排序分数 / 时间尺度预测 |

例如 2 行、3 类时，`preds` 的 6 个分数按行展开，输出是 6 对 `(g,h)`，不是 2 个类别编号，也不是每行一张 `3×3` 矩阵。多分类实现采用每类单独的曲率近似。有些自定义训练路径还可传 `value_gpair`，常规 `GetGradient` 只写 `gpair`。

### 2.2 初始化、评估和预测分别返回什么

以下入口处理的都是模型分数，但调用目的不同。普通预测和评估先复制 raw 缓存，再对副本做变换，避免影响下一轮训练。见 [Learner 的评估和预测分支](../src/learner.cc#L1159-L1269)。

- **初始化**：`InitEstimation` 根据标签等估计全局 base score/intercept；`ProbToMargin` 将用户语义上的 base score 转成内部 raw margin。逐行 `base_margin` 则由 Predictor 用作行级起点，不经过这里对全局 base score 的转换。
- **训练**：`GetGradient` 把 raw predictions 和 `MetaInfo` 转成梯度容器。
- **评估**：`LearnerImpl::EvalOneIter` 先获取 raw prediction，再调用 `EvalTransform`，最后交给 Metric。某些 metric 需要概率，另一些需要 raw score；目标函数可覆写评估变换。
- **用户预测**：用户请求非 margin 输出时，`LearnerImpl::Predict` 调用 `PredTransform`；请求 `output_margin=true` 时不变换。
- **自定义梯度**：`BoostOneIter` 可由用户传入梯度；此时 objective 的 `GetGradient` 不负责产生这一轮梯度，但 booster 仍可能用 objective 的其他语义。

Objective 的输出会影响 Learner 的任务类型、目标数、默认指标、base score，以及 booster/tree 对分类/回归等任务的配置。

---

## 3. 核心接口和数据结构

### 3.1 `ObjFunction`

定义于 `include/xgboost/objective.h`，继承 `Configurable`，保存非 owning 的 `Context const* ctx_`。主要接口：

| 接口 | 含义 | 典型调用时机 |
|---|---|---|
| `Configure(args)` | 解析 objective 自身参数 | Learner 配置/参数变更时 |
| `SaveConfig(Json*) const` / `LoadConfig(Json const&)` | 从 `Configurable` 继承；写入名称、参数和必要状态，加载后恢复行为 | 保存、加载、初始化时复制目标配置 |
| `GetGradient(preds, info, iter, out_gpair)` | 将 raw prediction、标签和附加信息转换为梯度/Hessian | 每轮训练 |
| `DefaultEvalMetric()` | 给出默认 Metric 名称 | 用户未显式指定 metric 时 |
| `DefaultMetricConfig()` | 给默认 metric 提供与 objective 一致的参数配置 | 初始化默认 metric |
| `PredTransform(preds)` | 将模型 raw margin 转换为用户预测值 | 普通 predict 输出 |
| `EvalTransform(preds)` | 将 raw prediction 转换为 metric 所需形式；默认转发到 `PredTransform` | EvalOneIter |
| `ProbToMargin(base_score)` | 把概率/目标值形式 base score 转成内部 raw margin | base_score 配置/初始化 |
| `InitEstimation(info, base_score)` | 从数据估算初始化截距 | 模型首次初始化 |
| `Task()` | 返回任务类型及 Hessian 特性 | 初始化 `LearnerModelParam`、配置 booster |
| `Targets(info)` | 返回该 objective 支持的目标数；默认拒绝多输出 | 输出矩阵形状推导 |
| `Ctx()` | 读取创建时传入的上下文 | 设备、线程、随机种子等需求 |
| `Create(name, ctx)` | 按注册名称创建目标函数并注入 context | Learner 配置或模型加载 |

`ObjFunctionReg` + `XGBOOST_REGISTER_OBJECTIVE(UniqueId, Name)` 把名称（如 `reg:squarederror`）注册到 dmlc registry。`Create` 查找名称、创建对象并设置 `ctx_`。

### 3.2 `ObjInfo`

`include/xgboost/task.h` 中的 `ObjInfo` 包含：

- `task`：Regression、Binary、Classification、Survival、Ranking 或 Other；
- `const_hess`：目标函数是否具有常数 Hessian，可供训练/近似算法做优化。

该信息由 objective 返回，不作为独立用户模型参数序列化；加载模型后可从 objective 恢复。

### 3.3 梯度与预测数据

- `preds` 是 `HostDeviceVector<float>`，Objective 接收的值是 **raw margin**，通常还未经过 sigmoid/softmax/exp 等输出变换。
- `MetaInfo` 提供 `labels`、`weights_`、`group_ptr_`、生存上下界、base margin 等任务信息。
- `out_gpair` 是 `linalg::Matrix<GradientPair>*`。调用 objective 前 Learner reshape 成 `(num_rows, output_length)`；objective 可按 `ctx_->Device()` 设置输出设备和矩阵形状。
- `GradientPair` 是单个 `(grad, hess)`；`GradientContainer` 持有普通训练梯度矩阵及可选的叶值梯度矩阵，供后续 booster 使用。
- Objective 可有私有参数与辅助 buffer，例如 `RegLossParam::scale_pos_weight`、`SoftmaxMultiClassParam::num_class`、Quantile alpha 向量、LambdaRank cache。

### 3.4 初始截距基类

`src/objective/init_estimation.h/.cc` 定义两种辅助基类：

- `FitIntercept`：按配置创建临时目标对象，用零预测调用其 `GetGradient`，再由 `tree::FitStump` 做一次基于梯度的截距估计，最后执行 `PredTransform`。因此梯度代码可能在正式首轮计算前就被调用，不能假设 `iter == 0` 只出现一次。
- `FitInterceptGlmLike`：使用普通或加权样本均值初始化截距；适合 GLM 风格目标。

具体 objective 可覆写 `InitEstimation`，例如多分类按类别频率初始化，Quantile regression 按各 quantile 初始化，expectile 使用专用计算。

---

## 4. 目标函数实现家族

### 4.1 回归和二分类损失模板

`src/objective/regression_loss.h` 把损失数学和执行包装分开。Loss 类型提供静态 `PredTransform`、`FirstOrderGradient`、`SecondOrderGradient`、标签校验、`ProbToMargin`、名称和默认 metric；`RegLossObj<Loss>` 负责共同的参数、校验、数据访问和梯度循环。

常见注册项包括：

- `reg:squarederror`、`reg:linear`；
- `reg:squaredlogerror`；
- `reg:pseudohubererror`；
- `reg:logistic`、`binary:logistic`、`binary:logitraw`；
- `reg:gamma`、`count:poisson`、`reg:tweedie`；
- `reg:expectileerror`、`reg:absoluteerror`；
- `survival:cox`。

它们虽然共享部分实现，并不意味着数学路径和后端支持完全相同。例如 Cox regression 为排序/累积型主机实现；很多逐元素回归损失可走通用 element-wise transform。

### 4.2 多分类

`SoftmaxMultiClassObj` 用 `num_class` 参数定义输出类别数。`GetGradient` 对每行 logits 做 softmax，按标签产生每类梯度/Hessian；`PredTransform` 可输出类别 id 或概率，`EvalTransform` 始终生成概率以匹配多分类 metric；`InitEstimation` 根据类别频率生成初始 margin。

输出形状为 `(num_rows, num_class)`，需校验标签是 `[0,num_class)` 内的整数、权重长度与行数相符。

### 4.3 Quantile、Hinge、AFT

- **Quantile regression**：`alpha` 参数定义多个 quantile；输出目标数随 alpha 数变化；梯度使用平滑 surrogate/majorization，预测变换按行排序以保持 quantile 不交叉；初始化计算每个 alpha 的分位数。
- **Hinge**：二分类 hinge-style surrogate，predict transform 将 margin 转成 0/1。
- **AFT survival**：使用 lower/upper bound 和选择的概率分布计算 gradient/Hessian；普通预测把 log-scale margin 指数变换，EvalTransform 则保留 raw prediction，因为对应 metric 需要 raw scale。

### 4.4 排序 LambdaRank

`LambdaRankObj` 的输入含 query group 边界、组权重和排序分数。它维护 ranking cache（排序索引、discount、IDCG 等），按组构造 pairwise Lambda gradient；NDCG、MAP、Pairwise 派生类提供不同的 delta/metric 语义。无偏排序还维护 position bias 参数和迭代状态。

该类强调一个后端适配常见难点：输入不是独立逐行可计算；分组、排序、pair 采样、cache 和规约都是算法组成部分。当前 CUDA 有专门实现；SYCL 路径在部分 LambdaRank 梯度实现中明确把 device 设为 CPU 并访问 host spans，因此属于 CPU fallback，而非 SYCL kernel。

---

## 5. CPU/CUDA/SYCL 实现方式对比

### 5.1 “同一个 .cu 文件”并不表示每个目标函数都有 GPU kernel

一部分 objective 源文件使用 `.cu`，并配有同名 `.cc` wrapper：

- 开启 CUDA 时将 `.cu` 作为 CUDA 编译单元编译；`.cc` 通常只提供 registry file tag，避免再包含实现；
- 未开启 CUDA 时 `.cc` 通过 `#include "...cu"` 将同一实现作为普通 C++ 编译。

SYCL 构建在 `src/CMakeLists.txt` 中排除 regression/hinge/quantile/multiclass 的 `.cc` wrapper，再由 `plugin/CMakeLists.txt` 把这些 `.cc` 加到 `plugin_sycl`，通过 `icpx -fsycl` 编译。这样共享目标函数代码中的 `Transform`、`ElementWiseKernel`、`DispatchDevice` 可在 SYCL 编译时走插件分支。并非每个 objective 都有独立 SYCL 源文件。

### 5.2 按目标函数观察后端路径

| 目标函数/实现 | CPU | CUDA | SYCL 当前代码路径 |
|---|---|---|---|
| Regression/Binary 逐元素损失 | `common::Transform` 或 host parallel loop | 通用转换分发到 CUDA kernel/Thrust/线性代数 kernel | 共享 `.cu` 实现经 SYCL 编译；通用 `Transform`/`linalg_op` 调用 SYCL 插件 kernel |
| Multiclass softmax | CPU linalg/softmax 循环 | CUDA 分支及 device view | label validate 走 `sycl::linalg::Validate`，逐元素计算走 SYCL `ElementWiseKernel`；FP64 能力经 `DeviceFP64` 选择设备 |
| Quantile | host quantile/统计路径 | 有 CUDA 分段 quantile/设备路径 | 大部分 GetGradient/transform 使用通用 Transform/linalg；InitEstimation 中显式 CUDA 分支之外走 host quantile 逻辑，不等于全流程在 SYCL 加速 |
| Hinge | host elementwise | CUDA 分发 | 共享实现使用通用 `ElementWiseKernel`/`Transform`，随 SYCL TU 编译可走 SYCL |
| AFT | `common::Transform` 主机路径 | 通过设备变换路径执行 | `aft_obj.cc` 不在 SYCL 插件接管的四个编译单元中。仅凭使用 `Transform` 不能断言有 SYCL 内核或自动回退，需单独验证或显式适配。 |
| Cox regression | 排序/累积梯度直接使用 host vectors | 不是通用 GPU elementwise 路径 | 仍然走 CPU host 实现，SYCL 配置不代表它被搬到设备 |
| LambdaRank | query/group 粒度的 CPU 并行实现 | `lambdarank_obj.cu/.cuh` 有专门 CUDA pair/rank kernel | 多个派生实现检测 CUDA；SYCL 时显式使用 CPU `HostSpan`/CPU 输出，属于回退 |

表格描述源码实际路径，不代表所有功能已通过同等覆盖的设备测试。选择 `device=sycl` 只允许 SYCL 分支被调用；没有 SYCL kernel 的 objective 仍可在 host 回退，或者因数据/格式限制不支持。

---

## 6. Objective 的统一接口与后端执行边界

Objective 接口统一的是**数学与生命周期契约**：给定 raw prediction 与 `MetaInfo`，产生 gradient pair；需要时提供预测变换、base-score 变换、初始化估计、任务/目标数和默认 metric。

执行并没有被 `ObjFunction` 统一封装成通用设备队列：

- 逐元素目标函数倾向使用 `common::Transform`、`linalg::ElementWiseKernel` 和 `TensorView`。这些共享入口按 `DeviceOrd`/编译单元选择 CPU、CUDA、SYCL 实现，是最容易复用的路径。
- CUDA 专用目标逻辑直接调用 `CUDAContext`、Thrust/CUB 或 `.cu` kernels。
- SYCL 通过共享运算接口进入 `plugin/sycl/common/`，由插件从 `DeviceManager` 取得队列。没有设备实现时要检查具体分支，有的回到 CPU，有的会报错。
- `GetGradient` 会写 `out_gpair`，通常需先 `SetDevice(ctx_->Device())` 并设置正确的 `(rows, targets)` 形状。标签、权重和辅助参数可能需要 `SetDevice` / device view。
- 复杂 objective 可含分组规约、排序、扫描、随机抽样或全局统计，不能只把逐元素 lambda 加 `XGBOOST_DEVICE` 就算完成适配。

因此，接口统一可让 Learner 不关心损失细节；后端 kernel/计算并未自动统一。调用点的 dispatch、编译 TU、数据布局和 objective 实现共同决定是否真正跑在设备上。

---

## 7. 新后端适配 Objective 的工作清单

### 7.1 确定能力范围和复用策略

先把目标函数按计算形态分类：逐样本/逐目标的 elementwise、分组排序、全局归约/初始化统计、特殊输出变换。逐元素目标通常优先复用 `Transform`/`ElementWiseKernel`；排序、分段扫描、全局归约应设计新后端算法或接受明确 CPU fallback。

同时逐个列出要支持的 objective 名称与功能：训练梯度、label validation、InitEstimation、PredTransform、EvalTransform、ProbToMargin、默认 metric config。不要笼统宣称“支持 objective”而漏掉预测或初始截距路径。

### 7.2 使目标数学代码可被设备编译

- 标记/组织设备可调用的 loss functor 和辅助函数；确认新编译器的 host/device 语义，不能机械套用 CUDA `__host__ __device__`。
- 避免 device 调用链包含 `std::vector`、虚函数、异常、host-only logging 或不可设备编译的标准库算法。
- 检查数值函数支持（exp/log/tanh/erf、double 精度）、类型宽度和分支行为。
- 多目标 shape/stride、样本级权重索引、排序 group 边界需在 kernel 里保持一致。

### 7.3 接入后端数据视图和计算实现

- 验证 `MetaInfo::labels`、weights、group_ptr、survival bounds 及 objective 私有参数能由后端读取；必要时使用 `HostDeviceVector` 和新后端存储。
- 设置输出梯度矩阵的 device 和形状；保证所有样本/目标位置都写入有效 `(grad,hess)`，包括空输入、零权重和边界标签。
- 优先扩展/使用公共 `Transform`、`linalg_op` dispatch；否则建立后端私有 objective kernel，并从共享类的分支调用。
- 对非 elementwise 梯度提供适合后端的排序、group reduce、prefix scan、atomic 或分阶段归约；无硬件原子时设计无冲突归并。
- 在 `PredTransform`、`EvalTransform` 和 `ProbToMargin` 中使用相同 device-aware 路径，避免只加速训练却在预测时发生意外大拷贝或不正确变换。

### 7.4 配置、注册和构建

- Objective 名称由 `XGBOOST_REGISTER_OBJECTIVE` 注册；新后端实现通常沿用同一 objective 实例和注册名，不重复注册同名对象。
- 若算法实现完全不同，按构建配置选择后端实现/策略，注意 registry file tag 与 static link 强制链接，防止新实现被静态链接剔除或产生重复注册。
- 更新 `src/CMakeLists.txt` / `plugin/CMakeLists.txt` 的 source selection、device compile flags、宏定义和最终链接；确保 CPU wrapper、CUDA `.cu`、SYCL plugin 或新插件只按设计编译。
- 如果 objective 对新后端只有部分能力，明确是否编译进来并在运行时 fallback，避免设备选择导致未支持调用路径。

#### 7.4.1 已有目标加速：保留注册名，插件提供计算

**可以。对已有目标，优先保留目标类和注册名，只把设备计算放进插件。** [`ObjFunction::Create`](../src/objective/objective.cc#L19-L32) 用名称查找工厂，创建后才写入 `ctx_`。它不按 `(名称, 设备)` 查找，也不能在无参工厂里靠尚未注入的 `ctx_` 选设备。这样，同一模型仍可由 CPU 构建按原名加载。

以 `binary:logistic` 为例，以下是两种接入粒度，二选一即可起步：

| 位置 | 复用共享循环（编译器能编译设备 lambda） | 单独的插件算子（例如只支持显式 SIMD 的 NPU） |
|---|---|---|
| 核心入口 | 扩展 [`Transform::Evaluator::Eval`](../src/common/transform.h#L75-L85) 及其启动分支、[`ElementWiseKernel`](../src/common/linalg_op.h#L152-L208) 的编译与运行时分发 | 在 `RegLossObj<Loss>` 中只对目标设备 **且 Loss 匹配** 时调用插件主机入口。其他损失保持原逻辑或显式回退。 |
| 校验与初始化 | 接入 `ValidateLabel`、`ProbToMarginImpl` 的全量校验与逐元素变换；检查均值、加权均值及 `FitStump` 的归约 | 在取得设备视图前分支。首版可用 CPU 上下文及主机视图做校验和截距估计，必要时将结果转到设备。 |
| `plugin/<backend>/objective/` | 实现通用循环启动、索引展开和校验归约；复用 `regression_loss.h` 中的数学函数 | 实现 logistic 梯度与 sigmoid 输出算子，封装设备队列、内存和同步。核心只包含不依赖厂商 SDK 的声明。 |
| 构建 | 让实例化模板的编译单元使用设备编译器，防止 CPU 包装文件再次编入 | 共享目标类仍由主机编译，插件独立编译算子并链接到主库；关闭插件时不留下对其符号的引用。 |

例如，专用插件可以提供下面两个**建议的主机入口**（示意，并非仓库现有 API；仅覆盖单输出梯度和普通预测变换）：

```cpp
namespace xgboost::backend {
void BinaryLogisticGradient(Context const* ctx, HostDeviceVector<float> const& margin,
                            MetaInfo const& info, float scale_pos_weight,
                            linalg::Matrix<GradientPair>* out);
void SigmoidInplace(Context const* ctx, HostDeviceVector<float>* scores);
}  // namespace xgboost::backend
```

主机入口检查 `N` 和权重长度，准备 `[N,1]` 输出，按设备取得只读分数、标签和可选权重视图，再将指针、长度和标量交给内核。每个 SIMD 分块读取一段 margin，算稳定 sigmoid，按第 2.1 节应用权重与曲率下限，掩码处理尾部，独占写出对应 `(g,h)`，不需要原子累加。返回前保证后续 booster 在正确的队列依赖下可读。预测只变换输出副本；`output_margin=true` 不调 sigmoid。设备不能直接表示 `T*` 时，用主机暂存或插件缓冲区显式转换，不把不透明句柄强转为 `Span`。

**容易遗漏的两个入口**：① `ValidateLabel` 和 `ProbToMarginImpl` 自带设备分支，只改 `Transform` 仍可能在校验时失败；② `scale_pos_weight` 偏离 1 时会改走 `FitIntercept`，其中临时目标会再次调用梯度。若回退 CPU，应同时对齐执行上下文、输入和输出位置，再把梯度交还设备 updater。只改 `Context` 的枚举不能完成这些操作。

#### 7.4.2 新增损失：插件实现独立 `ObjFunction`

若数学语义也变了，使用独立名称。派生类至少实现纯虚函数 `Configure`、`GetGradient`、`DefaultEvalMetric`、`Task`，以及继承的 `SaveConfig`、`LoadConfig`。按需覆写 `Targets`（默认只支持单目标）、`InitEstimation`（基类按目标数填 `0.5`）、`ProbToMargin` 和 `PredTransform`（默认不变换）、`EvalTransform`（默认调用 `PredTransform`）、`DefaultMetricConfig`（默认空）。模型配置要能恢复同名目标和参数，加载环境必须包含该注册项。

用 `XGBOOST_REGISTER_OBJECTIVE` 注册一次，确保插件对象进入最终库，静态链接时核查 `DMLC_REGISTRY_FILE_TAG` / `DMLC_REGISTRY_LINK_TAG`。已有同名目标不能靠第二次注册来覆盖。这里的插件是构建时集成；新增 `device` 仍需接通设备解析、分发、容器和构建开关。

当前 SYCL 构建提供了可参考的混合方式：`src/CMakeLists.txt` 在 `PLUGIN_SYCL` 时从核心 CPU 源列表移除 regression/hinge/quantile/multiclass `.cc` wrapper；`plugin/CMakeLists.txt` 再把这些 wrapper 源追加到 `plugin_sycl`，使对应共享 `.cu` 实现以 SYCL 编译模式构建，并使用 `XGBOOST_USE_SYCL`/通用 linalg 分发接到 SYCL kernel。LambdaRank 等其余目标仍可能使用 host 实现。也就是说，接口类可由 plugin 实现，但 source selection、注册、核心调用点和 fallback 要一起核对。

#### 7.4.3 常规接入时需要改核心 `ObjFunction` 接口吗？

通常**不需要新增后端专属的 `ObjFunction` 虚函数**。如果 `GetGradient`、`PredTransform`、`EvalTransform` 和 `InitEstimation` 足以描述目标行为，plugin 可实现现有抽象接口。以下情况才考虑改公共接口或核心流程：新后端需要核心统一的异步执行句柄/allocator/capability；objective 新增核心无法表达的输入输出语义；或输出梯度布局需要改变并影响 `Learner`、`GradientContainer`、Booster/Updater。目标函数专属 kernel、queue 和临时 buffer 应优先留在后端实现内部。

### 7.5 数值与正确性验证

对 CPU reference 和新后端比较：

- 先用第 1.3 节两行输入验证输出 `(-1, 0.5)`、`(0.5, 0.25)` 和输入 margin 不变，再测非零 margin、非默认 `scale_pos_weight`。平滑损失可做有限差分；多分类曲率上界、Hinge 和分位数代理值应对照当前 CPU 实现；
- 标签校验、缺失/权重/base margin 行为；
- 单目标、多目标、类别数、空 group、极端值和边界概率；
- 不同精度、确定性、归约误差和类别/排序稳定性；
- prediction raw margin 与 transformed output，metric 所需 EvalTransform；
- 自动估计截距、显式 `base_score` 和逐行 `base_margin` 的优先级；只对可逆且未触及截断边界的变换验证 `PredTransform(ProbToMargin(x)) ≈ x`；
- 分布式时跨 worker 的统计/截距一致性。

---

## 8. 常见误解

1. **“Objective 就是 loss 公式。”** 实际还包括梯度/Hessian、任务/目标数、base score 初始化、输出变换、默认 metric/config 和 label validation。
2. **“Objective 接口通用，所以所有目标函数都能跑在 GPU/SYCL。”** 接口可通用，具体实现可能是 host-only、CUDA-only、经通用 dispatch 或明确 CPU fallback。
3. **“PredTransform 总是和 EvalTransform 一样。”** 默认一样，但 AFT 等目标覆写 EvalTransform，因为 metric 使用的空间不同。
4. **“传入 `preds` 是用户看到的概率。”** `GetGradient` 的输入一般是 raw margin；objective 内部根据损失决定是否先应用 sigmoid/softmax/exp。
5. **“增加一个新 objective 就只注册名字。”** 还需确定默认指标、任务类型、base score、预测语义、参数序列化和目标数；新后端还需实现相应计算路径。

---

## 9. 总结

Objective 是模型优化目标与 XGBoost boosting 引擎之间的数学契约：它把当前 raw predictions 和 `MetaInfo` 转成梯度/Hessian，并管理任务语义、预测/评估变换、初始截距和默认 metric。公共接口允许 Learner 统一调用各种目标函数；具体目标由注册表创建。CPU/CUDA/SYCL 的执行则依赖共享 Transform/linalg dispatch、后端专用 kernel、编译配置及明确的回退路径。

新增后端的关键不只是实现梯度公式，而是完成**目标数学 → 设备数据视图 → kernel/规约算法 → 初始估计/变换 → 构建与注册 → 数值验证**的闭环，并逐目标声明实际支持范围。
