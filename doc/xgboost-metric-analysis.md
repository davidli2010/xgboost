# XGBoost Metric 实现分析与新后端适配指南

本文从“Metric 是什么、评估时数据怎样流动”开始，说明 XGBoost C++ Metric 的接口、元数据结构、实现家族以及 CPU、CUDA 和 SYCL 的代码路径。最后给出把已有 Metric 适配到新计算后端的决策流程、实施步骤和易错点。目标读者不需要事先了解 XGBoost 的训练器或设备抽象。

主要源码入口：

- 公共接口和注册宏：[`include/xgboost/metric.h`](../include/xgboost/metric.h)
- 创建与静态注册链接：[`src/metric/metric.cc`](../src/metric/metric.cc)
- 公共实现工具：[`src/metric/metric_common.h`](../src/metric/metric_common.h)
- 调用评估器：[`src/learner.cc`](../src/learner.cc) 的 `LearnerConfiguration::ConfigureMetrics`、`LearnerImpl::EvalOneIter`
- 逐元素指标：[`src/metric/elementwise_metric.cu`](../src/metric/elementwise_metric.cu)
- 多分类指标：[`src/metric/multiclass_metric.cu`](../src/metric/multiclass_metric.cu)
- ROC AUC / PR AUC：[`src/metric/auc.cc`](../src/metric/auc.cc)、[`src/metric/auc.cu`](../src/metric/auc.cu)、[`src/metric/auc.h`](../src/metric/auc.h)
- 排序指标：[`src/metric/rank_metric.cc`](../src/metric/rank_metric.cc)、[`src/metric/rank_metric.cu`](../src/metric/rank_metric.cu)、[`src/metric/rank_metric.h`](../src/metric/rank_metric.h)
- 生存分析指标：[`src/metric/survival_metric.cu`](../src/metric/survival_metric.cu)
- 相关数据结构：[`include/xgboost/data.h`](../include/xgboost/data.h)、[`include/xgboost/host_device_vector.h`](../include/xgboost/host_device_vector.h)

设备和向量的数据所有权背景见[设备管理分析](xgboost-device-management.md)与[HostDeviceVector 分析](xgboost-host-device-vector.md)。

---

## 1. Metric 是什么，解决什么问题

模型给出预测后，需要有一个可解释的数字回答“预测得怎么样”。**Metric（评估指标）**读取预测和数据集中的标签等元信息，计算这个数字。例如 RMSE 衡量回归预测与真实值的均方根差，分类错误率统计分类错误比例，NDCG 衡量查询组内相关项目是否排在前面。

Metric 的职责是**评估**，不是训练目标的梯度计算。它返回一个标量 `double`，不生成每条样本的梯度/Hessian，不更新树，也不改变模型。优化过程中可以观察指标并据此选择轮数、模型或阈值，但这属于调用方的决策。

### 1.1 使用场景

- **训练过程监控**：每轮训练后，在训练集和验证集上计算 `eval_metric`，观察拟合和泛化变化。
- **早停和模型选择**：训练控制逻辑读取每轮评估结果，判断是否停止或保存最佳轮次。
- **任务特定质量度量**：回归、二分类、多分类、排序、生存分析分别选择符合标签语义的指标。
- **自定义评估**：Python 等接口可让用户实现自定义 metric；本文重点是 C++ 内部 Metric 和新计算后端适配。

典型配置如 `eval_metric=rmse`、`eval_metric=auc`、`eval_metric=ndcg@10`。可以配置多个指标，也可以评估多个数据集；输出一般类似 `[迭代号]\t验证集-指标名:数值`。

### 1.2 Metric 与 objective 的关键区别

训练通常先由 Booster 产生 raw margin，然后 objective 把 raw margin、标签等转为梯度对 `(g,h)` 供树学习器建树。评估路径则在 `EvalOneIter` 中重新取得 raw prediction，调用 `obj_->EvalTransform(&out)`，再把**变换后的预测**传给 Metric。因此二分类 logistic 的 `logloss` / `auc` 通常拿到概率，多分类则拿到每类概率；使用 identity 变换的回归任务拿到的还是普通回归值。具体预测语义取决于 objective 的 `EvalTransform`，不能假设 metric 收到的永远是概率或 raw margin。

Metric 输出一个整体标量，通常不能从该标量反推出梯度，也不应将其与 objective 产生的训练损失/梯度混为一谈。

---

## 2. 从注册到一次评估：完整调用流程

```text
用户配置 eval_metric 或 objective 提供默认指标
  -> Learner 配置指标
  -> Metric::Create(名称, Context)，注册表按名称创建对象
  -> Metric::Configure(全局参数)
  -> EvalOneIter 对每个评估数据集：
       PredictRaw -> objective EvalTransform
       -> 每个 Metric::Evaluate(predictions, DMatrix)
       -> 输出 Name() 和结果
```

具体来说：

1. **创建**：`XGBOOST_REGISTER_METRIC` 把注册字符串映射到工厂函数。`Metric::Create` 在名称中查找注册项，并把 `Context` 指针存入 `ctx_`。名称可以包含 `@` 参数，例如 `ndcg@10`，工厂收到 `10`；对于不带 `@`、以 `-` 结尾的形式，创建逻辑也会把 `-` 参数传给工厂。
2. **配置**：Learner 的 `ConfigureMetrics` 调用每个实例的 `Configure(args)`。指标名称中的参数通常在构造时解析；诸如 `quantile_alpha`、AFT 分布等其他设置可从全局参数更新。支持持久化配置的实现还覆盖 `SaveConfig` / `LoadConfig`。
3. **产生预测**：`EvalOneIter` 为当前 DMatrix 取得/计算 raw prediction，再调用 objective 的 `EvalTransform`，得到符合评估语义的预测。
4. **评估**：每个指标接收同一份变换后预测及同一 DMatrix。`Metric::Evaluate(preds, p_fmat)` 是公共入口。
5. **分布式汇总**：不少指标先计算本 worker 的局部统计量，再通过 collective（如 `GlobalSum` 或 `GlobalRatio`）合并。正确的分布式实现必须合并充分统计量，再做最终非线性变换；不能简单平均 worker 的最终分数。
6. **报告**：`Name()` 提供日志中的指标名，返回值作为该数据集该指标的结果。

未显式指定指标时，Learner 可以使用 objective 的 `DefaultEvalMetric()`；`disable_default_eval_metric` 可关闭默认指标。

---

## 3. 核心接口和数据结构

### 3.1 `Metric` 公共抽象接口

定义于 `include/xgboost/metric.h`：

```cpp
class Metric : public Configurable {
 protected:
  Context const* ctx_{nullptr};
 public:
  virtual void Configure(Args const& args);
  virtual double Evaluate(HostDeviceVector<float> const& preds,
                          std::shared_ptr<DMatrix> dmat) = 0;
  virtual const char* Name() const = 0;
  static Metric* Create(std::string const& name, Context const* ctx);
};
```

- `Context` 是运行环境：设备类型/编号、线程数及其他执行配置。后端 dispatch 通常根据 `ctx_->Device()`、`ctx_->IsCUDA()` 等信息进行。
- `Configure` 更新指标的可配置参数。没有配置项时可以使用默认空实现。
- `Evaluate` 是虚接口，拿到预测与整个 DMatrix，因此可读取 `DMatrix::Info()` 的标签、权重、分组等信息。
- `Name` 是用于评估输出的名字。对带参数指标，应考虑是否需要将规范化后的参数显示在名字中。
- `SaveConfig` / `LoadConfig` 继承自 `Configurable`。有内部配置且需要模型配置序列化时，派生类应明确保存/恢复相应状态。

### 3.2 `MetricNoCache`

`src/metric/metric_common.h` 中的 `MetricNoCache` 继承 `Metric`，把数据集解包并转发给简化接口：

```cpp
double Evaluate(preds, shared_ptr<DMatrix> dmat) final {
  return Eval(preds, dmat->Info());
}
virtual double Eval(preds, MetaInfo const& info) = 0;
```

大多数指标不需要在多次评估之间保存与 DMatrix 绑定的状态，因此继承它最简单。需要数据集级缓存或必须使用 DMatrix 身份作为缓存键时（例如排序指标缓存），可以直接继承 `Metric` 并自行实现 `Evaluate`。

### 3.3 `DMatrix`、`MetaInfo` 与标签元数据

`DMatrix` 表示用于训练/评估的一组样本及其元数据。指标通常不读取特征矩阵，而读取 `DMatrix::Info()` 返回的 `MetaInfo`。主要字段（`include/xgboost/data.h`）：

| 字段 | 含义 | 常见约束/用途 |
|---|---|---|
| `num_row_` | 行数/样本数 | 用于校验逐行数据长度 |
| `labels` | 标签张量，形状为 `[行数, 输出数]` | 单输出标签通常第二维为 1；多分类标签通常每行一个类别编号；多目标标签可有多个输出 |
| `weights_` | 可选权重 | 空表示默认每项权重为 1；普通逐行指标通常要求长度为行数 |
| `group_ptr_` | query/group 的边界指针 | 排序数据中有 `组数 + 1` 个边界，组 `g` 的样本位于 `[group_ptr[g], group_ptr[g+1])` |
| `labels_lower_bound_` / `labels_upper_bound_` | 生存/区间标签的下上界 | 不能误用普通 `labels` 替代 |
| `base_margin_` | 初始预测 margin | 一般由预测器/objective 使用，普通 metric 通常不直接读取 |

**逐行权重与组权重不同**：一般 row-wise metric 的权重长度等于行数；排序任务权重通常每组一个，长度为 query 组数。`CheckRowWeights` 会拒绝将 `group_ptr_` 与逐行权重混用。新增实现必须按任务的数据定义校验权重，不能只因字段同名就用相同索引。

`labels` 是二维 Tensor，即使单目标也要通过 shape 理解布局。多分类预测通常按“样本连续、类别为内层维度”的扁平布局，行 `i` 的类别分数位于 `[i*n_class, (i+1)*n_class)`。多目标回归、分位数等输出布局不应照搬该假设，应根据产生预测的 objective 及其 shape 规则核对。

### 3.4 `HostDeviceVector`、Span 和设备数据

`HostDeviceVector<T>`（`include/xgboost/host_device_vector.h`）是支持主机/设备访问的向量抽象。metric 预测一般是 `HostDeviceVector<float>`；权重和生存边界也常由它承载。

- `ConstHostSpan()` / `ConstHostVector()`：主机端只读访问。若数据当前在设备上，访问可能触发同步或拷贝。
- `ConstDeviceSpan()` / `DeviceSpan()`：设备端访问；调用前要确保数据位于正确设备。
- `SetDevice(device)`：请求数据在给定设备可用，不等于任意后端都已经有了该计算的原生实现。
- `common::Span` 是非拥有视图，生命周期由原容器管理。不能把临时 Span 捕获后在容器失效时继续使用。

GPU kernel/lambda 需要符合设备编译约束：调用函数通常标记 `XGBOOST_DEVICE`，捕获对象应可复制且设备可访问，不可在 device 代码中使用仅 host 支持的对象或动态资源。

### 3.5 归约统计量 `PackedReduceResult`

常见逐行指标最终是“加权损失和 / 权重和”。`PackedReduceResult` 把两个可加统计量打包：

```text
局部 residue = Σ(weight_i * per_item_metric_i)
局部 weights = Σ(weight_i)
最终 metric = Finalize(全局 residue, 全局 weights)
```

它支持加法，因此可用于 CPU 线程归约、CUDA transform-reduce 和分布式全局求和。RMSE 的最终步骤是 `sqrt(residue / weights)`，MAE 是 `residue / weights`。分布式时先对 `(residue, weights)` 各自求和，再除法/开根号，才能得到正确全局值。空数据集、总权重为零的处理需按每个指标已有语义保持兼容。

---

## 4. 实现家族与指标语义

### 4.1 逐元素回归/二分类指标

`EvalEWiseBase<Policy>` 将实现拆成两部分：Policy 计算单项 `EvalRow(label, pred)` 并提供 `GetFinal(sum, weight_sum)`；通用基类负责 shape/权重校验、并行归约、分布式汇总。`Reduce` 对 CPU 使用 `ParallelFor1d` 和线程局部和，对 CUDA 使用 `thrust::transform_reduce`。这是增加同类指标的首选复用方式。

当前包括 RMSE、RMSLE、MAE、MAPE、logloss、error、Poisson/Gamma/Tweedie 负对数似然等。注意各自对输入范围和数值稳定性的要求不同：例如 RMSLE 需要适当的非负输入语义，error 有阈值参数，Tweedie 需要 `rho`，某些损失要保护 `log(0)`。公式虽都逐元素计算，数值边界与最终聚合不一定相同。

Quantile 和 Expectile 也是逐元素类，但每行预测含多个 alpha/分位点，并通过额外参数、张量视图处理输出 shape；它们使用同一 `Reduce`，但不是简单套用单输出 Policy 即可。

### 4.2 多分类指标

`EvalMClassBase<Derived>` 和 `MultiClassMetricsReduction` 负责逐样本计算分类指标。`merror` 找最大概率的类别并与标签比较；`mlogloss` 取标签类别概率的负对数。CPU 路径以并行循环访问主机标签、权重和预测；CUDA 路径使用 transform-reduce。多分类标签须为类别编号，且满足 `0 <= label < n_class`；`n_class` 从预测数/标签数推得，预测必须按每行类别数排布。

要新增同类多分类指标，可复用 reducer，但需确定如何定义单行值、输入是否为概率，以及非法类别、空数据和权重行为。`mlogloss` 的 epsilon 截断就是数值稳定性的一部分。

### 4.3 ROC AUC 和 PR AUC

AUC 不能逐行独立求值：它先根据预测排序，再沿排序结果累计 TP/FP（或 precision/recall），最后算曲线面积。CPU 与 CUDA 都要处理排序、同分预测和权重。CUDA 的 `DeviceAUCCache` 保存排序索引、TP/FP 中间值、唯一预测边界和多输出转置预测缓冲区，以避免反复分配临时空间。

`EvalAUC` 根据 `MetaInfo` 和预测 shape 分流：二分类、多分类、多标签、learning-to-rank。各模式约束和聚合不同；排序 AUC 还按组处理。ROC AUC 与 PR AUC 共享形状路由框架，但面积公式不同。单类数据可能导致 NaN；分布式路径需要对合适的统计量做归并。新增设备实现应复用这些语义约束与公共路由，避免只实现二分类却让多分类/排序静默走错路径。

### 4.4 排序指标

排序指标的核心单位通常是 query/group，而不是单行。`group_ptr_` 定义组边界，每组内部根据预测排序，再算 NDCG、MAP 或 Precision@k。组权重也是按组使用。`EvalRankWithCache<Cache>` 持有 `DMatrixCache`，复用排序指标所需的预处理数据；评估时检查 cache 参数是否匹配，不匹配则重建。

NDCG 依赖折扣、IDCG、增益（可选指数增益），MAP 依赖相关项计数和命中位置，Precision 依赖 top-k 命中数。缺少正相关项时的默认值、截断位置、同分 tie 处理都是定义的一部分。例如当前 NDCG 注释说明 ties 被忽略，这可能与外部库有差异。新后端应对照同一约定，而不是只追求“公式名称一样”。

CPU 实现按 group 并行；NDCG/MAP/Precision 在 CUDA 时调用 `rank_metric.cu` 中的 `cuda_impl`。另一些排序/生存相关指标（如 AMS、Cox）目前是 host 路径，并且有不支持分布式评估的显式检查。Metric 家族内部也存在不同能力，不能从 `ctx` 支持 CUDA 推断所有指标均有 GPU kernel。

### 4.5 生存分析指标

生存指标使用区间标签上下界，而非普通标签。通用 `EvalEWiseSurvivalBase<Policy>` 以每行为单位计算，再按权重归约；CPU 使用线程局部累加，CUDA 使用 transform-reduce。区间回归准确率将 log prediction 指数变换后判断是否落在上下界内；AFT 负对数似然根据分布类型和 scale 计算。

AFT 的 `AFTNLogLikDispatcher` 在配置时根据 Normal、Logistic 或 Extreme 分布选择模板实现，使分布分支发生在配置阶段，而非每一条预测上。新增后端时应维持上下界校验、预测变换、删失区间语义及参数序列化，不要将它错误归为普通 RMSE 的标签布局。

### 4.6 怎样理解评估值、判断训练效果

评估值不是脱离任务和数据集就能判断好坏的“考试分数”。它是一个按照特定数学定义，从标签和预测计算出来的摘要。读数前需要先回答三个问题：**指标衡量的是什么、数值往哪个方向更好、它是否反映了实际业务目标**。除少数有明确范围的指标外，通常没有通用的“超过某个固定值就算好”的标准。应结合验证集、简单基线、业务成本和应用场景判断。

#### 4.6.1 常见评估指标的意义与原理

| 指标 | 大致计算思路 | 哪个方向较好 | 适合回答的问题及限制 |
|---|---|---|---|
| `rmse` | `sqrt(Σ w·(预测-标签)² / Σw)` | 越低越好，理想为 0 | 惩罚大误差较重，单位与标签相同。少量严重预测错误会显著拉高它。适合误差平方成本较高的回归任务。 |
| `mae` | `Σ w·|预测-标签| / Σw` | 越低越好，理想为 0 | 代表平均绝对偏差，单位与标签相同；对少数极端误差比 RMSE 不敏感。 |
| `rmsle` | 对 `log(1+标签)` 与 `log(1+预测)` 的差计算均方根 | 越低越好，理想为 0 | 更关注相对比例误差，适合非负且范围跨数量级的目标；不适合负值语义，且小目标上的误差解读不同于原始单位误差。 |
| `mape` | 对每条记录算 `|预测-标签|/标签` 再加权平均 | 越低越好，理想为 0 | 直观地表达相对误差百分比，但标签为 0 时会除零，标签接近 0 时影响会极大；使用前应检查标签分布。源码公式并未把零标签自动改成一个业务上合理的分母。 |
| `logloss` | 二分类负对数似然：正确类别概率越高，惩罚越小；错误且很自信的预测惩罚很大 | 越低越好，理想趋近 0 | 同时考察概率预测是否正确、是否自信，适合关注概率质量的二分类任务。应传入概率；它不是单纯的分类正确率。 |
| `error` | 默认以 0.5 为阈值，把概率转成正/负类别并统计错误比例；可用 `error@阈值` 指定阈值 | 越低越好，理想为 0 | 衡量给定阈值下的分类错误率。类别比例和误判成本会影响它；阈值变化可能让结果大幅变化。 |
| `merror` | 每行取预测概率最大的类别，与标签类别比较，统计错误比例 | 越低越好，理想为 0 | 多分类的 top-1 错误率；不区分“差一点选错”和“非常确信地选错”，也不反映概率校准。 |
| `mlogloss` | 对每行取真实类别对应的预测概率，计算 `-log(p_true)` 后平均 | 越低越好，理想趋近 0 | 多分类概率质量指标。真实类别概率越低，损失越大；概率错误且过度自信会受较重惩罚。 |
| `auc`（ROC AUC） | 按预测分数从高到低扫描阈值，计算 ROC 曲线下面积；直觉上是随机正例排在随机负例之前的倾向 | 越高越好，常见范围 0.5 到 1；0.5 约相当于随机排序 | 衡量排序/区分正负样本的能力，不依赖某一个固定分类阈值，也不保证概率校准良好。数据只有一个类别时无法正常定义，可能得到 NaN。类别极不平衡时，即使 AUC 高，实际误报数量仍可能很多。 |
| `aucpr`（PR AUC） | 按分数扫描阈值，汇总 precision（预测为正者中真正例比例）与 recall（真正例中找回比例）形成的曲线面积 | 越高越好 | 更聚焦正类检索，在正类稀少时常比 ROC AUC 更能呈现误报/召回的权衡。结果依赖正类比例，跨数据集比较需谨慎；具体实现是曲线积分而非一个固定阈值下的 precision/recall。 |
| `ndcg@k` | 每个 query 内按预测排序，对前 k 名的相关性按位置折扣计分，再除以理想排序的 DCG；通常在 0 到 1 左右 | 越高越好，1 表示达到理想排序 | 适合搜索/推荐等“前几名更重要”的任务。位置越靠前贡献越大；相关性等级和增益定义影响分数。无正相关项的组有专门边界语义，当前实现还注明 ties 处理可能与其他库不同。 |
| `map@k` | 每个 query 取前 k 个位置；在相关项出现的位置累积 precision，再按相关项数归一化并跨 query 汇总 | 越高越好，通常在 0 到 1 | 适合相关/不相关标签的检索排序，关注相关项是否尽早出现。不同相关性等级不像 NDCG 那样自然区分强弱相关。无相关项组的处理会影响结果。 |
| `pre@k` | 每个 query 检查前 k 个结果中相关项所占比例，再跨 query 汇总 | 越高越好，通常在 0 到 1 | 回答“展示前 k 个结果里有多少是相关的”。只看 top-k，不奖励 k 以后的结果；应根据真实展示数量选择 k。 |
| `aft-nloglik` | 根据 AFT 生存分布，比较预测生存时间与观测区间/删失区间的似然，并取负对数似然 | 越低越好 | 评估分布假设下生存时间预测的似然；解释依赖所选分布与 scale 参数。不是普通的逐行时间差。 |
| `interval-regression-accuracy` | 将预测的 log-time 还原到时间尺度，检查是否落在标签下界与上界之间 | 越高越好，理想为 1 | 表示预测落入观测区间的加权比例；不衡量命中区间内部的距离，也不表示概率校准。 |
| `cox-nloglik` | 使用 Cox 部分似然，根据事件与风险集比较事件风险分数 | 越低越好 | 适用于 Cox 比例风险模型的相对风险排序评价；不是绝对生存时间误差，当前实现不支持分布式评估。 |
| `ams@ratio` | 在按分数排序后，根据 ratio 选取候选比例并计算近似显著性/背景噪声得分 | 越高越好 | 面向特定 HIGGS 场景的阈值/候选筛选指标，不是通用分类质量度量；当前实现不支持分布式评估。 |

表中“理想值”只是数学定义的参考，不代表实际数据上一定可达到。XGBoost 的 RMSE 等指标可以按权重加权；分布式情况下结果应对应所有 worker 合并后的样本统计，而不是 worker 分数的简单平均。

#### 4.6.2 根据训练日志判断模型表现

假设日志每轮同时报告 `train-rmse` 和 `valid-rmse`：

1. **先看方向**：RMSE 越低越好；若看 AUC，则越高越好。不要把不同方向的指标都按“数值越大越好”解读。
2. **看验证集趋势**：训练集指标改善而验证集指标也改善，通常表示当前模型仍在学习对未见数据有帮助的规律；验证指标停止改善或反向变差，说明继续训练暂时没有带来泛化收益。
3. **看训练/验证差距**：训练指标持续变好、验证指标变差或长期明显落后，常见解释是过拟合，也可能是训练集和验证集分布不同、切分方式不合理或数据质量不一致。差距本身不是过拟合的充分证明，要结合切分和业务数据检查。
4. **看基线和业务目标**：与简单基线比较，例如回归总是预测训练集均值、分类总是预测多数类、排序使用业务现有排序。一个 AUC=0.8 是否可用，或 RMSE=10 是否足够好，取决于基线、目标尺度和误差成本。
5. **核对样本与标签**：验证集必须代表实际应用数据，不能混入训练信息；确认标签定义、权重、正负类比例、排序 query 分组以及预测变换正确。
6. **将指标与决策规则对齐**：若业务最终按阈值做二分类，要检查选定阈值下的 precision/recall、混淆矩阵及成本，而不能只依赖 AUC；若只展示前 10 个搜索结果，应重点观察 NDCG@10、MAP@10 或 Precision@10，而不是只看全列表指标。

早停的核心是“验证指标在若干轮内没有继续改善”。监控指标应选与目标一致的那个，并设置/确认最大化或最小化方向。某些训练接口默认使用最后一个评估指标、最后一个验证集作为早停依据，因此应核对调用接口的约定，避免日志里看见了多个指标，却实际按另一个指标停止。

#### 4.6.3 一个简单的二分类解读例子

模型甲的 ROC AUC 较高，说明正例整体比负例得到更高分的概率较大；这并不告诉我们在阈值 0.5 时错多少，也不保证预测概率如 0.8 的样本约有 80% 为正例。若类别很不平衡，继续检查 PR AUC 以及业务阈值下的 precision/recall。若业务需要可信概率，再检查 logloss 或校准情况。指标不同，回答的问题也不同，不能只挑数值看起来最高的那个。

对于训练曲线，若甲的训练 logloss 不断下降，但验证 logloss 先下降后回升，通常应选择验证 logloss 最低附近的轮次，而不是训练轮数最多的模型；如果 AUC 仍在上升但 logloss 变差，则排序能力可能改善，同时概率质量/校准变差，应按实际使用方式决定取舍。

#### 4.6.4 读值时的边界提醒

- **不要跨数据集直接比较绝对值**：标签尺度、正类比例、query 难度和删失比例都会改变指标分布。跨实验比较尽量固定同一验证样本和处理流程。
- **不要把一个指标当成完整质量证明**：AUC 不代表校准，RMSE 不代表每个群体误差都公平，平均指标可能掩盖少数群体失败。
- **确认实现定义与外部库一致**：阈值默认值、权重、tie、无正例组、top-k 和概率 epsilon 可能不同。名称相同不保证所有边界细节完全相同。
- **留意无定义或空数据情形**：例如 AUC 在只有正例或只有负例时无可比较的正负对，源码会警告并可能返回 NaN；应检查数据而不是将 NaN 当成普通性能波动。
- **指标改善不等于因果或上线收益**：验证集只能提供对目标总体的估计，模型上线效果仍需按应用流程验证。

---

## 5. CPU、CUDA、SYCL 后端实现对比

| 实现家族 | CPU 路径 | CUDA 路径 | SYCL 当前路径/注意事项 |
|---|---|---|---|
| 逐元素基础指标 | `ParallelFor1d` 分块，线程局部 residue/weight，末尾合并 | `thrust::transform_reduce`，device lambda 计算单项，`PackedReduceResult` 归约 | `elementwise_metric.cu` 明确将 label view 选为 CPU，并非原生 SYCL kernel；其它数据访问也按非 CUDA 分支处理，属于主机执行/数据可访问性路径 |
| Quantile / Expectile / Pseudo-Huber | 共用逐元素归约或其多输出变体 | 共用 CUDA reduction | 未见专用 SYCL kernel；关注 Device 视图和 host fallback 同步成本 |
| 多分类 | 并行逐样本读取 host vector | `thrust::transform_reduce`，设备端检查标签 | 代码分派是 CPU 与 CUDA；没有 SYCL 专用实现，非 CUDA 走 CPU 逻辑 |
| AUC / AUCPR | host 排序、曲线扫描、累加 | `auc.cu` 排序/扫描/归约，缓存 device 临时空间 | 当前没有 SYCL 专门的 AUC 算法；是否可走通用 host 访问取决于数据同步能力，不能视为 SYCL 原生支持 |
| NDCG / MAP / Precision | host 分组、排序、每组打分 | 经 `cuda_impl` 调用 CUDA 实现及 cache | 现有 dispatch 以 `ctx_->IsCUDA()` 区分 CUDA/非 CUDA；非 CUDA 代码走 host 算法，不是 SYCL kernel |
| AMS / Cox 等 | host 计算；部分实现限制分布式 | 没有对应 CUDA 分支，访问 host 数据 | 无专用 SYCL 路径；通常落入 host 算法 |
| 生存逐元素指标 | host 多线程 reduction | `survival_metric.cu` 中的 CUDA reduction | 当前无 SYCL kernel；按 CPU/非 CUDA 分支处理 |

### 5.1 为什么 `.cu` 文件也包含 CPU 实现

历史组织方式是：`.cu` 文件含共享模板、CPU 代码和有条件编译的 CUDA 代码；同名 `.cc` 是 dummy translation unit，在未启用 CUDA 时 `#include` 对应 `.cu`，CUDA 构建时则由 CUDA 编译路径处理。不要仅凭扩展名判断文件全是 GPU 代码，也不要随意改动这套编译条件。`metric.cc` 中的 `DMLC_REGISTRY_LINK_TAG` 确保静态链接下注册实现文件能被链接进来；新增注册文件要按工程现有构建/注册惯例确认可被编入并强制链接。

### 5.2 设备分支不等于原生后端支持

当前不少 dispatch 写成 `ctx_->IsCUDA() ? GPU : CPU`。因此 SYCL 可能作为“非 CUDA”进入 CPU 逻辑，依赖 `HostDeviceVector` 的同步/主机视图完成计算；这代表可能可运行的 fallback，不代表该指标拥有 SYCL kernel 或良好的性能。只有出现面向 SYCL 的数据访问、kernel 和正确的 dispatch，才可称为原生 SYCL 实现。

在 `elementwise_metric.cu` 中有专门注释：由于没有 SYCL 实现，SYCL 情形将 label 传到 CPU 以正确执行。这是明确的 host fallback 例子。设计新后端时要显式说明支持级别：原生执行、host fallback、或不支持并清晰报错。

---

## 6. 怎样为新后端复用现有 Metric

先判断**算法属于哪一类**，再判断后端要实现到什么程度。通常无需重写指标注册、名称、参数解析、CPU 语义或 Learner 调用；新增后端只需替换计算/归约路径，并最大程度复用现有的输入校验、公式、缓存策略和 collective 汇总。

### 6.1 后端适配的分层

1. **公共语义层**：保留 metric 名称、配置、标签和预测 shape 约束、权重含义、数值边界、空输入语义、最终公式。
2. **设备算法层**：实现该后端的单项计算、排序/扫描/分组等工作及局部归约。简单逐行指标适合共享 device-callable Policy；复杂指标需针对排序、scan 或 segmented reduction 设计 kernel。
3. **汇总层**：沿用或补齐现有统计量结构与 collective。分布式时只传输能正确合并的充分统计量；局部非线性变换不能提前执行。
4. **调度/资源层**：根据 Context 选择正确路径，使用后端 stream/queue，管理临时 buffer 和缓存生命周期，并在异常路径保证资源有效。
5. **兼容层**：保留无新后端构建时的 stub/编译开关策略，确保 CPU-only 仍可编译和链接。

### 6.2 具体实施步骤

1. **梳理语义和现有路径**：查找注册项、派生类、所有 `Eval`/`Evaluate` 分支、CPU/CUDA helper、指标测试和数据 shape 约束。确认评估收到的是 objective `EvalTransform` 后的值。
2. **选择复用边界**：
   - 单输出、逐行可加损失：复用 `EvalEWiseBase`、Policy 与 `PackedReduceResult`。
   - 多分类逐样本运算：复用 `EvalMClassBase` 的任务路由和统计定义。
   - 分组排序：复用 cache、参数解析、公共 `Finalize`，为新设备实现组内排序/打分。
   - AUC：沿用 binary/multi/ranking 路由及共享语义，分别适配排序、扫描和曲线归约。
   - 生存指标：复用上下界语义和 Policy，扩展对应 reduction。
3. **定义后端 helper**：像 `cuda_impl::NDCGScore` 或 AUC 的 `cuda_impl` API 一样，在公共头文件声明设备实现入口，在后端文件定义；无该后端构建时提供清晰的 stub（错误提示或按约定 fallback）。避免公共 `.cc` 无条件依赖只在特定后端存在的符号。
4. **添加 dispatch**：在 metric 的 `Eval` 或 reducer 中识别具体后端，确保设备 ordinal、stream/queue、输入 placement 和临时内存都一致。不要把“不是 CUDA”自动视为支持新后端，若需要原生路径应明确判断新设备类型。
5. **处理数据布局**：在后端访问前校验 `preds.Size()`、label shape、目标数、group pointer 和权重长度；选择正确的 host/device view；不要假定 labels、weights 与 preds 自动位于同一设备。
6. **保留跨 worker 汇总**：局部 kernel 结果先返回充分统计量，再调用 collective；对于不能用一个全局和解决的排序/AUC 指标，检查现有 distributed 定义，并确认新路径不改变其数学含义。
7. **复用资源**：重复评估同一 DMatrix 时，参考 `DMatrixCache` 或 AUC 的 `DeviceAUCCache` 缓存可复用排序索引/临时缓冲区。缓存 key/参数变化必须触发失效或重建，不能让不同 DMatrix 或不同配置共享错误状态。
8. **保留注册和配置**：后端通常不需要新 metric 注册名；继续复用同一 Metric 类/工厂。若新增独立实现文件，检查编译目标、条件编译和静态注册链接 tag。只有用户可见的指标语义确实不同，才应新增注册名。
9. **验证并对比**：以 CPU 作为语义基线，对相同小数据集逐项比对新后端数值；覆盖空输入、无权重/有权重、边界值、多输出、分组与非法输入，并验证多个 worker 的汇总。必要时容忍并发浮点归约的微小舍入差异，但不可放宽指标语义。

### 6.3 最常见的复用模式

对一个已有逐元素指标增加设备 `D`，理想结构是保留 `EvalRow` 和 `GetFinal`，只扩展 `Reduce` 的 dispatch：

```text
Evaluate/Eval（共享）
  ├─ 校验 labels / preds / weights（共享）
  ├─ Reduce：CPU 并行归约 | CUDA 归约 | D 后端归约
  ├─ collective 全局合并 residue 与 weights（共享）
  └─ Policy::GetFinal（共享）
```

这种设计让同一个公式只有一个权威定义，降低 CPU 与设备公式漂移的风险。对复杂指标，应至少把**路由、校验、参数、全局最终化**留在公共层，设备实现只负责所需的并行算法。

---

## 7. 新后端实现的注意事项清单

### 正确性和语义

- **预测空间**：确认收到的是 raw margin、概率还是其他变换值；使用 objective 的 `EvalTransform` 语义，不要自行重复 sigmoid/softmax。
- **shape 与布局**：标签是二维 Tensor；多输出扁平预测布局要核实；分位点/类别维不要误当成行维。
- **权重**：区分逐行权重与 query 组权重；空权重等价于 1；加权分子与分母都要一致处理。
- **组和标签**：检查 `group_ptr_.back()`、组边界单调与组权重数量；分类标签范围、AUC 标签范围和生存上下界需按现有实现校验。
- **数值稳定**：对 `log(0)`、概率极小值、除零、总权重为零和极端输入采取与现有行为兼容的处理。epsilon 取值会影响外部可观察结果。
- **归约顺序**：CPU/GPU 浮点加法次序不同，结果可能有细微差异；双精度统计量常用于改善大数据集累积精度。
- **并列排序**：AUC 同分预测、NDCG 排序 ties、MAP top-k 边界都是算法定义，不同后端 sort 稳定性可能改变结果。
- **分布式**：不同 worker 数据量可不同，甚至有 worker 局部空数据；每个 worker 必须以相同顺序进入 collectives，避免死锁。不能平均局部 RMSE/AUC 等最终分数来代替全局值。
- **不支持场景**：若某些任务不支持新后端或分布式，应显式报错，不能返回貌似有效的默认 0。

### 工程和性能

- **Context 生命周期**：Metric 持有非拥有的 `Context const*`，不能延长其生命周期或在上下文销毁后继续评估。
- **设备/stream**：确保 kernel 使用正确 device ordinal 与当前执行 stream/queue；避免隐式切换设备造成同步或访问错误。
- **数据迁移**：`SetDevice`/host view 可能导致拷贝与同步；fallback 可作为正确性方案，但应认清成本，避免评估循环每轮反复全量搬运。
- **异步错误**：归约结果被 host 读取前需按后端规范同步/检查异步错误；生命周期内不得释放仍被 kernel 使用的 buffer。
- **缓存**：cache 要能区分数据集、shape、设备及相关配置；容量复用不能造成旧数据残留。
- **线程安全**：CPU 并行循环应使用线程局部累计或安全的归约，不要让多线程写共享 double；GPU 错误标记需用合法原子/归约方式。
- **静态注册**：新增 translation unit 后检查 registry force-link tag，否则某些静态构建中注册可能被链接器丢弃。
- **构建矩阵**：至少检查 CPU-only 构建；有后端的构建验证设备源文件与无后端 stub 都能正确编译链接。

---

## 8. 测试与代码检查建议

测试应从“与 CPU 基准语义一致”出发，而不是仅确认 kernel 能运行。参考 `tests/cpp/metric/` 下的 `test_elementwise_metric.h`、`test_multiclass_metric.h`、`test_auc.h`、`test_rank_metric.h`、`test_survival_metric.h`、`test_distributed_metric.cc`，以及 `tests/python/test_eval_metrics.py` 和 `tests/python-gpu/test_gpu_eval_metrics.py`。

建议至少覆盖：

1. 典型手算小数据集，确认公式及最终归一化。
2. 无权重和非单位权重；逐行权重与分组权重各自合法及非法案例。
3. 空数据/分布式空 worker、单类 AUC、无相关项排序组等边界。
4. 单目标与多目标/多类别；所有支持的 AUC 模式和排序组结构。
5. 参数默认值、`@k` 或 `@rho` 名称解析、配置保存/恢复。
6. CPU 与新后端结果比较；重复评估检查 cache 生命周期和参数变更。
7. 多 worker collective 结果与合并完整数据集的预期一致，且空 worker 不造成 collective 路径分歧。
8. 非新后端构建时，stub 或 fallback 的编译/运行行为符合项目约定。

对于分组排序和 AUC，测试 tie、top-k 边界及权重尤为重要；对数损失、RMSLE 和生存指标则要关注极端数值、标签范围与上下界。

---

## 9. 阅读源码时的快速定位方法

1. 从 `XGBOOST_REGISTER_METRIC(..., "name")` 找到工厂注册及实现类型。
2. 看构造函数 / `Configure` / `Name`，确认 `@` 参数、全局参数、默认值和持久化配置。
3. 看 `Eval`/`Evaluate`，先确定 label、prediction 的 shape/空间，再找是否按任务分派。
4. 搜索 `ctx_->IsCUDA()`、`Device()` 和 `cuda_impl`，区分原生设备实现与 host fallback。
5. 找 reduction 最终化和 `collective::Global*`，理解局部统计量如何变成全局指标。
6. 找 cache 成员和 cache key/reset 逻辑，确认重复迭代是否复用预处理。
7. 对照该家族 C++/Python/GPU/分布式测试，确定行为约定，而非仅依赖公式名称。

总结：Metric 的通用抽象只要求“配置、命名、给定预测和 DMatrix 返回一个数”；适配后端的工作量由计算结构决定。逐行指标重点是 device reduction，AUC 重点是排序与曲线扫描，排序指标重点是 segmented sort 和组内归约，生存指标重点是区间标签和分布参数。优先保留公共语义、校验、配置及全局汇总，只替换真正需要设备并行的部分，通常是既正确又易维护的适配方式。
