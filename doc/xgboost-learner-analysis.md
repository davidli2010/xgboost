# XGBoost Learner 实现分析与新后端适配指南

本文面向初次阅读 XGBoost 源码的读者，解释 `Learner` 的职责、接口、主要数据结构和实际执行流程，并以“新增计算设备后端”为目标，说明哪些已有代码可以直接复用、哪些层必须实现或验证。这里的“后端”指 CPU/CUDA/SYCL 这类计算设备实现；如果要新增的是一种 boosting 算法（新的 booster），那是 `GradientBooster` 扩展点，工作范围不同。

主要源码：

- `include/xgboost/learner.h`：Learner 公共 C++ 契约和模型参数结构。
- `src/learner.cc`：实际 `LearnerImpl`，包含配置、训练、评估、预测和模型 I/O 编排。
- `include/xgboost/objective.h`、`include/xgboost/gbm.h`、`include/xgboost/metric.h`：Learner 协作的算法接口。
- `include/xgboost/context.h`、`include/xgboost/data.h`、`include/xgboost/gradient.h`、`include/xgboost/predictor.h`：运行环境、数据、梯度和树预测接口。
- `plugin/sycl/`、`src/tree/`、`src/predictor/`、`src/common/`：现有设备后端实现的例子。

设备和数据的更完整背景可参阅[核心接口分析](xgboost-core-interfaces.md)、[设备管理与后端适配分析](xgboost-device-management.md)、[DMatrix 数据格式分析](xgboost-dmatrix-formats.md)及[HostDeviceVector 分析](xgboost-host-device-vector.md)。

---

## 1. Learner 是什么

### 1.1 用一句话理解

`Learner` 是训练和推理的顶层门面（facade）与流程协调者：它接收用户配置和 `DMatrix`，安排目标函数、梯度提升器、指标、预测缓存及运行上下文协同工作；它不亲自实现某一种损失函数，也不亲自写树的节点或设备 kernel。

典型对象关系如下：

```text
外部 API / Python、R 等
        │ 参数、数据、训练/预测调用
        ▼
     LearnerImpl ─── Context（设备、线程、随机数）
       ├── ObjFunction（预测 + 标签 → 梯度；目标变换）
       ├── GradientBooster（用梯度更新模型、模型级预测）
       │      └── gbtree：TreeUpdater 建树，Predictor 执行树预测
       ├── Metric（预测 + 标签 → 评估值）
       ├── PredictionContainer（按 DMatrix 复用预测）
       └── LearnerModelParam（特征数、输出维数、base score 等）
                     │
                   DMatrix（特征数据 + MetaInfo 标签/权重等）
```

“门面”意味着上层使用者只需调用 `UpdateOneIter` 或 `Predict`，无需自行先算 raw margin、再算梯度、再调用树更新器。组件之间有明确职责边界：Objective 定义任务与梯度；Booster 管理可学习模型；Updater/ Predictor 是树实现的更低层细节；Metric 汇总质量指标。

### 1.2 使用场景

- **常规训练**：每轮从当前模型预测开始，目标函数计算梯度，booster 依据梯度更新模型。
- **自定义梯度训练**：调用者自行生成 `GradientContainer`，通过 `BoostOneIter` 跳过 Learner 内部目标函数求梯度的步骤。
- **训练中评估**：对训练集/验证集计算配置指标，支持早停逻辑所需的指标字符串输出。
- **推理和模型分析**：普通预测、margin、树叶索引、特征贡献（SHAP）、交互贡献、特征重要性、模型 dump、按 boosting layer 切片。
- **模型生命周期管理**：设置和读取属性、特征名/类型，序列化模型或完整运行时快照，加载已有模型后继续配置/预测/训练。
- **缓存复用**：将用于训练/评估/预测的矩阵传给 `Learner::Create(cache_data)`，让预测缓存与矩阵关联，训练增量更新可以避免重复计算全部已有模型。

### 1.3 哪些事情不属于 Learner

Learner 不定义训练数据格式，不负责创建外部数据源；这些属于 `DMatrix`/数据适配器。Learner 不定义每个 objective 的数学公式，也不定义每种 booster 的模型结构。Learner 也不是通用设备运行时：它持有 `Context` 并把设备配置传递给子组件，但不会自动把某个 CPU 算法变成 GPU kernel。

---

## 2. 核心概念和数据结构

### 2.1 `DMatrix` 与 `MetaInfo`

`DMatrix` 是训练、评估和批量预测使用的数据集抽象。特征矩阵按具体实现以 CSR、量化索引、Ellpack 等批次页面提供；标签、样本权重、初始 margin、排序分组、特征类型等则由 `DMatrix::Info()` 返回的 `MetaInfo` 保存。目标函数根据预测和 `MetaInfo` 计算梯度。数据矩阵本身不是模型，也不会作为模型结构写进模型文件。

### 2.2 `GradientPair`、`GradientContainer`

对常见二阶 boosting，单个样本的梯度统计可理解为一对数值：一阶梯度 `g` 表示损失对预测的局部斜率，二阶梯度/Hessian `h` 表示局部曲率。树算法用这些统计量比较切分收益和叶子值。实际输入可以是二维梯度矩阵等形式，`GradientContainer` 统一封装梯度表示（包括 value-gradient 等路径）；`BoostOneIter` 明确允许 booster 修改传入容器，因此调用后不应假定其内容保持原样。

### 2.3 `ObjFunction`

目标函数（objective）定义“要优化什么”。接口在 `objective.h`：

- `GetGradient(preds, info, iter, out_gpair)`：以当前 raw prediction（margin）和标签等信息生成梯度。
- `PredTransform` / `EvalTransform`：把 raw margin 转成用户可读预测（例如概率）；`output_margin=true` 时不做普通预测变换。
- `ProbToMargin`：把用户给出的概率语义 base score 转换为模型内部 margin。
- `InitEstimation`：需要从数据估计初始截距时计算 base score。
- `Task()` / `Targets()`：声明任务类型和目标维数。
- `DefaultEvalMetric()`：提供默认评估指标。

### 2.4 `GradientBooster` 与树子组件

`GradientBooster` 是模型算法层，典型实现为 `gbtree`，也有线性 booster。其 `DoBoost` 消费梯度并更新模型；`PredictBatch` 提供模型级批量预测；模型 dump、切片、特征分数和模型序列化也由 booster 协作完成。gbtree 再按配置选择 `TreeUpdater` 建树，并由 `Predictor` 实现 CPU/CUDA/SYCL 树遍历或相关预测任务。不是所有 booster 都必须使用 `TreeUpdater` 或 `Predictor`。

Objective 和 booster 经名称注册表工厂创建（`ObjFunction::Create`、`GradientBooster::Create`）；Learner 负责配置、持有和调用，不依赖某个具体派生类。

### 2.5 `PredictionCacheEntry` 与 `PredictionContainer`

预测缓存项保存预测向量和版本号。`PredictionContainer` 按矩阵对象关联缓存，缓存对象还会记录对 `DMatrix` 的弱引用，避免缓存意外延长矩阵生命周期。树 booster 可根据缓存版本判断哪些树的预测已计入，再只补算新增层。该缓存是计算结果缓存，不是模型持久化内容；清空缓存不会删除已训练模型。

`LearnerImpl` 还维护 `output_predictions_`，评估时将 raw 预测复制到单独输出向量后再做 objective 的评估变换，避免把变换后的值污染训练使用的 raw 预测缓存。

### 2.6 `Context`

`Context` 是共享运行参数：设备身份、线程数、随机种子、每轮播种行为和参数校验设置等。它不是 CUDA stream/SYCL queue 的统一抽象。后端具体队列、设备属性、内存管理仍由各自 runtime 和实现模块处理。

### 2.7 `LearnerModelParam` 与旧式用户参数

`src/learner.cc` 中的 `LearnerModelParamLegacy` 保存用户兼容配置，如 `base_score`、`num_feature`、`num_class`、`num_target`、版本字段和 `boost_from_average`。旧字段承载兼容逻辑，并不是 booster 训练时唯一使用的结构。

`LearnerModelParam` 是传给 booster/模型的规范化参数：

| 字段 | 含义 |
|---|---|
| `num_feature` | 模型特征数 |
| `num_output_group` | 输出组数，由类别数/目标数等规范化得到 |
| `task` | Objective 声明的任务类型 |
| `multi_strategy` | 每个输出独立树，或一棵树的叶子携带多个输出 |
| `base_score_` | 初始预测偏置向量，以模型内部需要的 margin 语义保存 |

输出组数会影响预测和梯度张量形状；`LeafLength()` 在多输出树时等于输出长度，否则为 1。`Initialized()` 要求特征数和输出组数有效；另外实现还会检查 base score 非空。设备适配必须保证该向量可以在 `Context::Device()` 上读取。

---

## 3. 接口分组与契约

`Learner` 继承 `Model`、`Configurable` 和 `dmlc::Serializable`。下面是面向调用者的完整接口地图（具体参数以 `include/xgboost/learner.h` 为准）。

| 接口组 | 接口 | 作用与契约 |
|---|---|---|
| 配置 | `SetParam`、`SetParams`、`Configure` | 参数先暂存，再统一更新 Context、Objective、Booster、Metric 等组件。修改参数会标记需要重新配置。配置在首次真实操作时也会惰性触发。 |
| 标准训练 | `UpdateOneIter(iter, train)` | 执行一次标准迭代：必要时估计截距、预测、求梯度、交给 booster 更新。迭代编号用于目标函数/随机数等语义。 |
| 自定义训练 | `BoostOneIter(iter, train, in_gpair)` | 调用者提供梯度；仍由 Learner 做配置、数据和梯度形状校验及 booster 调用。梯度容器可能被修改。 |
| 评估 | `EvalOneIter(iter, data_sets, data_names)` | 对已拟合模型在多个数据集上预测，变换预测并运行指标，返回 `[iter]	name-metric:value` 一类格式化字符串。数据集名与数据集数量应匹配。 |
| 批量预测 | `Predict(...)` | 支持 raw margin/转换值、boosting layer 范围、训练预测、叶索引、贡献度、近似贡献度、交互贡献和严格形状校验。叶索引、贡献度和交互贡献是互斥请求。 |
| 原位预测 | `InplacePredict(proxy, type, missing, ...)` | 通过 proxy DMatrix 提供输入，使用线程局部预测缓存；当前 Learner 实现仅允许 `kValue` 和 `kMargin` 类型。具体能否原位消费数据由 booster/predictor 决定。 |
| 模型信息 | `BoostedRounds`、`Groups`、`GetNumFeature`、`Cats` | 查询训练轮数、输出组数、特征数或类别元数据。部分调用要求已完成配置/初始化。 |
| 解释和导出 | `CalcFeatureScore`、`DumpModel`、`Slice` | 特征重要性、可读模型导出、按 boosting layer 创建新 Learner。切片会复制模型配置/属性/特征元数据，但清除 `best_iteration`、`best_score`。 |
| 属性与特征描述 | `SetAttr`/`GetAttr`/`DelAttr`/`GetAttrNames`、feature names/types 访问器 | 管理持久化属性以及模型特征描述。属性不同于参数；属性会随模型保存。 |
| 生命周期 | `Reset` | 保存并重载当前状态以释放预测缓存、梯度缓存和线程局部预测项；不是删除模型或重新初始化成空模型。 |
| 序列化 | `SaveModel`/`LoadModel`、`Save`/`Load` | 前者处理模型；stream 序列化保存 Model 和 Config 组成的运行时快照。保存前必须满足配置/模型状态要求。 |
| 运行信息 | `Ctx`、`GetConfigurationArguments`、`GetThreadLocal` | 暴露上下文、暂存配置参数、线程局部 C API 状态。 |
| 创建 | `Create(cache_data)` | 构造实现，并用缓存矩阵建立预测缓存关联。 |

区分三种内容非常重要：**参数**控制算法，不等于模型属性；**模型**保存结构和预测语义；**运行时状态/缓存**是为训练执行效率服务的内容。`SaveModel` 与 `Save` 的承载范围不同。

---

## 4. 配置和初始化流程

### 4.1 配置是惰性的、可重复的

`LearnerConfiguration::SetParam` 把参数写入 `cfg_`，将 `need_configuration_` 设为真。`Configure()` 用双重检查和 mutex 避免并发重复配置；若此前已配置且无新参数则立即返回。参数并不会在每次 `SetParam` 时立刻逐个传给所有组件。

配置的大致顺序（`src/learner.cc::LearnerConfiguration::Configure`）：

1. 复制旧训练参数，用 `LearnerTrainParam` 和 `LearnerModelParamLegacy` 解析配置。
2. 更新 `Context`，并在适当时机初始化随机数引擎。
3. 从传入的 cache DMatrix 汇总特征数；分布式时用 collective 对 worker 取最大值。特征数应在 GBM 配置前确定。
4. 创建或重配 Objective。兼容 `num_class` 等历史参数，并将目标函数任务类型写入模型参数。
5. 创建或重配 GradientBooster。booster 名字改变时替换对象；否则复用原对象并重配置。
6. 推断目标数，规范化模型参数并设置 base score。
7. 创建/配置指标；显式未设置指标时，评估时可用 Objective 默认指标。
8. 标记配置完成；可选扫描各组件已声明的参数并警告未使用参数；清空暂存参数。

调用点会在 `UpdateOneIter`、预测、评估等操作开头调用 `Configure()`，因此 API 常表现为“先设置若干参数，首次执行时统一生效”。加载模型也会要求后续重新配置，并清理旧预测缓存。

### 4.2 base score（初始截距）的初始化

`base_score` 是整个模型的全局初始预测偏置，不是每个样本的特征值。很多目标函数中用户给的是概率或目标值，模型内部要在 raw margin 空间工作，因此需要 `ProbToMargin` 转换。

当 `boost_from_average=true` 且 booster 尚未拟合时，Learner 在没有训练数据的配置阶段先放入一个可用的默认值，使模型能够被配置或序列化；到首次训练且有 DMatrix 时再由 objective 根据标签估计真实截距，然后重建 `LearnerModelParam` 并校验。此时若只调用预测而没有训练数据，不能凭空完成数据驱动的截距估计；有些接口还会用空矩阵完成初始化检查。后端应正确处理这个向量的设备驻留、视图和复制。

### 4.3 特征数和数据校验

`ConfigureNumFeatures()` 从缓存矩阵的 `num_col_` 取最大值；若调用者用 raw Booster 接口且没有矩阵、也没有显式特征数，Learner 会报 0 features 错误。训练矩阵要求列数与模型特征数完全一致；预测/评估允许输入列数不超过模型特征数。`MetaInfo::Validate(device)` 会执行设备相关元数据校验，空数据集会警告；提供了 base margin 时要与模型输出长度一致。

**注意：**Create 的 cache 列表既用于预测缓存，也参与特征数推断和目标数推断。只在 UpdateOneIter 临时传入训练矩阵但未预先把它纳入 cache 的调用路径，可能影响配置时的自动推断，这也是 API 调用顺序需要遵守的上下文约束。

---

## 5. 端到端执行流程

### 5.1 标准训练：`UpdateOneIter`

实现位于 `src/learner.cc::LearnerImpl::UpdateOneIter`：

```text
UpdateOneIter(iter, train)
  ├─ 训练 observer / profiling 开始
  ├─ Configure()
  ├─ FitIntercept(...)                 首轮时从训练标签估计 base score
  ├─ 按配置可用 seed、迭代轮数重置 RNG
  ├─ ValidateDMatrix(train, training=true)
  ├─ prediction_container_.Cache(train, device)
  ├─ PredictRaw(train, cache, training=true)
  ├─ GetGradient(raw predictions, MetaInfo, iter, gpair)
  └─ gbm_->DoBoost(train, gpair, prediction cache, objective)
```

这里的“raw prediction”是 booster 累加得到、尚未应用概率等变换的 margin。梯度通常必须根据 margin 计算；如果误把用户空间概率再传入目标函数，数学语义就变了。`DoBoost` 修改模型，也可利用传入的预测缓存更新新增模型的预测贡献。树 booster 内部会进一步调用 updater、读取 DMatrix 页面并在分布式场景同步统计量。

### 5.2 自定义梯度：`BoostOneIter`

流程类似，但不调用 `FitIntercept`、不自行预测或调用 Objective 生成梯度。它仍然 Configure、按配置播种、检查训练矩阵和梯度输出维度，再调用 `gbm_->DoBoost`。若是 value-gradient 形式，目标数按 `NumTargets()` 检查；否则按 split target 数检查。自定义调用者负责确保梯度定义、标签/矩阵和模型输出语义相容。

### 5.3 评估：`EvalOneIter`

对每个数据集：取得缓存 → 校验预测输入 → 调用 raw booster 预测 → 将 raw 结果复制到 `output_predictions_` → `obj_->EvalTransform` → 每个 Metric 的 `Evaluate(prediction, DMatrix)` → 把 dataset name、metric name 和数值写入结果字符串。如果尚无显式指标且未禁用默认指标，则使用 objective 提供的默认指标及其默认配置。

指标可能有 CPU 或设备实现，也可能在内部把数据转到 host；Learner 接口接收设备向量并不表示所有 Metric 都会在设备端执行。

### 5.4 批量预测：`Predict`

Learner 先配置；`training=true` 时也可能触发截距拟合检查。贡献、交互贡献、叶索引请求各自直接委托 booster 专用预测接口；普通预测走预测缓存和 `PredictRaw`，复制结果到调用者输出向量，若 `output_margin=false` 再调用 `ObjFunction::PredTransform`。

树范围 `[layer_begin, layer_end)` 限制参与预测的 boosting layer；`layer_end=0` 表示不限制末尾。贡献、交互贡献、叶索引和普通预测有不同形状与语义，不应把它们视为同一种值数组。

### 5.5 原位预测：`InplacePredict`

Learner 获取当前线程的预测缓存，重置后传给 booster 的 `InplacePredict`。输入通常是 proxy DMatrix，可用于避免先构造完整常规矩阵；是否能够无复制运行由 booster/predictor 依据输入类型决定。返回后只有普通值类型会应用 objective 预测变换，margin 原样返回，其他 `PredictionType` 在当前实现中报不支持。新后端输入零拷贝需要独立定义指针设备、同步和生命周期协议，不能仅因为实现了 predictor 就假定外部数组可直接消费。

### 5.6 模型读写、重置与切片

- JSON 模型 `SaveModel` 写版本、规范化模型参数、booster 模型、objective 配置、属性、特征名和类型；要求先配置且模型已初始化。
- JSON `LoadModel` 读模型结构和 objective/booster 名称，调用各自工厂加载模型，恢复属性与特征元数据；之后把 Learner 标记为需配置并清空预测缓存。
- `Save` 把 `Model` 和 `Config` 放进 stream 快照；`Load` 检查旧/新 JSON 序列化格式后恢复二者。这比只存部署模型多保存配置状态，但仍不等同于保存任意设备临时缓冲区。
- `Reset` 通过保存/加载现有状态清空预测容器和梯度缓存，并移除线程局部条目；不应拿它当成“模型清零”。
- `Slice` 创建新的 `LearnerImpl`，复制模型参数、Context、booster 指定层、配置、属性和特征描述，再去掉早停相关的 `best_iteration`/`best_score` 属性。

---

## 6. 新增计算设备后端：适配边界和复用方式

### 6.1 首要判断：不要从重写 Learner 开始

通常不需要为新设备复制 `LearnerImpl`。Learner 的训练循环、模型语义、JSON 格式、参数处理、Objective/Metric 工厂和 booster 调用都是设备相对通用的控制逻辑。推荐沿用标准 Learner，通过 `Context` 把设备选择传入子组件，然后只为确有需要的组件提供新设备实现或 fallback。

判断调用链时区分三种“后端”：

1. **计算设备后端**：CPU/CUDA/SYCL 或新设备，改变计算和内存执行位置。
2. **Booster 算法后端**：`gbtree`、线性 booster 等模型算法，改变模型/更新算法。
3. **数据后端**：DMatrix 存储、外存、输入适配器和页面布局。

三者可以组合，但不能互相替代。举例：新的 NPU 设备不等于新 booster；新 booster 也不自动支持 NPU；NPU 输入可访问也不意味着已有 histogram 更新器能在 NPU 运行。

### 6.2 复用层次总览

| 层 | 默认复用内容 | 需要适配/检查的内容 |
|---|---|---|
| Learner orchestration | `LearnerImpl`、配置/训练/评估/预测流程和模型 API | 通常不改。仅当新后端引入了通用模型语义差异（不是单纯设备执行）才考虑扩展。 |
| Objective / Metric | 注册、生命周期、接口契约和纯通用实现 | 若实现读取 HostDeviceVector/Tensor 或运行 kernel，检查设备视图、设备 dispatch 和 host fallback；按支持范围补设备实现。 |
| Booster | `GradientBooster` 接口和现有 `gbtree` 模型语义 | gbtree 能否消费设备梯度/页面、创建 updater/predictor；必要时实现设备 updater/predictor。新 boosting 算法才新增 booster。 |
| Context/设备标识 | 现有 `Context` 参数管理、线程和随机种子语义 | 要让用户通过统一 `device` 选择新设备，则增加 DeviceOrd 类型、字符串解析/输出、设备检测和分发；仅插件内部使用时可由插件管理，但核心选择能力相应受限。 |
| 向量与张量 | `HostDeviceVector`、`linalg::Vector/Matrix`、TensorView 等 API | 接入分配、释放、访问状态、复制、扩容、跨设备规则、同步；检查梯度、base score、预测缓存、树模型等能否被设备 kernel 读取。 |
| DMatrix / 页面 | `DMatrix`/`MetaInfo` 抽象、通用数据源和页面接口 | 确定数据是否 host staging，是否建立设备页面、量化索引、外存缓存或预取；检查输入 adapter 和元信息设备访问。 |
| 预测 | Learner 和 booster 级 API | 为后端实现 Predictor 或 booster 自己的预测；覆盖普通、原位、树叶、SHAP/交互贡献路径，或明确回退/不支持。 |
| Runtime/临时资源 | 高层 `Context`/HostDeviceVector 使用方式 | 新建后端 runtime manager、queue/stream、设备属性、低层临时 buffer、错误与生命周期管理。没有公共通用 queue 抽象，不要伪装成 CUDA stream。 |
| 构建与 API 输入 | C API 主机数据、常规 CMake 架构 | 新工具链/编译 flags/对象链接/插件依赖；如需设备输入零拷贝，单独设计外部数组协议及同步约定。 |

### 6.3 推荐实施步骤

**步骤 A：界定最小可用范围。** 先明确支持的设备类型/ordinal、设备枚举和自动选择、无设备/错误 ordinal 行为、多设备和分布式 rank 映射、异步/同步规则。确定首版是“设备训练+设备预测”，还是训练设备而允许 CPU 预测等组合。

**步骤 B：让 Context 能表达选择。** 若需要作为用户统一 `device=...`，检查 `include/xgboost/context.h`、`src/context.cc` 的 `DeviceSym`、`DeviceOrd`、`MakeDeviceOrd`、`Name()`、查询方法及 `DispatchDevice`。更新 `DeviceOrd` 会影响张量视图和相等/设备切换逻辑，不能只增加解析字符串。设备枚举有值但算法无分支时可能仍会回退 CPU或报错，必须逐个确认调用点。

**步骤 C：接入内存与数据同步。** `HostDeviceVector` 是大多数跨模块向量的共享边界，应支持正确的 host/device 访问状态、copy、resize、extend、设备切换和析构安全；再验证 linalg、梯度矩阵、预测缓存、树节点/叶值及类别数据。设备 kernel 使用的临时工作区通常由后端私有容器管理。异步执行必须保证 vector 扩容/析构、host 读取、外部输入释放之前操作已经完成或有依赖事件。

**步骤 D：逐个接入算法执行点。** 先跑通一个小闭环，常见 gbtree 路径包括 Objective/梯度生成、DMatrix 所需页面和 histogram/updater、分裂评估/行分区、树预测器。之后评估 metric、SHAP/interaction、叶索引、linear booster、类别特征、量化/外存等。可接受时让未覆盖路径明确走 CPU（含数据拷贝代价）；不可行时应明确报不支持，不要静默产生错误结果。

**步骤 E：接入预测和输入。** 复用 `Learner::Predict` 的输出语义与 `GradientBooster` 接口；新 predictor 需要和 booster 的选择机制集成。测试输出是否正确放置在 HostDeviceVector 的设备/主机副本中。原位预测需要验证 proxy DMatrix 数据布局；要支持 Python/C API 零拷贝，需定义设备标识、指针所有权、producer-consumer 同步、数据生命周期和输出协议。

**步骤 F：接入构建与测试。** 增加构建选项、编译器/运行库检查、设备源文件规则、目标依赖与链接，检查与 CUDA/SYCL 同时构建的限制。覆盖无后端构建下可链接的 stub/fallback（若架构需要）、设备不存在、多个 ordinal、错误 ordinal、CPU 回退、数据传入/传出、异步错误、模型在不同设备保存后加载、训练续接及支持特性的正反路径。

### 6.4 新后端通常复用的代码

- **不复制 Learner orchestration。** `LearnerImpl` 已组织了标准训练、目标变换、评估和模型 I/O。
- **复用算法接口和工厂。** `ObjFunction`、`Metric`、`GradientBooster`、`TreeUpdater`、`Predictor` 的抽象使实现可按名称/配置选择；后端实现尽量在既有调用点接入。
- **复用数据语义。** DMatrix、MetaInfo、GradientContainer 负责数据/目标维度含义。需要设备专用页面时实现生产/转换路径，而不是让 Learner 直接操作后端原始数组。
- **复用模型序列化语义。** booster 模型应保持与设备无关的模型结构；一般不把特定设备的临时 workspace/指针写入模型。由不同设备加载同一模型应可行。
- **复用 CPU 路径作为基线或 fallback。** 先确保 CPU 参考输出，再逐层加速；但要评估数据往返成本，并防止设备路径有未同步读写。

---

## 7. 适配过程中容易遗漏的要点

1. **数据设备与执行设备不是一回事。** `device` 选中某设备不表示 DMatrix 页面、标签、梯度、预测都已在此设备；需确认每个转换和访问位置。
2. **配置顺序影响模型结构。** 特征数需要在 GBM 配置之前确定；objective 决定任务和输出维数；base score 初始化可能等到首轮数据可用才完成。
3. **模型输出是多维语义。** 类别数、多目标数、multi-strategy 会改变梯度、预测、树叶及 base margin 的 shape；设备实现不能假设输出宽度恒为 1。
4. **Raw margin 和变换值严格区分。** 训练梯度通常用 raw margin；评估与用户预测可能要做 objective transform；SHAP/叶索引又是不同请求类型。
5. **缓存正确性依赖矩阵身份和版本。** 更改训练数据、设备、模型轮数或输出布局时，应检查缓存失效/版本更新行为。预测缓存不是可持久化模型状态。
6. **异步资源必须有生命周期规则。** 返回 host 结果前同步；内存释放前确保 kernel/copy 完成；外部输入 buffer 必须活到后端消费结束；异步错误需要在可诊断位置传播。
7. **Context 不是自动 dispatch。** 所有新后端执行点需显式提供分支、工厂实现或 fallback。两路 CPU/CUDA 分发不会自动调用新设备实现；SYCL 也存在只有三路 dispatch 才使用专用实现的情况。
8. **接口支持不等于完整能力。** 某些 booster 可能不支持切片或原位预测，某些 predictor/metric/objective 没有后端实现。清楚公布支持矩阵。
9. **分布式训练是额外维度。** Learner 本身在特征数等位置用 collective；树算法也需同步统计量。设备间 collective、NCCL 等不能由设备枚举或 HostDeviceVector 自动获得。
10. **模型格式应避免后端绑定。** 保存模型语义和 booster 状态，不保存 runtime queue、设备地址或临时缓存；校验跨设备加载、旧模型兼容和模型版本变更。
11. **线程安全范围不能想当然。** Configure 有锁，但不意味着同一个 Learner 的全部训练/预测 API 可并发安全调用。`GetThreadLocal()` 是每线程 API 状态，不等于全对象并发锁。
12. **参数告警依赖配置导出。** 新后端参数要能出现在组件配置/验证扫描中，否则可能被报告为 unused，或被静默忽略。保持参数名称、序列化和文档一致。

---

## 8. 建议的源码追踪路线

1. 先读 `include/xgboost/learner.h`，把 public API 分类；再读 `src/learner.cc` 的 `LearnerImpl` 继承链：`Intercept` → `LearnerConfiguration` → `LearnerIO` → `LearnerImpl`。
2. 跟 `SetParam` → `Configure`，观察配置缓存、Objective/GBM/Metric 创建及模型参数初始化。
3. 跟 `UpdateOneIter` → `PredictRaw` → `GetGradient` → `GradientBooster::DoBoost`，再进 `src/gbm/gbtree.cc` 和 updater。
4. 跟 `EvalOneIter` 和 `Predict`，区分 raw margin、目标变换、缓存和预测输出类型。
5. 跟 `Context::Device()` 到各数据结构与算法分发点，再按一个具体后端读其 runtime 和 kernel；对照构建系统确认实现确实被编入。
6. 最后看 `LoadModel`/`SaveModel` 与 stream `Load`/`Save`，分清模型和运行配置快照。

## 9. 总结

`Learner` 的价值在于把“用户的一轮训练或一次预测”变成可复用、统一的流程：组织配置与模型参数，取得 raw 预测，委托目标函数生成梯度，再让 booster 更新模型，最后以一致语义评估、预测和保存。设备后端适配的主要原则是保留这一流程，向下逐层补齐设备身份、运行时、内存和数据页、算法执行及预测实现。让 `Learner` 知道新设备名称只是入口；只有训练/预测链路各依赖的数据与算法都具备实现或明确 fallback，才算完成后端适配。
