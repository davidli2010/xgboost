# XGBoost 核心接口源码解析

本文围绕以下六个头文件解释 XGBoost 的数据、运行时设备、训练、预测及模型接口：

- `include/xgboost/learner.h`
- `include/xgboost/gbm.h`
- `include/xgboost/tree_updater.h`
- `include/xgboost/predictor.h`
- `include/xgboost/data.h`
- `include/xgboost/context.h`

`DMatrix` 的具体数据页面、CPU/CUDA/SYCL 格式路径以及新后端数据适配步骤见[DMatrix 数据格式分析报告](xgboost-dmatrix-formats.md)。

重点是说明关键类型的职责、主要接口契约，以及它们如何组成 XGBoost 的端到端功能。整体可以分成四条主要功能链——数据表示与 I/O、设备与运行时、训练、预测——并由模型持久化、分布式通信、配置与注册、外部 API 等横向能力支撑。本文聚焦这六个接口；相关实现分布在 `src/learner.cc`、`src/gbm/`、`src/tree/`、`src/predictor/`、`src/data/`、`src/collective/` 和 API/binding 代码中。

---

## 1. 总体架构：四条功能链与横向支撑层

这六个头文件不等于六个彼此独立的模块。它们分别定义数据载体、运行上下文和算法接口，组合成如下功能链：

```text
外部输入/API ──► 数据表示、适配、I/O ──► DMatrix / MetaInfo / 数据页
                                              │
                                              ▼
                                      Learner + Context
                                      ┌───────┴────────┐
                                      ▼                ▼
                                  训练链            预测链
                       ObjFunction → Gradient       Booster → Predictor
                              → GradientBooster       → 输出/解释
                              → TreeUpdater
                              → 模型与缓存
                                              │
                                              ▼
                                      模型保存/加载

横向支撑：设备内存与传输、分布式通信、配置/注册、日志错误、缓存与资源管理
```

### 1.1 四条主要功能链

1. **数据表示、存储与 I/O**：外部数据经适配器或迭代器进入 `DMatrix`；特征数据按 `SparsePage`、`GHistIndexMatrix`、`EllpackPage` 等算法需要的布局提供，标签、权重和特征描述由 `MetaInfo` 承载。批次接口支持按需读取和外存数据。模型文件的保存/加载也属于持久化，但保存的是模型语义与参数，不等同于保存训练数据页。
2. **设备与运行时**：`Context` 保存设备、线程和随机种子等配置并提供执行分发；`HostDeviceVector`、线性代数视图、设备资源/stream 等设施承担内存位置管理、必要的数据同步及后端执行。`Context` 是运行时配置和分发入口，不是全部设备内存传输逻辑的唯一实现。
3. **训练**：`Learner` 编排迭代；目标函数根据预测和标签计算梯度；`GradientBooster` 组织提升模型；树 booster 再调用 `TreeUpdater` 建树或修改树；`Metric` 评估训练结果。分布式训练时，collective 层在 worker 之间同步所需统计量，作为训练算法的横向协作能力。
4. **预测**：`Learner` 对外提供预测入口；`GradientBooster` 决定模型级预测语义；树 booster 可调用 `Predictor` 进行批量、原位、叶索引、贡献度及交互贡献预测，并可借助预测缓存复用结果。

### 1.2 横向支撑层

- **配置和实现注册**：`Configurable`、参数解析、dmlc registry 与 `Create(...)` 工厂，让用户配置能选择目标函数、booster、updater、predictor 等实现。
- **分布式通信**：`src/collective/` 提供跨 worker 的通信与归约能力，训练组件在需要时调用；它既不是 `DMatrix` 的数据布局，也不是 `Context` 的设备分发。
- **模型持久化**：`Model`/`Configurable` 的 JSON 配置与模型接口，以及 `Learner` 的 `dmlc::Serializable` stream 接口共同支持模型文件和运行时快照等不同序列化路径。
- **外部 API 与语言绑定**：C API 和 Python、R、JVM 等封装把外部数据/参数/调用转为核心 C++ 接口调用，负责边界适配，不负责实现训练算法本身。
- **通用运行设施**：日志、错误处理、缓存、线程、计时、资源管理等贯穿数据、训练和预测多个阶段。

这些类大多是抽象接口或公共数据结构。具体实现由相应源码模块承担，常经由 `Create(...)` 工厂和 dmlc 注册表创建；调用者依赖接口而非具体派生类。

---

## 2. `context.h`：运行上下文与设备选择

### 2.1 `DeviceSym` 与 `DeviceOrd`

`DeviceSym` 定义用户可见设备名称：`cpu`、`cuda`、`sycl`、`sycl:cpu`、`sycl:gpu`。`DeviceOrd` 是解析后的轻量设备标识，由设备类型和 ordinal 构成：

```cpp
struct DeviceOrd {
  enum Type : std::int16_t {
    kCPU = 0,
    kCUDA = 1,
    kSyclDefault = 2,
    kSyclCPU = 3,
    kSyclGPU = 4
  } device{kCPU};
  bst_d_ordinal_t ordinal{CPUOrdinal()};
};
```

CPU ordinal 是 `-1`，无效 ordinal 是 `-2`。CUDA 和 SYCL ordinal 用于标识相应后端的设备。类型本身被静态断言限制为 32 位大小，适合放入诸如 `TensorView` 这样的紧凑结构。

常用方法包括：

- `CPU()`、`CUDA(ordinal)`、`SyclDefault()`、`SyclCPU(ordinal)`、`SyclGPU(ordinal)`：创建设备标识。
- `IsCPU()`、`IsCUDA()`、`IsSycl()` 等：判断设备种类。
- `Name()`：生成设备名称字符串。
- `operator==` / `operator!=`：比较设备类型和 ordinal。

用户字符串的解析与有效性检查在 `src/context.cc` 中完成；`Context` 保存解析后的 `DeviceOrd`，算法通常不直接重复解析字符串。

### 2.2 `Context`

`Context` 继承 `XGBoostParameter<Context>`，是运行时参数集合。主要字段为：

| 字段 | 含义 |
|---|---|
| `device` / 私有 `device_` | 用户配置的设备字符串及解析后设备标识 |
| `nthread` | CPU 并行线程数；`0` 表示采用系统默认 |
| `seed` | 随机种子，默认 `0` |
| `seed_per_iteration` | 是否按迭代号重新播种 |
| `fail_on_invalid_gpu_id` | 无效 GPU ordinal 时是否报错 |
| `validate_parameters` | 是否检查参数是否被使用 |
| `rng_` | `std::mt19937` 随机数引擎 |
| `cuctx_` | 延迟初始化并缓存的 `CUDAContext` |

主要接口：

- `Init(kwargs)` / `UpdateAllowUnknown(kwargs)`：初始化或更新配置。更新时会把设备配置解析到 `device_`。
- `Threads()`：根据 `nthread` 和系统限制得到实际线程数。
- `Device()`、`Ordinal()`、`DeviceName()`：查询当前设备。
- `IsCPU()`、`IsCUDA()`、`IsSycl*()`：设备类型便捷判断。
- `DeviceFP64()`：为不支持 FP64 的设备选择兼容设备路径；具体判断在实现文件中。
- `CUDACtx()`：获取 CUDA 分配器/stream 上下文，采用惰性初始化，避免仅加载库时就初始化 CUDA。
- 设备数据协作：`Context` 提供当前 `DeviceOrd`、CUDA 上下文与分发决策；实际 host/device 数据驻留、同步和传输还由 `HostDeviceVector`、设备资源以及相应后端代码负责。SYCL 设备队列和内存管理也由 SYCL 后端设施提供。
- `Rng()`：访问随机数引擎。
- `ToJson()` / `FromJson()`：序列化运行配置。
- `MakeCUDA()` / `MakeCPU()`：复制当前上下文并切换设备。
- `DispatchDevice(cpu_fn, cuda_fn)`：CPU/CUDA 分发；若当前设备是 SYCL，此两路重载会告警并走 CPU 路径。
- `DispatchDevice(cpu_fn, cuda_fn, sycl_fn)`：显式提供 SYCL 路径时，按当前设备选择 CPU、CUDA 或 SYCL 实现。

`DispatchDevice` 是模板分发，不是运行时加载插件机制。代码是否拥有 CUDA/SYCL 实现仍取决于相应后端是否编译进程序，以及调用该分发点的编译单元是否提供对应实现。

---

## 3. `data.h`：数据、元信息和批次访问

### 3.1 数据类型和轻量视图

- `DataType` 描述外部数组的数据类型：float32、double、uint32、uint64 或字符串。
- `FeatureType` 区分数值特征与类别特征。
- `TypedArrayRef` 是数组引用：保存数据类型、最多二维的 shape、维度数和裸数据指针。它不拥有数据；`Size()` 根据维度计算元素数，`ArrayInterfaceStr()` 可生成 array-interface 表示。
- `Entry` 是稀疏矩阵的一个非零元素，由特征索引 `index` 和特征值 `fvalue` 构成；它支持按值/索引排序以及 dmlc 序列化。

### 3.2 `MetaInfo`

`MetaInfo` 存放训练矩阵的元数据，而不是主特征矩阵本身。主要成员包括：

| 成员 | 内容 |
|---|---|
| `num_row_`、`num_col_`、`num_nonzero_` | 行数、列数和非零元素数 |
| `labels` | 标签张量 |
| `group_ptr_` | 排序任务的分组边界 |
| `weights_` | 样本权重，可为空 |
| `base_margin_` | 初始 margin |
| `labels_lower_bound_` / `labels_upper_bound_` | 生存分析标签边界 |
| `feature_names` / `feature_type_names` / `feature_types` | 特征名和特征类型 |
| `feature_weights` | 列采样使用的特征权重 |
| `cats_` | 类别特征的类别信息容器 |

常用接口：

- `Validate(device)`：校验元信息与设备相关约束。
- `Slice(ctx, ridxs, nnz)`：按行索引生成切片元信息。
- `Copy()`、`Clear()`、`Extend(...)`：复制、清除和合并元信息。
- `IsDense()`：根据行列数与非零数判断是否稠密。
- `GetWeight(i)`：取样本权重；未提供权重时返回 `1.0`。
- `SetInfo(...)` / `GetInfo(...)`：通过 array interface 设置或读取元信息。
- `SetFeatureInfo(...)` / `GetFeatureInfo(...)`：设置或获取特征名/特征类型。
- `LoadBinary(...)` / `SaveBinary(...)`：读写元信息二进制表示。
- `IsRanking()`、`HasCategorical()`、`Cats()`：查询排序分组和类别信息。

### 3.3 批次与页面数据结构

`DMatrix` 暴露的是批次迭代接口。底层根据数据矩阵实现、算法需要、设备和 `BatchParam` 生成相应页面。

- `BatchParam` 描述批次或缓存的构造方式。关键字段包括最大 bin 数 `max_bin`、近似 sketch 的 Hessian span、是否重建索引、稀疏阈值，以及 GPU 外存预取复制选项。`MakeCache()` 生成用于描述已生成 gradient index 的缓存参数。
- `HostSparsePageView` 是 CSR 页面只读视图，包含行偏移 `offset` 与稀疏元素 `data`，`operator[]` 返回一行元素 span。
- `SparsePage` 是 CSR 形式的稀疏批次，`offset`、`data` 使用 `HostDeviceVector`，并以 `base_rowid` 标识页面首行。提供转置、排序、重索引和追加批次等操作。
- `CSCPage`、`SortedCSCPage` 基于 `SparsePage`，分别表达列式与已排序列式页面用途。
- `ExtSparsePage` 是对外导出用的稀疏页包装，不让导出接口直接把内部页作为可变对象使用。
- `EllpackPage`、`GHistIndexMatrix` 是前置声明的算法专用页面类型：前者用于紧凑的量化特征表示，后者是 histogram 算法使用的 gradient index。其定义位于其他头文件。
- `BatchIteratorImpl<T>` 是批次迭代器的多态实现接口；`BatchIterator<T>` 以 `shared_ptr` 持有它并提供 `operator*`、`operator++`、`AtEnd()` 和 `Page()`；`BatchSet<T>` 包装起始迭代器，使批次可用于 range-for。

### 3.4 `DMatrix`

`DMatrix` 是训练、更新器和预测器共同使用的数据抽象。矩阵持有或组织特征数据；标签、权重等放在 `Info()` 返回的 `MetaInfo` 中。它属于训练数据的数据布局/访问路径，**模型持久化走的是另一条路径**：模型通过 `Learner`、booster 等模型对象的序列化接口保存和加载，不会把 DMatrix 的训练页当作模型保存。

关键虚接口：

- `Info()`：读取或修改元信息。
- `Ctx()`：获取创建矩阵时关联的运行上下文。
- `NumBatches()`、`BatchPtr()`：查询批次数和批次行边界。
- `Slice(ridxs)`：按行切片。
- `SetInfo(...)`：方便地更新元信息。
- `Load(uri)`、`Create(...)`：从 URI、适配器或外部数据迭代器创建矩阵。模板 `Create` 覆盖普通适配器、Quantile DMatrix、外存矩阵和外存 Quantile DMatrix。
- `GetBatches<T>(...)`：按页面类型访问批次。显式特化将类型映射到具体访问路径：`SparsePage`、`CSCPage`、`SortedCSCPage`、`EllpackPage`、`GHistIndexMatrix`、`ExtSparsePage`。
- `PageExists<T>()`：查询对应页面是否已存在。
- `Cats()` / `CatsShared()`：访问类别元数据。

具体派生矩阵实现 protected 页面工厂：`GetRowBatches()`、`GetColumnBatches()`、`GetSortedColumnBatches()`、`GetEllpackBatches()`、`GetGradientIndex()`、`GetExtBatches()`。这样算法通过统一接口请求需要的表示，矩阵实现负责提供或生成页面。

### 3.5 `ExtMemConfig`

`ExtMemConfig` 描述外部内存矩阵缓存策略，包含 cache 前缀、是否使用主机缓存、GPU cache 比例、页面最小大小、缺失值和线程数；还有供测试控制硬件解压比例及回退行为的字段。该配置由 `DMatrix::Create` 外存创建重载使用。

---

## 4. `learner.h`：面向训练的顶层对象

### 4.1 `PredictionType`

该枚举把预测请求类型归一化为普通值、margin、贡献度、近似贡献度、交互贡献度、近似交互贡献度或叶节点索引。它供 `Learner::InplacePredict` 等调用区分输出语义。

### 4.2 `Learner`

`Learner` 继承：

- `Model`：负责模型 JSON 载入/保存。
- `Configurable`：负责配置 JSON 载入/保存。
- `dmlc::Serializable`：支持 dmlc stream 序列化。

它是用户侧的训练/推理门面，通常由 C API 或语言绑定持有。接口主要分为以下几组：

**训练和评估**

- `Configure()`：基于当前参数创建或重新配置子模块。
- `UpdateOneIter(iter, train)`：用配置的目标函数计算梯度并完成一轮更新。
- `BoostOneIter(iter, train, in_gpair)`：使用外部提供的梯度进行定制 boosting；注释明确梯度容器调用后可能被修改。
- `EvalOneIter(iter, data_sets, data_names)`：在多个数据集上运行已配置指标并返回格式化结果。

**预测和模型分析**

- `Predict(...)`：通过 DMatrix 生成预测，可控制 margin、树层范围、训练模式、叶节点、SHAP 贡献和交互贡献等。
- `InplacePredict(...)`：对 proxy DMatrix 执行原位预测，使用 `PredictionType` 指定输出类型。
- `CalcFeatureScore(...)`：按指定重要性类型、可选树范围计算特征分数。
- `DumpModel(...)`：将模型以指定格式导出，可附带统计信息。
- `Slice(...)`：按 boosting layer 对模型切片。

**模型、参数和属性**

- `BoostedRounds()`、`Groups()`、`GetNumFeature()`：查询轮数、输出组和特征数。
- `SetParams(...)`、`SetParam(...)`：批量或单项设置参数。`SetParam` 的 booster 属性不会随模型保存。
- `SetAttr`、`GetAttr`、`DelAttr`、`GetAttrNames`：管理会持久化的 booster 属性。
- `SetFeatureNames` / `GetFeatureNames`、`SetFeatureTypes` / `GetFeatureTypes`、`Cats()`：管理/查询模型特征元数据。
- `Reset()`：释放训练期间维护的数据缓存。
- `Ctx()`、`GetConfigurationArguments()`、`GetThreadLocal()`：查询运行上下文、当前配置参数和线程局部 API 状态。
- `Create(cache_data)`：构造 Learner 实例，并以矩阵列表建立预测缓存关联。

这里需要区分两类“保存”：`SetAttr` 管理的是会随 booster 保存的模型属性；`SetParam` 注释说明参数属性不会随 booster 保存。整个模型的持久化通过 `Model`/`Learner` 的 `SaveModel`、`LoadModel` 和 dmlc `Serializable` 接口完成。模型保存面向可部署模型；运行时快照则用于保存更完整状态，二者兼容性语义不同。

### 4.3 `LearnerModelParam` 与 `MultiStrategy`

`MultiStrategy` 规定多目标建模方式：

- `kOneOutputPerTree`：各输出使用各自的树。
- `kMultiOutputTree`：一棵树的叶节点保存多个输出。

`LearnerModelParam` 保存 booster 与树模型共享的模型级信息：

- `num_feature`：特征数。
- `num_output_group`：类别/输出组数。
- `task`：由目标函数确定的任务类型 `ObjInfo`。
- `multi_strategy`：上述多目标策略。
- 私有 `base_score_`：初始化 margin 的全局偏置，使用线性代数向量保存。

关键方法：

- 构造函数结合上下文、旧式用户参数、base score、任务和多目标策略初始化模型参数。
- `BaseScore(ctx)` / `BaseScore(device)`：以对应设备的向量视图读取初始偏置。
- `Copy(...)`：复制模型参数。
- `IsVectorLeaf()`、`OutputLength()`、`LeafLength()`：判断叶子是否向量化，并返回输出/叶子宽度。
- `Initialized()`：检查特征数和输出组数是否已初始化。

`GradientBooster` 创建时接收 `LearnerModelParam`，树模型据此确定树结构和输出维度；因此它不仅是元数据，也约束后续树更新和预测张量形状。

### 4.4 `Learner` 的所有权关系

`Learner` 的 protected 成员体现了顶层协调关系：

- `obj_`：目标函数对象，负责从预测和 `MetaInfo` 计算梯度以及定义任务语义。
- `gbm_`：梯度提升器，接收梯度并负责模型迭代更新和预测调度。
- `metrics_`：评估指标集合。
- `ctx_`：上述对象共享的运行上下文。

因此典型一轮训练可概括为：目标函数产生 `GradientContainer` → booster 接收梯度并更新模型 → 树 booster 调用 updater → 更新预测缓存 → metric 用预测与 DMatrix 元信息评估数据。分布式模式下，训练算法在适当阶段还会经 collective 层同步统计量。`Learner` 对外屏蔽了各子模块的创建、配置与调用细节。

---

## 5. `gbm.h`：梯度提升模型接口

### 5.1 `GradientBooster`

`GradientBooster` 继承 `Model` 与 `Configurable`。构造时保存 `Context const* ctx_`，因此生命周期上要求传入上下文至少与 booster 一样长。

核心接口如下：

| 接口 | 职责 |
|---|---|
| `Configure(cfg)` | 配置训练参数和模型参数；调用训练/初始化前必须完成配置 |
| `BoostedRounds()` | 返回已训练的 boosting 轮数 |
| `ModelFitted()` | 判断当前模型是否已有训练内容 |
| `DoBoost(dmat, in_gpair, prediction, obj)` | 用梯度更新模型；同时接收预测缓存和目标函数 |
| `PredictBatch(dmat, out_preds, training, begin, end)` | 对 DMatrix 批量预测，可用缓存，指定树层范围和训练模式 |
| `InplacePredict(...)` | 对代理矩阵原位预测；基类默认报不支持，特定 booster 可覆盖 |
| `PredictLeaf(...)` | 输出每个样本在树上的叶索引 |
| `PredictContribution(...)` | 输出特征贡献度，可选近似算法 |
| `PredictInteractionContributions(...)` | 输出特征交互贡献度 |
| `DumpModel(...)` | 导出 booster 模型 |
| `FeatureScore(...)` | 计算特征重要性分数 |
| `Slice(...)` | 按 boosting layer 切片；基类默认不支持 |
| `Cats()` | 访问类别信息；基类默认不支持 |

`DoBoost` 的输入 `GradientContainer` 由目标函数或自定义训练路径准备；树 booster 会进一步调用 `TreeUpdater`。`PredictionCacheEntry` 是预测缓存，允许更新器/booster 增量更新已缓存预测，而不是每轮从所有树重新计算。

### 5.2 注册表与实现选择

`GradientBoosterReg` 是 dmlc 注册表项，其工厂签名接收 `LearnerModelParam const*` 和 `Context const*`，返回 `GradientBooster*`。`XGBOOST_REGISTER_GBM(UniqueId, Name)` 将具体实现注册为名称。`GradientBooster::Create(name, ctx, learner_model_param)` 按配置名称创建实现。

这使 `Learner` 可以使用参数中的 booster 名称选择 `gbtree` 或 `gblinear`，而不需要在接口层硬编码具体类。不同 booster 对 tree updater/predictor 的内部使用也不同：本章的 `TreeUpdater` 与 `Predictor` 主要是 `gbtree` 的下层接口。

---

## 6. `tree_updater.h`：树的构造和修改

### 6.1 `TreeUpdater`

`TreeUpdater` 继承 `Configurable`，保存非拥有型 `Context const* ctx_`。它定义对一组树进行建树或修改的接口：

- `Configure(args)`：配置 updater。
- `CanModifyTree()`：判断是否能修改已存在树，默认返回 `false`。构树型 updater（如 histogram grower）通常创建新树，prune 等 updater 可处理现有树。
- `Update(param, gpair, p_fmat, out_position, out_trees)`：用训练参数、梯度和矩阵更新树。
- `Name()`：返回 updater 名称。
- `Create(name, ctx, task)`：按名称和任务创建 updater。

`Update` 的关键参数：

| 参数 | 含义 |
|---|---|
| `tree::TrainParam const* param` | 建树超参数，如深度、正则化和分裂约束 |
| `GradientContainer* gpair` | 用于分裂增益和叶值计算的梯度统计；非 const 表示实现可整理/变换输入 |
| `DMatrix* p_fmat` | 特征和元信息访问入口，updater 根据算法请求相应页面 |
| `Span<HostDeviceVector<bst_node_t>> out_position` | 每行/样本当前落入的节点位置；采样移除行用按位取反形式编码 |
| `vector<RegTree*> const& out_trees` | 待更新树的非拥有指针集合，updater 修改其内容 |

一次调用中的所有树共享同一组统计信息，但可能使用不同随机种子。通常一次传入一棵树；随机森林式训练可能一次传入多棵树。

### 6.2 updater 注册

`TreeUpdaterReg` 注册工厂接收 `Context const*` 和 `ObjInfo const*`，返回 updater 实例。`ObjInfo` 让实现根据回归、分类、排序等任务定制行为。`XGBOOST_REGISTER_TREE_UPDATER` 用字符串名称注册具体实现。

在 `gbtree` 中，updater 名称序列来自配置；GBTree 根据序列创建并配置多个 updater，按次序传递树、梯度及样本位置。不同 updater 可以承担 grow、prune、refresh 等不同阶段。具体链路见 `src/gbm/gbtree.cc`。

---

## 7. `predictor.h`：树模型预测器与预测缓存

### 7.1 `PredictionCacheEntry`

预测缓存项由两部分组成：

- `predictions`：`HostDeviceVector<float>`，保存预测，可根据设备放在主机或设备端。
- `version`：缓存对应的树层版本数。

`Update(v)` 增加版本，`Reset()` 归零。缓存版本使 `gbtree` 能判断已有预测覆盖了多少层，并仅补算新增树的贡献。

### 7.2 `PredictionContainer`

`PredictionContainer` 继承 `DMatrixCache<PredictionCacheEntry>`，默认最多缓存 64 个 DMatrix 的预测结果。`Cache(matrix, device)` 取得对应矩阵缓存项，并在非 CPU 设备上将预测向量设到目标设备。

该容器解决两个问题：按输入矩阵复用预测结果，以及使缓存位置与设备匹配。`DMatrixCache` 是按矩阵对象关联的缓存基础设施，声明位于 `xgboost/cache.h`。

### 7.3 `Predictor`

`Predictor` 保存非拥有型 `Context const* ctx_`，定义单个树模型预测实现的能力。典型派生类包括 CPU、CUDA 和 SYCL predictor（若相应构建支持）。

- `Configure(args)`：配置 predictor 并注册输入矩阵缓存。
- `InitOutPredictions(info, out_predt, model)`：根据矩阵元信息和 GBTree 模型初始化输出预测，例如应用 base score。
- `PredictBatch(dmat, out_preds, model, tree_begin, tree_end, tree_weights_override)`：为矩阵批量累计指定树范围的预测，可接收 DART 等场景的临时树权重。
- `InplacePredict(proxy_dmat, model, missing, out_preds, tree_begin, tree_end)`：尝试直接消费代理矩阵；返回 `false` 表示当前 predictor/输入组合无法处理，调用方可回退到其他路径。
- `PredictLeaf(...)`：输出叶索引。
- `PredictFromLeafIds(leaf_ids, trees, out_preds)`：已有叶 ID 时，将对应叶值贡献加入预测矩阵。
- `PredictContribution(...)`：计算特征贡献，可选近似及条件贡献模式。
- `PredictInteractionContributions(...)`：计算交互贡献。
- `Create(name, ctx)`：按名称创建 predictor。

### 7.4 与 GBTree 的关系

`Predictor` 面向单个 `GBTreeModel` 的具体执行策略；`GradientBooster` 则是更高层 booster 接口，负责选择 predictor、协调树范围、训练缓存及输出语义。GBTree 通常根据设备创建 CPU/GPU/SYCL predictor，并在预测请求中选择合适实现。因而二者职责不同：

- `GradientBooster::PredictBatch` 是 booster 级调用入口。
- `Predictor::PredictBatch` 是 GBTree 使用的后端执行接口。

不是每个 booster 都必须使用 `Predictor`；例如 `gblinear` 的预测可由其自身实现。

### 7.5 predictor 注册

`PredictorReg` 的工厂签名接收 `Context const*` 并创建 predictor。`XGBOOST_REGISTER_PREDICTOR` 按名称注册实现。设备上下文参与创建/配置，但名称注册和 `Context` 设备判断是不同层次：前者选择实现类，后者让实现知道当前运行设备。

---

## 8. 六个接口之间的调用关系

### 8.1 训练一轮

```text
Learner::UpdateOneIter
  ├─ DMatrix::Info()                    读取标签、权重等 MetaInfo
  ├─ GradientBooster/Predictor          取得当前模型预测
  ├─ ObjFunction                        根据预测与 MetaInfo 生成梯度
  ├─ GradientBooster::DoBoost
  │    └─（gbtree）TreeUpdater::Update
  │         ├─ DMatrix::GetBatches<T>    读取算法所需页面
  │         ├─ Context                  选择设备、线程和随机数路径
  │         ├─ collective（分布式时）   同步训练统计量
  │         └─ 修改 RegTree，填充 out_position
  │    └─ 更新 PredictionCacheEntry
  └─ Metric                              评估预测与数据
```

数据读取/布局、运行设备、训练算法和评估在这个流程中协同，但职责不同：`DMatrix` 供应训练数据，`Context` 提供运行环境，目标函数产生梯度，booster/updater 改变模型，metric 汇总质量指标，collective 在分布式情形提供 worker 间同步。

### 8.2 批量预测

```text
Learner::Predict
  └─ GradientBooster::PredictBatch
       ├─ PredictionContainer / PredictionCacheEntry
       └─（gbtree）Predictor::PredictBatch
            ├─ GBTreeModel / RegTree
            ├─ DMatrix 或对应批次页
            └─ Context / 设备向量
```

原位预测则由 `Learner::InplacePredict` 传递代理 DMatrix 和 `PredictionType`；booster/predictor 可报告是否能够直接处理输入。

### 8.3 配置、模型参数和设备如何传递

1. 用户参数进入 `Learner`，其中设备、线程和随机种子更新 `Context`。
2. 目标函数确定任务类型与输出目标数，Learner 建立 `LearnerModelParam`。
3. `GradientBooster::Create` 接收 `Context` 和 `LearnerModelParam`，构建所选 booster。
4. GBTree 按配置创建 `TreeUpdater`，并按设备创建或选择 `Predictor`。
5. updater/predictor 调用 `DMatrix` 请求数据批次；数据页本身可能是主机或设备可访问的表示。

### 8.4 模型保存与训练数据 I/O 的边界

```text
训练数据路径：外部数组/文件/迭代器 → DMatrix → MetaInfo + 数据批次
模型持久化路径：Learner → Booster/Objective/模型参数 → JSON/UBJSON 或 dmlc stream
```

训练数据的布局是为了算法访问、缓存和分批计算服务；模型持久化记录预测所需的模型结构和参数。模型文件并不要求包含原始训练矩阵。另一方面，训练快照可以保存比部署模型更多的运行状态，因此不应把 model save/load 与任意训练状态 checkpoint 当作同一语义。

---

## 9. 依赖关系图

```text
                         外部 API / 语言绑定
                                 │
                                 ▼
                              Learner ───────────── 模型保存/加载
                          ┌──────┼────────┐
                          │      │        │
                          ▼      ▼        ▼
                     Objective  Booster  Metric
                                  │
                      ┌───────────┴──────────┐
                      ▼                      ▼
                 TreeUpdater              Predictor
                      │                      │
                      └──────────┬───────────┘
                                 ▼
                         DMatrix / MetaInfo
                                 ▲
                                 │
                     外部数据适配与数据 I/O

          Context ──► 设备/线程/随机数/后端分发
          HostDeviceVector + 资源设施 ──► 数据驻留/同步/传输
          Collective ──► 训练阶段 worker 间通信
          参数/注册/日志/错误/缓存 ──► 横跨上述功能链
```

可按“依赖方向”理解：

- 外部 API/语言绑定将输入与配置传到 `Learner`；`Learner` 依赖 `GradientBooster`、目标函数、指标、`Context` 和 `DMatrix`，是协调者。
- `GradientBooster` 依赖 `Context` 和模型级参数；树 booster 再依赖 updater 与 predictor。
- `TreeUpdater`、`Predictor` 都依赖 `Context` 与 `DMatrix`，但用途不同：前者更改树，后者计算预测。
- `DMatrix` 自身关联创建时的上下文，并持有/提供元信息与数据页；它不负责模型训练算法，也不是模型持久化容器。
- `Context` 是横向运行服务，不拥有 booster、矩阵或 updater；设备内存数据传输由设备向量及后端资源设施共同完成。
- `LearnerModelParam` 将目标、输出维度和 base score 等模型语义传给 booster/树模型；它不同于线程/设备等运行时 `Context`。
- `Metric` 读取预测和数据评估结果；分布式通信由训练组件在需要时经 collective 层使用，不与设备分发或矩阵布局混为一谈。
- 模型持久化沿 `Learner`/booster 的序列化接口进行；数据文件读取沿适配器、loader 和 `DMatrix` 构建路径进行。

## 10. `include/xgboost/` 头文件的后端相关性

本节只分析公共头文件，不涉及 `src/` 中的设备实现。这里的“后端相关”包括两种情况：头文件直接出现 CUDA/SYCL 名称、条件编译或设备函数标记；以及头文件接口本身通用，但使用了可驻留在设备端的数据类型。接口通用不代表设备执行实现已经存在。

### 10.1 直接包含设备或编译器假设的头文件

| 文件及位置 | 当前后端相关内容 | 新后端的适配点 |
|---|---|---|
| [`context.h`](../include/xgboost/context.h)（21、28–60、224–289、319–323 行） | `CUDAContext`、设备名称和 `DeviceOrd` 明确列出 CPU/CUDA/SYCL；有 `CUDACtx()`、`MakeCUDA()`，并提供两路 CPU/CUDA 和三路 CPU/CUDA/SYCL 分发。 | 若新设备要成为统一的 `device` 值，需要增加名称、枚举、判断/构造接口，并与设备解析、上下文创建和分发逻辑配套。若后端由插件私有管理，可不加入 `DeviceOrd`，但核心将无法统一选择和识别它。 |
| [`base.h`](../include/xgboost/base.h)（51–66 行） | `XGBOOST_DEVICE`、`XGBOOST_HOST_DEV_INLINE`、`XGBOOST_DEV_INLINE` 只识别 CUDA 编译器宏；非 CUDA 时宏为空。 | 若新编译器要求显式设备标记，要定义对应展开，并区分 device-only 与 host/device 双端语义。不能直接把所有现存标记改为 device-only，因为部分函数可能也由 host 调用。 |
| [`host_device_vector.h`](../include/xgboost/host_device_vector.h)（61–65、70–149 行） | 有 CUDA 编译器专用测试钩子；`GPUAccess` 表达主机与设备访问一致性；`HostDeviceVector` 暴露 `DeviceOrd`、device pointer/span、host pointer/span、访问权限、拷贝和设备切换接口。 | 要支持新后端，需使底层实现能够分配/释放新设备内存、维护主机与设备副本状态、实现复制/同步，并保证访问标记语义正确。该公共接口不直接规定具体运行时 API。 |
| [`linalg.h`](../include/xgboost/linalg.h)（32–39、122–150、294、597–605、664–672、687–698、777–811、855–872、1008 行） | `LINALG_HD` 只展开为 CUDA host/device；有 `__CUDA_ARCH__` 分支；`TensorView` 保存 `DeviceOrd`；张量通过 `HostDeviceVector` 获取对应指针；array interface 对 CUDA stream 有特殊处理；部分操作显式判断 CUDA。 | 新后端需适配设备函数标记、设备端可编译性、张量数据指针/存储切换，以及对外数组接口的同步语义。若后端不使用 CUDA stream，应避免错误复用 CUDA stream 标记。 |
| [`span.h`](../include/xgboost/span.h)（42–44、78–131、175 行以后） | CUDA 编译时包含 `cuda_runtime.h`；kernel 检查区分 CUDA 和 SYCL device 编译；大量 span、迭代器和算法函数使用 `XGBOOST_DEVICE`。 | 若新设备 kernel 要消费 `Span`，需验证设备标注、指针/迭代器可用性、标准库调用和错误检查语义。若设备端不支持终止/异常，要为 `KERNEL_CHECK` 提供合适策略。 |
| [`byteswap.h`](../include/xgboost/byteswap.h)（19–99 行） | `__CUDA_ARCH__` 分支内有 CUDA `__device__` 字节序实现。 | 新后端若从设备代码调用字节序操作，需要提供可设备编译的实现或改成由后端可识别的通用设备函数机制。 |
| [`tree_model.h`](../include/xgboost/tree_model.h)（90–168、256–266、469–507 行） | 树节点的读取/修改函数使用 `XGBOOST_DEVICE`；树节点、统计量及类别数据按 `DeviceOrd` 由 `HostDeviceVector` 提供设备视图。 | 新后端若在设备端遍历树，需确保节点访问器可由其 kernel 调用，并使树数据可通过后端向量驻留和访问。只适配函数宏而不适配向量存储并不足够。 |
| [`global_config.h`](../include/xgboost/global_config.h)（16–32 行） | `use_rmm` 和 `use_cuda_async_pool` 是 GPU/CUDA 内存池相关的全局参数。 | 若新后端要提供全局内存池配置，应增加明确的后端选项和实现语义；CUDA 专有配置不应被误用为通用 GPU 配置。 |
| [`data.h`](../include/xgboost/data.h)（211–212、269–273、505–539 行） | 有 `SetInfoFromCUDA` 私有入口；`BatchParam::prefetch_copy` 注释指 GPU 外存；`ExtMemConfig` 有 host/GPU cache 比率、页面大小及硬件解压测试字段。DMatrix/批次接口整体是通用抽象。 | 若新后端要接收设备端元信息或支持设备外存，需要定义导入、驻留、缓存和同步语义；现有 CUDA 专用入口不会自动识别新设备数组。 |
| [`c_api.h`](../include/xgboost/c_api.h)（282–308、575–604 行及 CUDA 预测说明处） | 暴露 CUDA array/columnar 输入和 proxy 输入接口；其数据协议明确使用 CUDA array interface。 | 如果新后端需要 C API 零拷贝接收设备数组，应定义适合它的数据协议、指针生命周期及同步规则，并新增或明确扩展入口。不能假设 CUDA array interface 本身就是所有设备通用的协议。 |

### 10.2 接口通用，但携带设备数据的头文件

下列文件没有明显的 CUDA/SYCL kernel 语法或专用运行时调用；主要通过 `Context`、`DeviceOrd`、`HostDeviceVector`、`TensorView` 等抽象间接依赖设备支持。通常优先实现新后端所需的底层容器和算法，不必为每种设备复制一套公共接口。

| 文件 | 间接设备关联 | 新后端通常需要检查的内容 |
|---|---|---|
| [`learner.h`](../include/xgboost/learner.h) | 预测输出使用 `HostDeviceVector`；`LearnerModelParam::BaseScore` 按 `Context`/`DeviceOrd` 提供向量视图。 | 输出向量和 base score 是否能在新设备上访问；接口通常不用改。 |
| [`gbm.h`](../include/xgboost/gbm.h) | booster 的训练/预测接口传入 DMatrix、梯度和设备向量，并保存 `Context`。 | 新 booster 路径能否消费新设备上的梯度和预测缓存；抽象接口通常可复用。 |
| [`tree_updater.h`](../include/xgboost/tree_updater.h) | `Update` 接收 DMatrix、GradientContainer 和设备向量形式的行位置，并持有 Context。 | 新 updater 所需的数据页面和梯度视图能否从新后端获得；通常实现派生类即可。 |
| [`predictor.h`](../include/xgboost/predictor.h) | 预测缓存和输出使用 `HostDeviceVector`，创建时接收 Context。 | 新 predictor 的模型数据、输入批次和输出是否在目标设备可访问；通常实现新 predictor 即可。 |
| [`gradient.h`](../include/xgboost/gradient.h) | `GradientContainer::ValueGrad(ctx)` 按 `ctx->Device()` 获取矩阵视图。 | `linalg::Matrix::View(DeviceOrd)` 是否支持新设备。 |
| [`multi_target_tree_model.h`](../include/xgboost/multi_target_tree_model.h) | 多目标树的字段保存在 `HostDeviceVector`；叶权重按 `DeviceOrd` 返回设备 span。 | 新设备侧是否可访问这些结构化数组，是否需要相应数据拷贝或布局。 |
| [`metric.h`](../include/xgboost/metric.h) | 指标接收设备向量预测和 DMatrix。 | 该接口不保证指标会在目标设备上执行；需检查实现是否有对应设备路径或可接受的主机回退。 |
| [`objective.h`](../include/xgboost/objective.h) | 梯度和预测变换接口使用 HostDeviceVector、MetaInfo 和矩阵。 | 目标函数实现是否能在新设备上计算，元信息是否可访问；接口通常不变。 |
| [`linear_updater.h`](../include/xgboost/linear_updater.h) | updater 的模型权重/相关数据可经 HostDeviceVector 访问。 | 若需设备训练，提供后端计算实现并确保向量后端可用。 |
| [`cache.h`](../include/xgboost/cache.h) | 通用缓存模板可缓存含设备数据的对象，但不定义设备内存行为。 | 验证缓存对象的生命周期、失效策略和异步操作同步由后端使用方正确处理。 |

### 10.3 未发现显式计算后端绑定的头文件

以下头文件中没有发现 CUDA/SYCL 编译宏、设备函数标记或后端专用运行时接口；通常无需仅为新增计算后端修改：

- [`model.h`](../include/xgboost/model.h)：模型和配置抽象。
- [`parameter.h`](../include/xgboost/parameter.h)：参数解析工具。
- [`task.h`](../include/xgboost/task.h)：任务/目标信息。
- [`json.h`](../include/xgboost/json.h)、[`json_io.h`](../include/xgboost/json_io.h)：JSON 表示与 I/O。
- [`feature_map.h`](../include/xgboost/feature_map.h)：特征映射。
- [`intrusive_ptr.h`](../include/xgboost/intrusive_ptr.h)：侵入式指针。
- [`string_view.h`](../include/xgboost/string_view.h)：字符串视图。
- [`logging.h`](../include/xgboost/logging.h)：日志接口。
- [`windefs.h`](../include/xgboost/windefs.h)：Windows 平台兼容定义；属于操作系统差异，而非计算设备后端。
- [`version_config.h`](../include/xgboost/version_config.h)：版本信息。

### 10.4 新后端适配优先级

仅从 `include/xgboost/` 看，新增后端可以先复用 `Learner`、`GradientBooster`、`TreeUpdater`、`Predictor` 等算法契约；需要优先验证的共享边界则是：

1. **设备身份和分发**：`context.h` 的设备类型、ordinal、上下文和分发语义是否足够。
2. **设备代码可调用性**：`base.h`、`span.h`、`linalg.h`、`byteswap.h` 和 `tree_model.h` 中的设备函数能否由新编译器正确编译和调用。
3. **数据驻留和同步**：`host_device_vector.h` 及其消费者能否表示新设备内存、复制和访问状态。
4. **设备数据输入**：`data.h`、`c_api.h` 是否需要新数组协议、外存缓存或元信息导入路径。
5. **专用全局配置**：只有当新后端确实提供内存池等全局能力时，才扩展 `global_config.h`。

简言之，`include/xgboost/` 并非完全后端无关：算法接口大多可复用，设备身份、函数注解、内存访问和部分外部数据接口已经包含 CUDA/SYCL 假设。适配时应只修改无法表达新后端需求的共享边界，并确认底层设备实现与这些接口语义一致。

---

## 11. 源码阅读建议

建议按以下顺序跟踪一次调用：

1. 从 `Learner` 的抽象接口开始，对照 `src/learner.cc` 中的 `LearnerImpl`。
2. 从 `GradientBooster::Create` 跟到 `src/gbm/gbm.cc`，再进入 `src/gbm/gbtree.cc` 或 `src/gbm/gblinear.cc`。
3. 对树训练继续跟进 `TreeUpdater::Create`、`src/tree/tree_updater.cc` 和具体 updater。
4. 对树预测跟进 `Predictor::Create`、`src/predictor/predictor.cc` 和 CPU/GPU/SYCL predictor。
5. 从 updater 中的 `DMatrix::GetBatches<T>` 追踪到具体矩阵实现和页面类型。
6. 查设备路径时对照 `Context::DispatchDevice`、`HostDeviceVector` 和后端实现；不要把 `DeviceOrd` 的选择误当成该功能在所有后端都有实现。
