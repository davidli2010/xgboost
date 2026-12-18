# XGBoost Predictor 实现与新后端适配分析

> 本文以当前仓库代码为准，重点解释 `gbtree` 的预测器接口、CPU/CUDA/SYCL 实现及新增后端的工程工作。主要代码位置：`include/xgboost/predictor.h`、`src/predictor/`、`plugin/sycl/predictor/`、`src/gbm/gbtree.{h,cc}`、`src/learner.cc`。预测器只负责树模型的求值，不负责构造树；模型序列化也不依赖某个执行后端。

## 1. 先建立整体概念

### 1.1 Predictor 是什么

梯度提升树模型可看作一组决策树。对一行特征，单棵树从根节点开始，根据节点所检查的特征值逐级走向左子树、右子树或缺失值默认子树，直到叶子；叶子保存该树对一个或多个输出的增量。模型预测是初始化分数加上所选树的叶子增量（可能再乘每棵树的权重）。`Predictor` 是这套“把数据行送入树并累计结果”运算的执行后端抽象。

它不是用户配置中的训练算法，也不是树构造器。当前用户通过 `device` 和输入数据位置影响运行时后端选择；旧的 `predictor` 参数已移除。树模型 `GBTreeModel` 保存树、树到输出组的映射、迭代边界和可选 DART 权重；预测器读取模型并计算输出，不修改树模型。

### 1.2 预测器在调用链中的位置

普通预测大致经过：

1. 用户 API（Python/R/C API 等）请求预测。
2. `Learner::Predict`（`src/learner.cc`）配置并检查模型，区分普通值、margin、叶节点编号、SHAP 特征贡献和交互贡献。
3. 普通预测通过 `PredictRaw` 进入 `GBTree::PredictBatch`；后者处理 DART 训练期 dropout、缓存和迭代范围。
4. `GBTree::PredictBatchImpl` 将“迭代轮次”转换为具体树编号，并调用 `GetPredictor` 选后端，必要时调用 `InitOutPredictions` 初始化输出，再调用 `PredictBatch` 累加树结果。
5. `Learner` 将 margin 转为用户所需结果：普通值调用 objective 的 `PredTransform`，margin 则保留原始分数。

`inplace_predict` 走 `GBTree::InplacePredict`：输入通常是 `DMatrixProxy`，后端直接消费 array/CSR/columnar 等 adapter，避免先完整构造常规 `DMatrix`。若数据所在设备和模型 context 不匹配，GBTree 会告警并尝试转成常规矩阵再走批量预测。叶子、贡献和交互预测由 GBTree 分发至相应 predictor 方法；其中 SHAP 的输出语义和普通分数不同。

注意训练阶段也会调用 Predictor：`GBTree::DoBoost` 获取当前训练集已有预测，随后利用 updater 返回的叶位置通过 `PredictFromLeafIds` 快速增量更新预测缓存。因此 Predictor 不只是推理路径。

### 1.3 使用场景

- **训练期预测缓存**：避免每轮重新计算已有树输出；新树建完后用 updater 产生的 leaf id 累加叶值。
- **批量预测**：对已构造的 `DMatrix` 预测，支持行分批/外存页面。
- **原地预测**：对单批代理输入直接求值，适用于 Python/C API 的 array、CSR、设备数组/columnar 数据等，减少数据物化与拷贝。
- **特殊输出**：逐树叶子编号、SHAP 特征贡献、SHAP interaction。不是所有后端都原生支持所有形式。
- **迭代区间与 DART**：按 boosting iteration 截取树范围；DART 需要应用每树权重，训练 dropout 还可能临时把被 drop 树权重置零。

## 2. 关键数据结构和表示

### 2.1 模型与树

`gbm::GBTreeModel`（`src/gbm/gbtree_model.h`）的主要成员：

| 字段 | 含义 |
|---|---|
| `trees` | 按模型顺序排列的 `RegTree` 树集合。树可为标量叶或多目标向量叶。 |
| `tree_info` | 每棵标量树对应的输出组（类别/目标）编号；向量叶树直接给多个目标输出。 |
| `iteration_indptr` | 前缀和边界：第 i 轮的树范围为 `[indptr[i], indptr[i+1])`。一轮可能含多个输出组及并行树。 |
| `weight_drop` | 可选逐树权重；空表示全为 1，DART 使用非空权重。 |
| `Cats()` | 模型类别特征编码信息，预测时可能要把输入类别 ordinal 重编码到模型类别域。 |
| `learner_model_param` | 特征数、输出组数、base score 等全局模型参数。 |

预测器常将 `RegTree` 包装成只读的 `ScalarTreeView` 或 `MultiTargetTreeView`。`GBTreeModelView`（`src/predictor/gbtree_view.h`）创建选定树区间的 view，并持有树视图所需的 host/device 缓冲；构建时用模型 mutex 避免并发访问引发的树视图传输竞态。CPU 将 view 放入 host vector，CUDA 复制 view 到设备容器。

### 2.2 输入矩阵和 adapter

`DMatrix` 是 XGBoost 的矩阵抽象，持有 `MetaInfo` 和一类或多类 batch/page。`MetaInfo` 包括行列数、非零数、feature type、类别信息以及可选 `base_margin` 等。常规行稀疏页 `SparsePage` 是 CSR 风格：`offset` 划分行，`data` 中每个 `Entry` 是 `(feature index, value)`。还可能有量化 `GHistIndexMatrix` 和 CUDA ELLPACK 页面。

`DMatrixProxy`（`src/data/proxy_dmatrix.h`）不是已物化矩阵，而是保存当前 batch 的 `std::any` adapter 和元信息。CPU `DispatchAny` 识别 Dense、Array、CSRArray、Columnar 等 host adapter；CUDA 另有 device adapter dispatch。`AdapterView`、`SparsePageView` 和 `GHistIndexMatrixView`（`src/predictor/data_accessor.h`）把不同存储布局转换成统一逐行特征视图。缺失特征通过未填充/NaN 表示，显式 `missing` 值由 inplace adapter 过滤。

缺失值不是简单的“零”：树节点记录 `DefaultChild`，NaN/缺失时走该默认子树。类别特征按类别集合做 membership 判断，并可能在预测中重编码；新后端必须正确保留这两类语义。

### 2.3 输出向量和缓存

`HostDeviceVector<float>`（`include/xgboost/host_device_vector.h`，简称 HDV）为 CPU/device 数据提供统一所有权与同步接口。访问 `HostVector()` 或 `DevicePointer()` 可能触发设备间传输，写后端时应明确当前数据驻留位置，避免意外复制或在错误设备/stream 上访问。

`PredictionCacheEntry` 包含：

- `predictions`：按样本优先的扁平输出，逻辑形状通常为 `[n_rows, OutputLength]`；多输出时每行紧邻存放各目标。
- `version`：已累计的 boosting iteration 数。它只对从第 0 轮开始、未加权的前缀预测可复用。

`PredictionContainer` 按 DMatrix 与线程管理缓存（上限 64）；底层 `DMatrixCache` 用弱引用避免矩阵释放后缓存永久存活。每次普通 `PredictBatchImpl` 决定是否可复用前缀：带权（包括 DART 权重）、从非零轮次开始或请求范围倒退时重新初始化；缓存有效时只算新增树。缓存初始化必须在正确时机发生，且实现应当是“累加树增量”，不能假设输出总为零。

`InitOutPredictions` 统一处理初始输出：先按 `[rows, output length]` 调整大小；若有 `base_margin`，复制并验证 shape；否则填充 base score（标量或每目标向量）。新后端应复用这个公共实现，而不是自制一个只覆盖零初始值的初始化器。

## 3. Predictor 接口契约

定义在 `include/xgboost/predictor.h`。构造函数接收 `Context const*`（设备、ordinal、线程等运行时上下文），`Configure(Args const&)` 默认无操作。

| 方法 | 输入/输出与契约 |
|---|---|
| `InitOutPredictions(info, out, model)` | 初始化输出形状和 base margin/base score；公共基类已有实现，可按需 override。 |
| `PredictBatch(dmat, cache, model, tree_begin, tree_end, weights_override)` | 对常规 `DMatrix` 的树区间求值并累加到既有 `cache.predictions`。`tree_end == 0` 按全部树处理。override 用于临时逐树权重（如 DART）。 |
| `InplacePredict(proxy, model, missing, cache, begin, end)` | 直接消费 proxy 当前输入；返回 `true` 表示该输入类型已处理，`false` 表示不支持，可供上层判错/回退。输出初始化通常由实现负责。 |
| `PredictLeaf(dmat, out, model, tree_end)` | 输出每行、每棵树的叶节点编号，布局大致为 `[rows, trees]`；这里的叶编号不是叶值。 |
| `PredictFromLeafIds(leaf_ids, trees, out_view)` | 将每棵树已知的每行 leaf position 解码为叶值，累加至二维输出 view。训练 updater 的增量缓存依赖它。 |
| `PredictContribution(...)` | 计算每特征贡献，参数含近似算法、条件特征；输出包含 bias 项，具体形状见接口注释与 SHAP 实现。 |
| `PredictInteractionContributions(...)` | 计算特征间交互贡献；输出更高维，使用者要遵守 SHAP layout。 |
| `Create(name, ctx)` | 经 DMLC Registry 按注册名构造实现；未注册会致命报错。 |

树范围有两种单位：公开/GBTree 层面常用 iteration（round），具体 Predictor 接口用 tree index。`detail::LayerToTree` 通过 `iteration_indptr` 转换。外部新增调用不要把 iteration 数直接当 tree id。

普通预测的树遍历公共规则位于 `src/predictor/predict_fn.h`：类别节点调用类别集合判断，数值节点比较 `fvalue < SplitCond`；缺失时返回 `DefaultChild`。对向量叶要将叶向量逐目标累计；标量多分类树则通过 `tree_info` 选择输出组。DART 权重必须在每棵树增量上应用。

## 4. 三类后端实现对比

| 维度 | CPU (`src/predictor/cpu_predictor.cc`) | CUDA (`src/predictor/gpu_predictor.cu`) | SYCL (`plugin/sycl/predictor/predictor.cc`) |
|---|---|---|---|
| 输入批量数据 | 优先可用的 GHist index 页面，否则 SparsePage；为行构建 `RegTree::FVec` | SparsePage 或量化 ELLPACK；不同 loader 统一读元素 | 当前主要遍历 SparsePage，准备压平后的 Node 和每棵树节点偏移 |
| 并行方式 | OpenMP；按密度选择行块（64 行）或逐行；块大于 1 时可转 array tree layout | GPU kernel，线程处理样本；SparsePage 可把特征装入 shared memory，ELLpack 直接 loader 读 | SYCL `parallel_for`，按设备 L2/子组大小/稀疏度估算 block；可选择特征值本地 buffer |
| 树表达 | host `ScalarTreeView`/`MultiTargetTreeView` | 设备端树 view variant | 自有紧凑 `Node` 数组，不直接复用通用树 view |
| 类别支持 | 支持；可通过 `MakeCatAccessor` 重编码类别 | 支持类别重编码及设备 accessor | `DeviceModel::Init` 明确对类别分裂 `LOG(FATAL)`，当前不支持 |
| 缺失处理 | FVec 标记 missing，按默认子节点遍历 | loader 返回 NaN，按默认子节点遍历 | 稀疏时 NaN/default child；dense buffer 按 feature 填值 |
| 多目标 | 支持标量多组和 vector leaf view | kernel 分发标量/向量 leaf | 当前常规 kernel按组累加；vector leaf支持应核对模型限制，不能假定与 CUDA 等价 |
| 加权 batch | 支持 model weights/override | 支持；将权重准备为 device 可读 HDV | 有任何模型权重或 override 即告警并委托 CPU |
| inplace | 支持识别的 host adapter、类别 columnar；用 `CheckProxyDMatrix` 校验维度 | CUDA proxy/device adapter，校验设备 ordinal，支持设备输入与 categorical cuDF | 明确委托 CPU |
| 叶编号 | 原生支持 | 原生 GPU kernel | 委托 CPU |
| 从 leaf id 累加 | CPU 并行，支持标量和 vector leaf | CUDA kernel/device view，支持标量和 vector leaf | CPU 输出委托 CPU；SYCL 输出支持标量 leaf，拒绝 vector leaf |
| SHAP/交互 | 支持精确/近似及条件贡献 | SHAP 精确路径；近似路径报错，条件参数未实现（接口参数被忽略） | 委托 CPU |

### 4.1 CPU 的主要实现策略

CPU 在 `PredictDMatrix` 里依据矩阵密度（阈值 0.125）选 block 策略：较密时 64 行一块，稀疏时 1 行一块。`LaunchConfig` 组合 block policy 与类别 accessor policy，再按页面类型建立统一 `FVec`。每个样本依次遍历树、取叶值、乘树权重并累加。块处理减少重复访问；多行块还可把树转为 array layout。类别重编码通过 accessor policy 局部组合，减少无类别情形的开销。

CPU 的 inplace 路径总是用 block 处理（proxy nnz 未知），对 adapter 类型做模板分发；仅对已知 host adapter 返回支持。叶贡献和 interaction 调用共享 interpretability/SHAP 代码。

### 4.2 CUDA 的主要实现策略

CUDA 按树 view 将子区间复制到 device，并在 CUDA stream 上 launch kernel。`LaunchConfig` 区分稠密/稀疏和类别 accessor，`SparsePageLoader`、`EllpackLoader`、`DeviceAdapterLoader` 屏蔽数据布局。稀疏页面若每 block 的特征缓冲能放进设备 shared memory，则预装一行特征；否则按需读。输出放在目标设备 HDV，树遍历和类别比较均在设备执行。

调用方应确保 `Context` ordinal 与数据设备一致；CUDA predictor 会显式检查 inplace adapter device，并按 context stream 执行。不要混用设备指针和 host view。

### 4.3 SYCL 的主要实现策略和限制

SYCL 将每棵树节点转换为自有 `Node`，用 `first_node_position` 定位每棵树起点，另存 tree group。预测主要直接访问 SparsePage；是否构造每行特征缓冲由读取成本估计决定。它提供批量预测的设备 kernel，但其余方法按能力委托 CPU，并对 batch 加权等情况明确警告。

因此，注册了 `sycl_predictor` 不意味着每个方法都在 SYCL 上执行，更不意味着能力与 CUDA 一致。开发新后端时应逐方法记录“原生实现/委托/不支持”，不要将接口完整性误认为能力完整性。

## 5. GBTree 如何选择后端

`GBTree::Configure` 创建并配置 CPU predictor；编译启用 CUDA 且可见 GPU 时创建 CUDA predictor；启用 SYCL 时创建 SYCL predictor。批量路径 `GetPredictor` 不只检查 `device`：多列块情形按 context 选设备后端；ELLpack 或设备可读 SparsePage 且 CUDA context 使用 GPU；某些 CUDA 训练续训情形优先 CPU，避免仅为预测复制整套 host 数据到 GPU；其余再按 CPU/CUDA/SYCL context 选取。

Inplace 路径则由 context 的 device 类型 dispatch 到 CPU/CUDA/SYCL 对应 predictor。后端拒绝 proxy adapter 时，需要保证返回值/错误语义和调用方 fallback 策略明确。注意 `predictor` 的设备选择与 tree updater（负责训练造树）的选择是不同组件；增加预测后端不会自动增加训练后端。

## 6. 新增后端：实现路线

### 路线 A：完整新 Predictor

适用于拥有新的执行设备、运行时和数据驻留方案，且需要 GBTree 自动选择它的情况。

1. **确定可见性与命名**：决定实现是主仓库编译单元还是可选 plugin；选择稳定 Registry 名称，例如 `my_device_predictor`。新增实现类继承 `xgboost::Predictor`，构造函数保存 `Context const*`。
2. **先实现最小正确批量预测**：支持一个基础 `DMatrix` page 格式，使用公共 tree view/遍历规则，正确初始化之外只累计所选树增量。支持多输出、树组、缺失默认方向、类别及可选树权重后再扩大支持面。
3. **实现/委托其余虚函数**：`PredictLeaf`、`PredictFromLeafIds`、SHAP/interaction、inplace。可持有 `Predictor::Create("cpu_predictor", ctx)`，将尚未优化或不支持该设备的数据/功能明确委托 CPU，方式可参考 SYCL；对不支持功能要么回退，要么给清晰错误，不能产生静默错误值。
4. **注册实现**：使用 `XGBOOST_REGISTER_PREDICTOR` 并在构建系统中加入源文件、设备宏/依赖。静态链接还要确保 registry translation unit 被链接：CPU/CUDA 在 `src/predictor/predictor.cc` 通过 `DMLC_REGISTRY_LINK_TAG` 强制链接；plugin 的注册链接方式须遵循相应 plugin 构建/加载机制。
5. **接入构造和路由**：在 `GBTree::Configure` 创建/配置该 predictor；在 `GetPredictor`、`InplacePredict` 的设备分支接入。若设备需增加公共设备类型，还要评估 `DeviceOrd`、`Context::DispatchDevice`、设备内存管理、HDV、编译配置及 binding 参数解析等横切点；若通过内部委托而不暴露新 DeviceOrd，仍需有清晰的设备路由入口。
6. **设备数据访问**：新设备若不能由 HDV 表达，设计 adapter/loader 或后端专用 buffer；控制 host/device 同步和生命周期，明确异步队列/stream、临时缓冲在 kernel 完成前不能释放。类别编码复用 encoder accessor 思路，或实现等价的重编码。
7. **用公共测试验证契约**：复用 `tests/cpp/predictor/test_predictor.h` 的 `TestBasic`、权重、迭代范围、inplace、类别、稀疏、少特征、vector leaf 等测试；按支持能力分组测试，并增加新设备特有的设备驻留、异步同步及 adapter 测试。检查与 CPU 的一致性和误差容限。

### 路线 B：复用既有 Predictor 并只加速部分操作（通常优先）

若新后端目前只需优化普通 batch prediction，最小化方案是在新类中组合 CPU predictor：

```cpp
class MyPredictor : public xgboost::Predictor {
 public:
  explicit MyPredictor(Context const* ctx)
      : Predictor{ctx}, cpu_{Predictor::Create("cpu_predictor", ctx)} {}

  void PredictBatch(DMatrix* dmat, PredictionCacheEntry* out,
                    gbm::GBTreeModel const& model, bst_tree_t begin,
                    bst_tree_t end = 0,
                    std::vector<float> const* weights = nullptr) const override {
    if (CanRunOnMyDevice(dmat, model, weights)) {
      // 自有 kernel：累加到 out->predictions，尊重 begin/end/weights。
      return;
    }
    cpu_->PredictBatch(dmat, out, model, begin, end, weights);
  }

  // 其余虚函数可先逐一委托 cpu_，前提是输入/输出内存布局兼容。
 private:
  std::unique_ptr<xgboost::Predictor> cpu_;
};
```

这是结构示意，不可直接复制后当作实现：还需实现所有纯虚方法、判断输入设备/类型、保持输出所在设备与 `MatrixView` 合法。委托可以是**方法级别**的（例如 SYCL 的 weighted batch）或**输入类型级别**的（adapter 不支持时返回 false/回退）。尽量共用 `InitOutPredictions`、`GetNextNode`、tree view、类别 accessor 与 SHAP 逻辑。若输出必须留在新设备，CPU fallback 通常要求显式拷贝并管理同步，避免悄悄迁移整份数据。

若仅需让 SYCL、新 accelerator 或某种数据格式复用 CPU 算法，优先通过组合委托，避免复制 CPU 树遍历代码；只有性能 profile 显示 CPU 路径成为瓶颈后再实现相应 kernel。

## 7. 新后端最容易出错的点

1. **输出是累加器，不一定是空数组**：`PredictBatch` 与 `PredictFromLeafIds` 接收已含 base score/已有轮次结果的 output。树范围、cache version 与初始化不能混淆。
2. **iteration 与 tree index 不同**：一轮含多输出组和并行树。应使用 GBTree 转换后的 `[tree_begin, tree_end)`，不能自行乘类别数猜测。
3. **树权重和 DART**：常规树权重与 dropout override 都要应用；缓存不可错误复用未加权前缀。检查 `tree_end == 0` 语义。
4. **缺失和稀疏语义**：省略项走节点默认方向，缺失哨兵与 NaN 均要按输入契约处理。稠密 `num_nonzero`、显式零和 missing 值不能混为一谈。
5. **类别 ordinal 不是天然一致**：类别输入值可能在数据集间编码不同，必须根据模型类别字典重编码；不能只把 ordinal 当普通连续数值比较。
6. **多输出形状与树类型**：标量多类模型每棵树写一个 group；vector leaf 一棵树更新多个目标。输出 stride/shape 要通过 TensorView 处理或核实。
7. **base margin 与 base score**：初始化对单值和每目标向量都有分支；base margin 有 shape 验证，不能遗漏。
8. **设备驻留、ordinal、stream 与异步**：设备指针仅在对应设备有效；异步 kernel 生命周期、host 访问同步和多个 GPU ordinal 都要明确。HDV 的 host/device accessor 有潜在传输成本。
9. **批次偏移**：DMatrix 可能分多个 page，行号有 `base_rowid`；输出必须写入全局行位置，不能每页从 0 开始覆盖。
10. **特征数不一致规则**：训练校验通常要求严格相等；预测允许输入列数少于模型特征数，缺失尾部特征按 missing 处理；proxy 路径校验逻辑可能不同。
11. **特殊 API 的迭代限制**：GBTree 的 leaf/SHAP/interaction 当前要求从 iteration 0 开始，非前缀区间需先切模型；新后端不要擅自扩展而与公共语义不一致。
12. **能力说明要真实**：CUDA 的近似 SHAP/条件贡献等不是完整支持；SYCL 多处回退 CPU。明确 fallback 对设备传输、速度和可用性的影响。
13. **Registry 和链接**：静态库可能裁掉只有静态注册副作用的 object file；确认 `DMLC_REGISTRY_FILE_TAG`/link tag、插件注册对象和最终二进制确实可见。
14. **不依赖训练期缓存格式**：预测器不得擅自创建训练专用 histogram index。输入 page 的产生由 DMatrix/训练流程管理，测试也明确验证 predictor 不应为了预测自行构建它。

## 8. 建议的验证矩阵

实现后至少覆盖：空树/零行边界、单输出与多输出、scalar/vector leaf（若宣称支持）、dense 与不同稀疏度、NaN/缺失哨兵、数值与类别、少于模型列数、多个 page/base rowid、全树与 iteration range、DART 加权/override、base margin、多线程/多设备、每种声明支持的 inplace adapter、叶编号和 leaf-id 累加、SHAP 与 interaction 的原生或 fallback 行为。与 CPU reference 做逐样本比对；浮点并行归约路径按合理容差比较。

对应公共测试入口在 `tests/cpp/predictor/test_predictor.h`，CPU/CUDA/SYCL 测试分别在 `tests/cpp/predictor/`、`tests/cpp/plugin/`。报告支持范围时区分“结果正确但走 CPU fallback”和“新设备原生执行”。

## 9. 阅读代码的推荐顺序

1. `include/xgboost/predictor.h`：先掌握虚接口、cache 与创建工厂。
2. `src/learner.cc` 的 `Predict`、`PredictRaw`、`InplacePredict`：看用户请求如何进入 booster，以及 margin/value 的区别。
3. `src/gbm/gbtree.cc` 的 `PredictBatchImpl`、`InplacePredict`、`GetPredictor`，及 `src/gbm/gbtree.h` 的 `LayerToTree`：理解缓存、树范围和后端选择。
4. `src/predictor/predict_fn.h`、`data_accessor.h`、`gbtree_view.h`：理解统一树分支规则、输入视图和模型 view。
5. `cpu_predictor.cc`：先看容易追踪的完整参考实现；再对照 `gpu_predictor.cu` 和 SYCL 文件的设备专有策略及功能缺口。
6. 公共 predictor 测试：确认每个接口的可观察语义。
