# XGBoost GBM（GradientBooster）源码分析与后端适配指南

本文面向第一次阅读 XGBoost Booster 层的读者，解释 `GradientBooster`/GBM 在训练系统中的位置、关键接口和数据结构、`gbtree` 与 `gblinear` 的实现差异、CUDA/SYCL 的接入方式，以及新增设备后端时如何尽量复用已有 GBM。

主要源码入口：

- 公共契约和注册：`include/xgboost/gbm.h`
- 实现选择：`src/gbm/gbm.cc`
- 树 Booster：`src/gbm/gbtree.h/.cc/.cu`、`src/gbm/gbtree_model.h/.cc`
- 线性 Booster：`src/gbm/gblinear.cc`、`src/gbm/gblinear_model.h/.cc`
- 训练迭代调用方：`src/learner.cc`
- 下层树构造与预测接口：`include/xgboost/tree_updater.h`、`include/xgboost/predictor.h`
- 后端设备选择：`include/xgboost/context.h`、`src/context.cc`

相关报告：[核心接口源码解析](xgboost-core-interfaces.md)、[Objective 源码分析](xgboost-objective-analysis.md)、[后端设备管理分析](xgboost-device-management.md)、[DMatrix 数据格式分析](xgboost-dmatrix-formats.md)。

---

## 1. 先理解训练系统中的 GBM

GBM 在代码中常指 `GradientBooster`（梯度提升器）。它是 Learner 与具体模型构建/预测策略之间的中间层：接收 objective 产生的梯度，把梯度用于某一种模型的更新，再负责从该模型产生预测。

```text
Learner
  ├─ Objective：根据当前预测与标签算梯度
  ├─ Metric：评估预测
  └─ GradientBooster / GBM：决定如何用梯度更新模型
       ├─ gbtree：树模型组合；把建树交给 TreeUpdater，把树预测交给 Predictor
       └─ gblinear：线性模型；把权重更新交给 LinearUpdater
```

GBM **不等于某个 GPU kernel 或某一种树算法**。`gbtree` 是 Booster 家族的一种实现；具体用 exact、approx、hist、GPU hist 等树构造方法，是 GBTree 再选择 `TreeUpdater` 的责任。树怎样在 CPU/CUDA/SYCL 上遍历预测，则由 `Predictor` 承担。

新手可把每轮训练想成：

1. 模型给出当前 raw prediction；
2. Objective 把 raw prediction 和标签变成每行的梯度/Hessian；
3. GBM 选择模型更新方法：树模型构树，线性模型更新权重；
4. GBM 更新/提交模型，并维护预测缓存；
5. 下一轮从更新后的模型继续。

Objective 的数学与梯度对详解见 [Objective 报告](xgboost-objective-analysis.md)。

---

## 2. `GradientBooster` 接口

### 2.1 公共类和生命周期

`GradientBooster` 定义在 `include/xgboost/gbm.h`，继承 `Model` 和 `Configurable`，保存非 owning 的 `Context const* ctx_`。`LearnerImpl` 持有一个 `std::unique_ptr<GradientBooster>`，根据 `booster` 参数创建具体实现并配置它。

它依赖但不拥有的主要对象包括：

- `Context`：设备、线程和运行参数；生命周期必须长于 booster；
- `LearnerModelParam`：目标数、输出组数、base score、task、多目标策略等模型语义；
- 调用方传入的 `DMatrix`、梯度和预测缓存；
- 对于 `gbtree`，内部创建并持有 `TreeUpdater`、`Predictor` 和树模型。

### 2.2 主要接口

| 接口 | 用途 | 备注 |
|---|---|---|
| `Configure(cfg)` | 配置 Booster 训练/模型参数并创建下层组件 | 训练和初始化前调用 |
| `DoBoost(dmat, in_gpair, prediction, obj)` | 消费梯度，更新模型 | `gbtree` 建/改树；`gblinear` 更新线性权重。实现可修改梯度容器 |
| `PredictBatch(dmat, cache, training, begin, end)` | 在普通 DMatrix 上批量生成预测 | 使用 boosted layer 范围；`training` 对 DART dropout 有意义 |
| `InplacePredict(proxy, missing, cache, begin, end)` | 直接消费 proxy 输入，避免先建完整 DMatrix | 基类默认不支持；实现可返回/报告输入格式是否可处理 |
| `PredictLeaf(...)` | 返回树叶索引 | 主要是树模型能力；线性模型报不支持 |
| `PredictContribution(...)` / `PredictInteractionContributions(...)` | 计算 SHAP 特征贡献及交互贡献 | 基类契约，由具体模型实现或报不支持 |
| `BoostedRounds()` / `ModelFitted()` | 查询迭代轮数和模型是否拟合 | 线性权重与树层的定义不同 |
| `Slice(...)` | 按 boosting layer 切片模型 | 基类默认报不支持；GBTree 实现 layer 到 tree 的映射 |
| `FeatureScore(...)` / `DumpModel(...)` | 特征重要性和文本模型导出 | 输出语义由 Booster 模型类型决定 |
| `Cats()` | 读取模型类别信息 | 基类默认不支持，树模型提供类别容器 |
| `LoadModel` / `SaveModel` | 保存和加载模型本体 | 由 `Model` 继承 |
| `LoadConfig` / `SaveConfig` | 保存和恢复 Booster/下层 updater 配置 | 由 `Configurable` 继承 |

### 2.3 注册与创建

`GradientBoosterReg` 是 dmlc registry 项，工厂接收 `LearnerModelParam const*` 和 `Context const*`。实现通过 `XGBOOST_REGISTER_GBM(UniqueId, Name)` 注册；`GradientBooster::Create(name, ctx, model_param)` 在 `src/gbm/gbm.cc` 按名称查找并创建对象。

当前核心实现注册：

- `gbtree` → `GBTree`；
- `gblinear` → `GBLinear`。

`dart` 目前在创建时 canonicalize 为 `gbtree`，DART 的 dropout 和 tree weight 行为由 GBTree 内部参数/模型权重处理，不是另一个独立的树容器实现。

---

## 3. 核心输入、输出和状态

### 3.1 `GradientContainer`

`DoBoost` 接收 `GradientContainer*`，它定义在 `include/xgboost/gradient.h`：

- `gpair`：训练分裂/线性更新使用的梯度矩阵；常规路径是 `(rows, targets)` 的 `GradientPair(g,h)`；
- `value_gpair`：可选的叶值梯度，例如 reduced gradient 场景；
- `ValueGrad(ctx)`：按设备取得相应矩阵 view；
- `FullGradOnly()`：请求完整梯度，当前 reduced gradient 未支持的路径会报错。

GBM 不重新定义损失数学；它把 objective 产出的统计量转换成模型更新。对 `gbtree`，TreeUpdater 根据数据格式对每个节点/特征累计梯度统计；对 `gblinear`，LinearUpdater 用它更新线性参数。

### 3.2 `PredictionCacheEntry`

在 `include/xgboost/predictor.h` 定义，含：

- `predictions`：`HostDeviceVector<float>`，当前 raw prediction 缓冲；
- `version`：缓存已累计的 boosting layer 数。

GBTree 可在训练新增一层树后，利用 updater 给出的样本叶位置和新树叶值增量更新缓存。预测时也可复用旧前缀，只计算新增加的 layer。DART 的树权重会改变累加语义，因此某些加权预测不走普通缓存复用路径。

### 3.3 boosting round、layer 和 tree 的区别

- **tree**：一棵具体树。
- **boosting round/layer**：一次 Booster 迭代逻辑层。多分类可能每个输出组建一棵树；`num_parallel_tree > 1` 也可能一轮多棵树。
- **`iteration_indptr`**：GBTreeModel 中记录每轮的 tree 区间。`LayerToTree` 用它把用户预测/切片的 layer 范围映射到实际 tree index。
- **`BoostedRounds()`**：返回 layer 数，不一定等于 tree 数。

适配时不要把 Predictor 的 tree range 和 Booster 的 layer range 混为一谈。

---

## 4. `gbtree`：树 Booster 的主要流程

### 4.1 模型数据结构

`src/gbm/gbtree_model.h` 中 `GBTreeModel` 保存模型状态：

- `trees`：模型中已提交的 `RegTree`；
- `trees_to_update`：`process_type=update` 时等待更新的旧树；
- `tree_info`：每棵树对应的输出组；
- `iteration_indptr`：boosting round 到 tree 的边界；
- `weight_drop`：DART 树权重；为空通常表示单位权重；
- `GBTreeModelParam`：树数、每轮并行树数；
- `LearnerModelParam`：共享的输出/任务/base score 元数据；
- `CatContainer`：类别特征模型信息。

### 4.2 配置阶段选择 updater 和 predictor

`GBTree::Configure` 主要完成：

1. 解析 `tree_method`、updater 序列、树参数、DART 参数；
2. 创建并配置 CPU predictor；若 CUDA/SYCL 构建启用，也创建相应 predictor；
3. 若用户没有手动指定 `updater`，根据 `tree_method` 和 `Context` 选择 updater 名称；
4. 对每个 updater 调用 `TreeUpdater::Create(name, ctx, task)` 并配置。

默认映射在 `src/gbm/gbtree.cc::MapTreeMethodToUpdaters`：

| tree_method | CPU | CUDA | SYCL 当前代码 |
|---|---|---|---|
| `auto` / `hist` | `grow_quantile_histmaker` | `grow_gpu_hist` | `grow_quantile_histmaker_sycl` |
| `approx` | `grow_histmaker` | `grow_gpu_approx` | 未提供第三分支，按当前分发路径不等同于 SYCL updater |
| `exact` | `grow_colmaker,prune` | 不支持 | 不支持 |

GBTree 决定选谁，但实际树构造实现属于 `TreeUpdater`。这也是新后端可复用 GBTree 的关键：增加一个能读新后端数据并更新 RegTree 的 updater，再让配置映射/用户参数能选到它。

### 4.3 一轮树训练 `GBTree::DoBoost`

`src/gbm/gbtree.cc::DoBoost` 的高层工作：

1. 校验多目标/vector-leaf 与 reduced-gradient 组合；同步或检查类别信息；
2. 准备预测缓存，必要时由 Predictor 初始化 base prediction；
3. 按模型策略决定本轮建哪些树：单输出、每类/每目标一棵树、vector leaf、多并行树；
4. 调 `BoostNewTrees` 创建新 `RegTree`（或取旧树用于更新），并对每个 updater 调 `TreeUpdater::Update(param, gradients, dmat, positions, trees)`；
5. updater 返回每行的 node/leaf position 后，由 Predictor 的 `PredictFromLeafIds` 将新树贡献增量加入 `PredictionCacheEntry`；
6. `CommitModel` 将新树写入 `GBTreeModel`，更新 `iteration_indptr`；若是 DART，还会对 dropout 相关树权重归一化。

其核心职责是**编排树组、调用 updater、更新模型和缓存**；它通常不亲自对每个样本扫描特征来建树。

### 4.4 预测、缓存和 DART

`PredictBatchImpl`：

- 将 `layer_begin/layer_end` 转为 tree range；
- 决定能否复用 `PredictionCacheEntry::version` 标识的旧预测前缀；
- 必要时通过 Predictor 初始化 base score/base margin；
- 调 Predictor 对相应 tree range 累加预测；
- 更新缓存版本。

`GetPredictor` 根据设备、输入矩阵 page 类型/驻留情况、训练模式选择 CPU/GPU/SYCL predictor。树叶索引、贡献度、交互贡献等经 booster API 转交 Predictor。

DART (`booster=dart`) 仍基于 GBTree 的树模型，但训练预测可先随机 dropout 已有树，训练完对旧树和新树权重做归一化。当前实际调用路径是：`GBTree::PredictBatch` 调 `DropTrees(is_training)` 生成可选的 `tree_weights_override`，再传入 `PredictBatchImpl` 和具体 Predictor；`CommitModel` 在新树提交后通过 `NormalizeTrees` 更新权重。

有两个名称容易令人误以为已在运行时使用的 GPU helper：`GPUDartPredictInc` 和 `GPUDartInplacePredictInc`。它们在 `src/gbm/gbtree.cu` 中有 CUDA 函数定义，`gbtree.cc` 里还有 `GPUDartPredictInc` 的非 CUDA stub，但**当前代码库没有它们的调用点**（全仓搜索只有定义）。因此，当前 DART 的 GPU 预测不能据此描述为通过这两个 GBM helper 执行；可见的 DART 权重/dropout 编排在 GBTree host 逻辑中，预测权重 override 传给 Predictor。新后端适配应依据实际调用链实现权重 override，而不要只移植这两个未接入函数。

---

## 5. `gblinear`：线性 Booster

`GBLinear` 也实现 `GradientBooster`，但模型不是树：`GBLinearModel` 保存每个特征/输出组的权重和 bias，训练更新由 `LinearUpdater` 执行。

- `DoBoost` 拒绝不支持的 reduced gradient/categorical 特征；初始化线性模型并计算权重总和；调用 `updater_->Update(gpair, DMatrix, model, sum_instance_weight)`；增加 round 数。
- `Configure` 按 `updater` 选择线性更新算法。`coord_descent` 在 CUDA device context 下映射为 `gpu_coord_descent`；`shotgun` 和普通 coordinate descent 有各自注册实现。
- 目前 `PredictBatchInternal` 遍历 `SparsePage` 并用 host vector/CPU 并行计算线性和。因此 `device=cuda` 不代表 GBLinear 的完整预测已由 CUDA 执行；GPU 支持主要由相应 LinearUpdater 覆盖。
- 线性模型没有叶索引；交互贡献为零；特征分数基于线性权重。它不使用 `TreeUpdater`/tree `Predictor` 的机制。

新后端若只需要树训练，可先不实现 GBLinear；若宣称支持 `gblinear`，需单独实现或适配 LinearUpdater、预测和模型权重驻留路径。

---

## 6. 后端适配：复用 GBM，替换哪些部分

### 6.1 先选择后端覆盖范围

新增设备可以按阶段支持，不必一次实现所有 Booster：

1. 只支持 `gbtree + hist` 训练/预测；
2. 再扩展预测模式（in-place、leaf、SHAP/interaction）和 DART；
3. 若有需求，再实现 `gblinear` 与其它 tree_method。

用户设置 `device=new_device` 只指定执行目标，不会自动把 CPU updater/predictor 转成新后端实现。

### 6.2 推荐方案：复用 GBTree，注册新 updater 和 predictor

对常见的新树形后端，优先保留 `GBTree` 和 `GBTreeModel`：

- **Updater**：实现 `TreeUpdater` 派生类，读取 `DMatrix` 支持的页面或后端私有页面，消费 `GradientContainer`，更新 `RegTree`，填充每行 `out_position`。通常也要支持配置、名称、类别/multi-target 限制及分布式同步策略。
- **Predictor**：实现 `Predictor` 派生类，提供 batch prediction、in-place 支持（可回退/返回不支持）、leaf id/value、贡献度及所需能力。GBTree 预测缓存依赖 `InitOutPredictions` 和 `PredictFromLeafIds` 等调用。
- **模型结构**：若新后端仍产出兼容的 `RegTree`，模型保存/加载、DumpModel、tree slicing、DART 权重和预测语义可以复用 GBTree；模型不应序列化设备指针或 queue。
- **选择路径**：在 `MapTreeMethodToUpdaters`/updater 配置中让新 `device`/tree_method 可选到新 updater；在 `GBTree::Configure` 和 `GetPredictor` 中建立新 Predictor，并在预测 dispatch 中增加分支。
- **运行设施**：Context/DeviceOrd、数据容器、DMatrix 页面、kernel 和 stream/queue 必须另行适配；GBTree 只负责调用，不会提供这些设施。

如果新后端实现一种完全不同的模型表示，且不能用 RegTree/现有预测语义表达，才考虑新增 `GradientBooster`。新 Booster 必须自己实现训练调度、模型状态、prediction cache 交互、预测/解释、序列化、slice/feature score 等能力；成本显著高于复用 GBTree。

### 6.3 后端接入点和 fallback

GBTree 的主体是 host 端控制代码，但其中存在明确的设备类型判断。新增设备后端时，应该逐个处理下面这些位置；它们不会因 `Context` 新增一个 `DeviceOrd` 自动获得正确行为。

| GBTree 位置 | 当前实现行为 | 新后端选择走 CPU fallback 时 | 新后端有专用实现时 |
|---|---|---|---|
| `MapTreeMethodToUpdaters(ctx, tree_method)`（`gbtree.cc`） | `hist` 用三路 `DispatchDevice` 选择 CPU hist、CUDA gpu_hist、SYCL updater；`approx` 只有 CPU/CUDA 两路；`exact` 只允许 CPU | 为允许的 tree method 显式增加“new device → CPU updater”的映射，或让 `Context` 明确识别该设备并回 CPU 分支。不能依赖未知 enum 自动当 CPU | 加入对应 updater 名称和构建/registry，并限制该后端不支持的 tree method；updater 自己实现页面和梯度消费 |
| `GBTree::Configure`（`gbtree.cc`） | 总是创建 CPU predictor；按编译宏创建 CUDA/SYCL predictor；映射 updater 并通过 `TreeUpdater::Create` 实例化 | 检查 predictor 是否能在新设备上下文中处理 host 数据；确保 updater 名映射到 CPU 实现，或加入新设备情况 | 创建/配置新 predictor，并选中新 updater；保证只配置实际存在于该构建的实现 |
| `CopyGradient`（`gbtree.cc`，多输出 scalar-leaf 分组用） | CUDA 走 `GPUCopyGradient`；其他设备走 host view 和 `ParallelFor` | 确认新后端向量能安全同步/访问 host；否则此路径需要显式拷贝/回退 | 增加新设备 copy/kernel 分支，或使用可跨后端的张量 copy 运算 |
| `GetPredictor(is_training, ..., dmat)`（`gbtree.cc`） | 根据多批次输入、ELLPACK/设备驻留、训练缓存状态及 `ctx_->IsCPU/IsCUDA` 选择 CPU/GPU/SYCL predictor | 明确 new device 是否可调用 CPU predictor，以及输入页/预测输出是否能 host 访问；unknown device 分支不能默认正确 | 增加新 predictor 成员/创建/配置/选择；处理 device-resident DMatrix、分页输入、续训缓存和预测初始化 |
| `InplacePredict`（`gbtree.cc`） | 先检查 proxy context 与 booster context 是否匹配，再用 CPU/CUDA/SYCL 三路 `DispatchDevice` 调 predictor | 加入明确的 CPU fallback 分支，并处理输入转换和返回 `known_type` 的语义 | 增加新设备 dispatch 分支，并实现新 predictor 的 proxy adapter 支持；不支持时有明确返回/回退 |
| 叶 ID 更新预测缓存：`PredictFromLeafIds` | `DoBoost` 更新新树预测缓存时调用当前 predictor | CPU predictor可用时需确认叶位置和树节点 host 可见 | 新 predictor 需要实现该方法，否则每轮构树后的缓存增量更新会缺失或需要完整重算 |
| 设备专用辅助函数 | `CopyGradient` 有 CUDA 实现；DART 两个 GPU increment 函数目前有定义但没有调用点 | 可沿 host 计算，确认成本可接受 | 只适配实际有调用的路径。不要把未调用的 `GPUDartPredictInc` / `GPUDartInplacePredictInc` 当作必须接入的现行流程 |

特别注意两类隐式危险：

1. `Context::DispatchDevice(cpu, cuda, sycl)` 当前只在 `Device().IsSycl()` 时选择第三分支，否则转到 CPU/CUDA 两路。新增 device 不会自动进入 SYCL 分支；两路版本对未知 device 会报错/无法匹配。
2. `GetPredictor` 的分支有 `else` 假设 SYCL 的代码形态。若在编译了 SYCL 的版本中新增第四种设备，却不调整判断，某些路径可能把“非 CPU、非 CUDA”的设备落到 SYCL predictor 分支。新后端接入时要把设备判断改成显式分支/明确 fallback，不能依赖最终 `return cpu_predictor_` 兜底覆盖所有路径。

所以“完全复用 CPU 实现”仍需做到：设备配置能到达 GBTree；默认 updater 映射明确选 CPU；`Context` 分发不会把新设备当未知类型；DMatrix/HostDeviceVector 可提供 CPU 可读数据；GBTree 选择 CPU predictor；in-place 路径也明确接受或转换输入。否则即使没有新 kernel，流程也可能在选择阶段失败。

若目标只是“新设备可运行、GBM 算法计算暂时回 CPU”，最小适配清单为：

1. `MapTreeMethodToUpdaters` 显式将新设备和支持的 `tree_method` 映射到 CPU updater；
2. `GetPredictor` 显式返回 CPU predictor，而不是落入 CUDA/SYCL `else` 分支；
3. `InplacePredict` 为新设备增加明确的 CPU fallback，或先把 proxy batch 转成可由 CPU Predictor 使用的 host DMatrix；
4. `CopyGradient`、`SetDevice`、`HostView`/`HostVector` 等访问能完成新设备到 host 的同步，保证 updater/predictor 的 host view 不是无效的设备指针；
5. 为不支持的格式/功能明确报错或回退，并检查 prediction cache 的设备、版本和生命周期。

达到上述条件，GBTree 的核心模型与训练流程可复用 CPU updater/Predictor；这属于**新 device 配置上的 host fallback**，不是新设备上的加速实现。用户若直接选择 `device="cpu"`，则走原有 CPU 路径，通常不需要任何新设备分支。

### 6.4 什么时候新增 `GradientBooster`

只有模型抽象真的不同才新增 Booster，例如更新规则无法表达为“给梯度 + DMatrix，然后修改现有模型”，或预测/模型持久化结构不兼容现有 `Model`。若算法仍是 GBDT 且输出 `RegTree`，通常不需要复制 GBTree；把新设备专属工作放在 TreeUpdater、Predictor、数据页和 runtime 层。

---

## 7. CPU/CUDA/SYCL 的 GBM 对比

| 层 | CPU | CUDA | SYCL 当前实现 |
|---|---|---|---|
| Booster 编排 | 共用 `GBTree`/`GBLinear` host 代码 | 多数 GBM 控制流仍由 host 运行，调用 CUDA updater/predictor/kernel | 多数控制流仍由 host 运行，GBTree 选择 SYCL updater/predictor |
| 树建造 | CPU `TreeUpdater`（hist/approx/exact） | `grow_gpu_hist`、`grow_gpu_approx` 等 CUDA updater | `grow_quantile_histmaker_sycl` 等插件 updater；不是 CUDA updater 的别名 |
| 树预测 | CPU Predictor | GPU Predictor 和 CUDA kernel | SYCL Predictor；部分预测功能显式回退 CPU或未实现 |
| 树/GBM 模型 | `RegTree`、`GBTreeModel` 主机模型状态 | 同一逻辑模型；部分数组通过 HostDeviceVector 迁至设备 | 同一逻辑模型/公用结构与插件专用访问方式结合 |
| DART 权重/Dropout | GBTree 主机侧采样及归一化控制 | 通过 `tree_weights_override` 交给 Predictor；两个 GBM GPU increment helper 当前未接入调用 | 共享 GBTree 的 dropout/weight 控制；SYCL Predictor 对权重 override 的能力需按具体实现核查 |
| 线性 Booster | CPU updater/CPU prediction | `coord_descent` 可 dispatch 到 GPU updater；batch prediction 代码仍为 host 路径 | 未见 GBLinear 的专用 SYCL updater/predictor 覆盖路径 |
| 数据格式 | `SparsePage`、common `GHistIndexMatrix` 等 | gpu_hist 消费 ELLPACK；CUDA predictor 可处理设备数据 | SYCL hist 读取公共 SparsePage 并构造插件 USM histogram index |

“GBM 控制代码是在 host 上运行”和“训练计算使用哪种后端”是两件事：GBTree 的流程编排通常在 host；梯度统计、节点分裂和预测的大规模计算由选定 updater/predictor 在目标设备执行。

---

## 8. 新后端适配的实现清单

### 8.1 复用现有 Booster 的必做项

1. **先决定 CPU fallback 还是设备执行**。CPU fallback 仍需扩展/验证 GBTree 的设备判断、updater 映射、CPU predictor 选择、in-place dispatch、host data accessibility；设备实现则继续下列步骤。
2. **设备选择**：新增 `DeviceOrd` 后审查 `MapTreeMethodToUpdaters`、`Context::DispatchDevice` 和所有 `IsCPU/IsCUDA/else` 分支，明确允许的 method 和 fallback。
3. **数据路径**：保证 updater 可请求输入页面（SparsePage/common GHist 或新后端 page），并让 gradients、positions、tree arrays 能被后端读取/写入。
4. **TreeUpdater**：新建并注册 updater，消费 `GradientContainer`，更新 `RegTree`，提供正确的 `out_position`；同步更新 `tree_method → updater` 映射。
5. **Predictor**：注册后端 predictor，更新 GBTree 创建、配置和 `GetPredictor` 选择逻辑；实现 base prediction 初始化、batch prediction 和 `PredictFromLeafIds` 缓存增量。
6. **所有预测入口**：逐项审查 in-place、leaf、SHAP contribution、interaction contribution、layer range 和 DART 权重 override；缺失项明确 fallback/unsupported。
7. **构建与链接**：插件/源文件编译选项、registry 强制链接、backend macro、CPU fallback stub、与 CUDA/SYCL 的组合策略。

### 8.2 额外支持 DART、线性 Booster 和分布式

- **DART**：预测需尊重 tree weight override/dropout；新增后端的 batch/in-place 预测必须应用一致权重。树模型归一化逻辑在 GBTree，通常可复用。
- **GBLinear**：实现 `LinearUpdater` 新后端路径，检查模型权重、DMatrix 输入和 `PredictBatchInternal` 当前 host 访问是否可接受；不能仅加 GBTree predictor。
- **Distributed**：updater 中的 histogram/allreduce 需与 collective 和设备 buffer/stream 对接；不能假设通用 GBM 自动处理 device collective。
- **多目标/vector leaf**：确认 updater、预测器、tree 结构与 `GradientContainer::value_gpair` 的 shape/语义完整支持，否则显式限制参数组合。

### 8.3 正确性和性能检查

- 与 CPU reference 对比每轮 raw predictions、树结构、输出组和 leaf positions；允许浮点规约差异时定义容差和确定性要求。
- 验证训练预测缓存 version、增量更新和继续训练；cache 行数、device 与 DMatrix page 对齐。
- 覆盖设备输入、host 输入、稀疏/稠密、类别、外存、空分区、多个 ordinal。
- 记录数据重排/复制/格式转换的成本，避免 updater 很快但 Predictor 或 DMatrix 转换造成总体退化。
- 确认模型 dump/save/load 不依赖设备句柄，并能在不同设备上加载同一逻辑模型。

---

## 9. 常见误解

1. **“GBM 就是 GBDT 或 GPU kernel。”** GBM 是 `GradientBooster` 接口/模型更新层；`gbtree`、`gblinear` 是不同 Booster，GPU kernel 位于更下层。
2. **“GBTree 自己构造所有树。”** GBTree 编排并委派给 TreeUpdater；切换 tree_method/backend 会更换 updater。
3. **“换了 updater 就自动支持该设备预测。”** updater 负责建/改模型，预测还需 Predictor 和 GBTree 接入。
4. **“模型对象驻留设备内存。”** 树模型逻辑状态主要由 GBTreeModel 持有；必要数组可经 HostDeviceVector 暴露设备视图，但模型序列化不保存设备指针。
5. **“DART 是独立于 gbtree 的完全不同模型。”** 当前创建路径把 `dart` canonicalize 到 `gbtree`，DART 权重和 dropout 逻辑由 GBTree 扩展。
6. **“存在 `GPUDartPredictInc` 定义，就表示它会参与 DART 预测。”** 当前该函数和 `GPUDartInplacePredictInc` 无调用点；判断执行路径要跟踪实际 call site。
7. **“Context 支持某设备，GBM 全部功能就有该设备实现。”** 需要分别检查 updater、predictor、页面格式和各预测接口。

---

## 10. 总结

`GradientBooster` 是 Learner 下游的模型更新与模型级预测调度接口。`gbtree` 把树构建委派给 `TreeUpdater`，把树推理委派给 `Predictor`，并维护 `GBTreeModel`、boosting layer、DART 权重和预测缓存；`gblinear` 则把参数更新交给 `LinearUpdater`，拥有不同的模型表示和功能限制。

新增计算后端时，若仍生成兼容 `RegTree`，优先复用 `GBTree` 和模型持久化结构，新增/接入后端 TreeUpdater、Predictor、数据页面及 runtime，而不是复制整个 Booster。只有模型表示或更新/预测契约本身改变时，才需要实现新的 `GradientBooster`。
