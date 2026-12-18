# XGBoost Tree / Histogram 建树源码分析与新后端适配指南

> 面向读者：第一次接触 XGBoost 树建造和 histogram（直方图）算法的工程师。
>
> 分析范围：`tree_method=hist` 的算法、公共数据/模型契约、CPU/CUDA/SYCL 实现，以及新增设备后端时如何复用现有实现。
>
> 代码基准：本文对应本仓库当前源码；实现细节可能随版本演进，定位时以文中函数名和源码路径为准。

## 目录

1. [快速认识：Tree、Histogram 和训练中的位置](#1-快速认识treehistogram-和训练中的位置)
2. [从目标函数到直方图分裂：必要概念](#2-从目标函数到直方图分裂必要概念)
3. [Histogram 的数据结构与接口](#3-histogram-的数据结构与接口)
4. [CPU hist 一棵树如何生长](#4-cpu-hist-一棵树如何生长)
5. [分裂条件、缺失值和类别特征](#5-分裂条件缺失值和类别特征)
6. [CPU、CUDA、SYCL 实现对比](#6-cpu-cuda-sycl-实现对比)
7. [TreeUpdater：接口、组件和执行流程](#7-treeupdater接口组件和执行流程)
8. [以 CUDA 为参考快速适配新后端](#8-以-cuda-为参考快速适配新后端)
9. [添加新后端：复用边界与实现步骤](#9-添加新后端复用边界与实现步骤)
10. [容易遗漏的正确性与工程注意事项](#10-容易遗漏的正确性与工程注意事项)
11. [源码阅读路线与术语表](#11-源码阅读路线与术语表)

---

## 1. 快速认识：Tree、Histogram 和训练中的位置

### 1.1 Tree 在 XGBoost 中做什么

XGBoost 的 `gbtree` 是许多棵回归树相加的模型。每轮训练先根据当前预测和标签计算梯度，再训练一棵或多棵新树去修正预测误差。树的内部节点根据某个特征的条件把样本送往左、右子节点；叶节点保存输出分数。预测时样本从根走到叶子，累加叶子分数。

因此，“建树”不是把标签直接分类到叶子，而是用每行的梯度统计来决定：

1. 哪个特征、哪个阈值（或类别集合）最值得分裂；
2. 缺失值应该走左边还是右边；
3. 新叶子应该输出什么权重；
4. 是否满足深度、叶子数、最小 Hessian、最小增益等限制。

树模型的持久化结构由 `RegTree`（`include/xgboost/tree_model.h`）表达。建树算法向它添加节点、设置分裂条件和叶值，最终输出每行所在叶子的位置，供 `GBTree` 更新训练预测缓存。

### 1.2 Histogram 做什么

连续特征可能有很多取值。精确枚举每个观测值作为候选阈值既昂贵，也不利于并行。`hist` 在建树前把特征值量化到有限个 bin（桶），每个桶累计其中样本的梯度和 Hessian。一个节点的一组特征桶统计就叫该节点的 histogram。

例如一个特征被切成 4 桶，桶上界为 `[1.2, 2.5, 5.0, 9.0]`。样本经预处理后不再在每次建树时比较原始浮点数，而是持有 bin 编号。某节点对应此特征的 histogram 可概念化为：

| bin | 梯度和 G | Hessian 和 H |
|---|---:|---:|
| 0 | ... | ... |
| 1 | ... | ... |
| 2 | ... | ... |
| 3 | ... | ... |

按桶从小到大做前缀和，就能快速计算每个候选阈值左右两侧的统计量，并计算分裂增益。`max_bin` 控制数值特征的桶数上限（通常默认 256）；桶越多候选越细、精度通常越高，但建表、存储和扫描成本也越高。

### 1.3 使用场景和与其他 tree method 的区别

`hist` 是多数表格数据训练的通用选择，尤其适合需要较快建树、数据较大、CPU/GPU 训练、稀疏特征或重复多轮训练的场景。其关键是一次构造/取得量化索引，之后节点反复复用。准确度受分桶近似影响，可用 `max_bin` 调整速度与精度。

| 方法 | 候选分裂 | 量化索引/草图 | 典型特点 |
|---|---|---|---|
| `exact` | 枚举原始特征值 | 不依赖 hist 的全局分桶 | 精确但代价高，CPU 路径为主 |
| `approx` | 每轮近似构建候选 | 按轮次/梯度权重产生近似 cuts | 与 hist 共享部分索引、分区工具，但 cuts 更新语义不同 |
| `hist` | 枚举离散 bin 边界 | cuts/量化索引可在节点和迭代间复用 | 速度快、适合并行及加速器 |

本文重点是 `hist`。不要把“histogram 这个统计数据结构”与 `tree_method=hist` 的整套 updater 等同：histogram 是一个组件；`hist` updater 还负责分区样本、驱动树生长、约束/采样、分布式统计和输出叶位置。

### 1.4 在训练调用链中的位置

```text
LearnerImpl::UpdateOneIter
  ├─ Objective::GetGradient             // 预测 + 标签 -> GradientPair(g,h)
  └─ GBTree::DoBoost
       ├─ 创建本轮 RegTree
       └─ TreeUpdater::Update            // 选择的 hist backend 在此建树
            └─ 输出 out_position         // 每行落到的新树叶子
       ├─ Predictor::PredictFromLeafIds  // 用叶值增量更新训练预测缓存
       └─ CommitModel                    // 将树纳入 GBTreeModel
```

`GBTree` 管理 boosting 轮次、树模型、预测器和缓存；`TreeUpdater` 才是建树实现。接口定义在 `include/xgboost/tree_updater.h`。可用 `grow_quantile_histmaker`（CPU）、`grow_gpu_hist`（CUDA）、`grow_quantile_histmaker_sycl`（SYCL）等注册名创建 updater。`tree_method=hist` 的设备到 updater 映射见 `src/gbm/gbtree.cc::MapTreeMethodToUpdaters`。

---

## 2. 从目标函数到直方图分裂：必要概念

### 2.1 GradientPair：每行携带的训练信号

目标函数为每行产生一阶梯度 `g` 和二阶梯度（Hessian）`h`，封装为 `GradientPair(g,h)`。直观上，`g` 表示预测误差的调整方向，`h` 表示局部曲率/置信度。建树过程中会把同一节点、同一 bin 中多行的二者相加。

对一个样本集合 `I`，记 `G = Σg_i`、`H = Σh_i`。一个叶子的正则化最佳权重（略去边界约束细节）为：

```text
w* = - soft_threshold(G, reg_alpha) / (H + reg_lambda)
```

分裂把父集合拆为 L/R 两部分，评估两边各自作为叶子的最优目标，减去父节点不分裂的目标，并扣除 `gamma`（`min_split_loss`）。代码在 `src/tree/param.h` 的 `CalcWeight`、`CalcGain`，以及 `src/tree/split_evaluator.h` 的分裂评估中实现；实际比较还包含约束、最小子节点 Hessian 等条件。

### 2.2 Bin 与 Histogram

数值特征的 cut 是桶边界。每个有效特征值映射到一个全局 bin id。一个特征的 bins 在全局 bin 数组中连续，特征 `f` 的范围由 `cut_ptrs[f]` 到 `cut_ptrs[f+1]` 表示。

对节点 n 和 bin b：

```text
hist[n][b].grad += g[row]
hist[n][b].hess += h[row]
```

对固定特征，从左到右累计 bin 统计，即得每个阈值的左侧和；节点总和减左侧即得右侧。稀疏/缺失特征未出现的样本不会进入此特征任何 bin，其梯度统计由“节点总和 - 该特征所有非缺失 bin 总和”得到，再分别试缺失走左、走右。

### 2.3 行分区与行位置

每个树节点关联一个样本集合。选定分裂后，updater 必须按树模型里的条件把该集合划分为两个孩子集合。后续建子节点 histogram 时，只遍历对应孩子的行集合，而非每次扫描所有数据。

CPU 用 `CommonRowPartitioner` 和 `RowSetCollection` 保存/切分行索引；GPU 用 `RowPartitioner`、连续 `Segment` 和并行 scan/scatter；SYCL 使用公共行集合/`PartitionBuilder` 路径。训练结束时 updater 通过 `out_position` 返回样本的叶子 node id。采样掉或不参与训练的行在契约中还可能用负值编码；上层预测缓存更新依赖这个输出语义。

### 2.4 生长策略与扩展候选

`ExpandEntry` 表示一个当前可分裂节点及其深度、候选分裂和增益。CPU 公共的 `Driver`（`src/tree/driver.h`）按参数选择：

- `depthwise`：优先按层处理同深度候选，利于批量并行；
- `lossguide`：优先处理增益最大的节点，常在 `max_leaves` 约束下形成不平衡树。

候选最终还要满足 `max_depth`、`max_leaves`、增益大于数值 epsilon、`min_split_loss` 等门槛。CPU `UpdateTree` 使用 `Driver<CPUExpandEntry>`；CUDA 有专门的 GPU expand entry 并使用受限批次的 driver；SYCL 在自身 updater 中维护深度队列/优先队列。不同实现的调度细节可不同，但最终应产生满足相同树参数语义的 `RegTree`。

---

## 3. Histogram 的数据结构与接口

### 3.1 输入数据：DMatrix 与量化索引

原始训练数据由 `DMatrix` 提供，算法通过 `GetBatches<T>(ctx, BatchParam)` 分批读取，以支持内存数据、外存和不同页面格式。

CPU `hist` 读取 `GHistIndexMatrix`（`src/data/gradient_index.h`）：

| 字段 | 含义 |
|---|---|
| `row_ptr` | CSR 行偏移，定位每行的非缺失特征项 |
| `data` / `index` | 压缩/类型化存储的 bin index |
| `cut` | 全局 `HistogramCuts`，含每特征 cut 范围和值 |
| `hit_count` | bin 出现次数，可用于列矩阵等辅助结构 |
| `base_rowid` | 当前 page 的全局起始行号，外存分页时至关重要 |

构造索引时每个有效值通过 `HistogramCuts::SearchBin`（类别用 `SearchCatBin`）映射至 bin。稠密数据可压缩 bin index 宽度；稀疏数据保留 CSR 结构。`BatchParam` 包含 `max_bin`、稀疏阈值等影响页面构造的参数。

CUDA `hist` 常用 `EllpackPage`（`src/data/ellpack_page.*`）：量化 bin 以每行固定 stride 的 ELLPACK 布局存储，并由设备 accessor 读取特征值/bin。该布局为 GPU 并行读取和缺失值表示优化。SYCL 的 updater 从 `DMatrix` 获得公共 `GHistIndexMatrix`，通过插件数据组件构造可在 SYCL kernel 使用的索引/USM 存储。

### 3.2 Cut：把浮点特征变成有限候选点

`common::HistogramCuts`（`src/common/hist_util.h`）主要含：

- `Ptrs()`：每个特征在 cut 数组中的边界偏移；
- `Values()`：数值特征 cut 值/桶上界；
- 类别特征的类别映射和相关元数据。

每棵树/每个节点一般复用相同的量化定义。分裂评估必须解释 bin 边界与 `RegTree` 分裂条件的一致关系；行分区需要把模型里的 float cut 条件映射回 bin（CPU `CommonRowPartitioner::FindSplitConditions` 对应实现）。类别特征的 split condition 不是普通数值阈值，必须走 categorical bitset 语义。

### 3.3 Histogram 内存布局及缓存

统计类型通常是 `GradientPairPrecise`，每 bin 保存 grad/hess 累加值。CPU `BoundedHistCollection`（`src/tree/hist/hist_cache.h`）以连续 buffer 存所有节点 histogram，并用 `node_map_` 把 node id 映射到 buffer 偏移。`max_cached_hist_node` 限制缓存规模；缓存受限时部分父直方图可能被淘汰，无法相减的节点必须重新完整构建。

CPU `HistogramBuilder`（`src/tree/hist/histogram.h`）管理 `BoundedHistCollection`、线程局部 `ParallelGHistBuilder`、分布式 allreduce 和 sibling subtraction。`MultiHistogramBuilder` 为每个 target 持有 builder；单输出树常见为 1 个 target。缓存预算默认按设备区分（`HistMakerTrainParam::MaxCachedHistNodes`，`src/tree/hist/hist_param.h`）。

核心内存逻辑可概括为：

```text
Histogram[node] = contiguous_bins * (sum_grad, sum_hess)
```

子节点 histogram 的主要构建策略（subtraction trick）：

```text
hist(parent) = hist(left) + hist(right)
先完整构建样本较少的孩子，再用 hist(parent) - hist(small_child) 得到另一个孩子
```

因为两个孩子划分互斥且穷尽父节点样本，这个减法在统计上成立（考虑到浮点舍入）。缓存中父/兄弟统计缺失时则走完整构建。分布式情况下先对局部 histogram 求和，再进行减法，避免各 worker 仅用本地统计做全局分裂。

### 3.4 关键接口与职责

| 组件 | 接口/方法 | 职责 |
|---|---|---|
| 外部数据 | `DMatrix::GetBatches<GHistIndexMatrix/EllpackPage>` | 提供量化数据批次 |
| 树建树插件点 | `TreeUpdater::Update(param, GradientContainer, DMatrix, out_position, trees)` | 接收梯度、构造/更新树并返回叶位置 |
| CPU 建树 | `QuantileHistMaker::Update` | 初始化/复用 updater 状态，采样并逐树调用 `UpdateTree` |
| CPU 主循环 | `UpdateTree`（`src/tree/updater_quantile_hist.cc`） | 初始化根、迭代 Apply split/partition/build/evaluate，生成 leaf positions |
| Histogram | `MultiHistogramBuilder::BuildRootHist/BuildHistLeftRight` | 根和孩子统计累积、同步、减法及缓存 |
| 分裂评估 | `HistEvaluator::EvaluateSplits`（`src/tree/hist/evaluate_splits.h`） | 扫描每特征 histogram，计算候选增益/默认方向/类别集合 |
| 行分区 | `CommonRowPartitioner::UpdatePosition` | 按树条件重排孩子行集合 |
| 树模型 | `RegTree::ExpandNode/ExpandCategorical` | 固化内部节点、孩子关系、split 条件和统计 |
| 调度 | `Driver::Push/Pop/IsChildValid` | 根据 depthwise/lossguide 和树约束选下一批节点 |

Updater 是对外稳定扩展点；`HistogramBuilder`、`HistEvaluator`、row partitioner 是内部实现组件，不是跨后端的通用虚接口。新后端可以复用其中的 host 逻辑或模板，但不能假设直接把 CPU 类搬到设备 kernel 上就能工作。

---

## 4. CPU hist 一棵树如何生长

### 4.1 第一步：初始化 updater 和数据视图

`QuantileHistMaker::Update`（`src/tree/updater_quantile_hist.cc`）读取 `GradientContainer` 的完整梯度，必要时为多棵树/多目标/特殊梯度创建工作副本，对每棵树应用 sampling，然后调 `UpdateTree<CPUExpandEntry>` 或多目标路径。

`HistUpdater::InitData`：

1. 以 `max_bin`、稀疏阈值等 `BatchParam` 取得所有 `GHistIndexMatrix` page；
2. 检查各 page 的总 bins 一致；
3. 为每个 page 初始化 `CommonRowPartitioner`，将其行 id 初始化为全局行号（含 `base_rowid`）；
4. 重置 histogram builder 和 split evaluator；
5. 准备列采样、交互约束等评估状态。

外存数据可能有多个 page；它们必须共享相同 cuts/特征语义，而各自 partitioner 维护自己 page 的行集合。

### 4.2 第二步：根节点统计和首个 split

`UpdateTree` 调 `InitRoot`。根初始包含全部参与样本：

1. 建根 histogram，累加每个 bin 的梯度和 Hessian；
2. 计算根节点整体梯度统计。稠密单机数据可由 histogram 统计求和，其他情况可能直接汇总 gpair 并执行 collective；
3. 由 evaluator 计算根叶权重，乘 `learning_rate` 后暂存为根叶值；
4. 扫描根 histogram 得到最优候选分裂并放入 driver。

如果没有合法增益，根保留为叶子，树就此结束。

### 4.3 第三步：从候选应用分裂

主循环在 `UpdateTree` 中：

1. `driver.Pop()` 取本轮可扩展候选；
2. 对每个候选调用 `ApplyTreeSplit`，由 evaluator 将 split 信息写入 `RegTree`，生成左右孩子；并更新单调/交互约束状态；
3. 过滤无法继续扩展的候选（例如孩子已达到深度上限）；
4. 调 `UpdatePosition`，按父节点分裂条件把其行集合原地/分块分到孩子；
5. 对有效候选调用 `BuildHistogram` 建孩子统计；
6. 调 `EvaluateSplits` 为每个孩子找各自的最佳 split；
7. 将新候选推入 driver，继续下一批。

CPU 主循环本身见 `src/tree/updater_quantile_hist.cc::UpdateTree`；其接口顺序刻画出通用算法语义：

```text
应用父 split -> 切分行位置 -> 建子 histogram -> 评估子 split -> 排程下一层
```

### 4.4 第四步：建 histogram 和 subtraction trick

`MultiHistogramBuilder::BuildHistLeftRight` 先用 `AssignNodes` 根据孩子大小决定哪些节点完整构建、哪些用减法恢复。默认构建较小孩子以降低遍历行的成本。`HistogramBuilder::BuildHist` 对每个 page 和线程块局部累加；`SyncHistogram` 合并线程局部结果，分布式场景再 allreduce；最后执行父减兄弟。

数据可以按行或按列读取。CPU `MultiHistogramBuilder::ReadByColumn` 按 histogram 大小和 cache 信息决定 dense 数据的访问方式；`ConstructHistSpace` 按 cache 工作集估算分块大小。新实现若算法正确但完全忽略这类局部性/缓存行为，性能可能远差于 CPU 或设备预期。

### 4.5 第五步：终止、叶权重和输出位置

当 driver 没有更多合法节点时，树生长结束。`LeafPartition` 遍历最终分区，将每个有效样本映射到叶 node id，写入 `out_position`。上层 GBTree 用这些 node id 找新树叶值，增量更新预测缓存，避免在训练后重新遍历所有旧树。

单目标 CPU 实现中，`InitRoot`/分裂评估在 `RegTree` 和 `RTreeNodeStat` 中维护叶权重、loss change、sum Hessian、base weight 等。多目标树则通过 vector-leaf 路径，目标维度会影响 histogram、叶权重和 split evaluator；后端若未实现这一路径，应明确拒绝对应模型组合，而非误当成单目标。

---

## 5. 分裂条件、缺失值和类别特征

### 5.1 数值特征扫描

对特征的 histogram 从低桶到高桶做前缀累积。每个候选切点计算左右 `GradStats`，调用 evaluator 评估目标增益。CPU `HistEvaluator::EnumerateSplit`（`src/tree/hist/evaluate_splits.h`）会正向/反向扫描，以涵盖两种缺失值默认方向及边界约定；最优项保存在 `SplitEntry`，包含增益、特征索引、阈值、默认方向及左右统计。

模型分裂的判定语义是 `value <= split_condition` 走一侧（树节点同时记录默认缺失方向）；训练分区和预测器必须完全一致，包括阈值等号边界、NaN 和无穷值处理。数据构造会拒绝不支持的无穷输入。

### 5.2 缺失值默认方向

对于某特征，histogram 只统计非缺失值。节点总梯度减去该特征 histogram 所有 bins 的和，就是该特征缺失样本的梯度统计。评估时尝试缺失走左和缺失走右，选择增益更高者；所选方向写入树节点。推理遇到缺失值必须使用训练时记录的默认方向。

因此，一个正确的后端需要保证三处缺失语义一致：

1. 输入格式中缺失值的表示（NaN、缺项、ELLPACK null bin 等）；
2. histogram 中“未出现值”的统计补差；
3. 分区和预测时的默认方向。

### 5.3 类别特征

类别分裂与数值阈值不同，不能只保存一个 float cut。小基数类别可能使用 one-hot 候选；更大的类别集合会按统计排序后做 partition 候选（受 `max_cat_to_onehot`、`max_cat_threshold` 控制）。最佳类别子集以 bitset 等形式保存在树的类别 split 数据中，节点标记 categorical split。CPU evaluator 中相关入口为 `EnumerateOneHot`、`EnumeratePart`；`CommonRowPartitioner` 和 GPU 分区/预测都要按类别集合判断。

新增后端应把类别能力当作一整条功能链审计：cut 建立与类别码、hist 扫描、候选类别集合传输/持久化、row partition、普通预测及 in-place prediction。只在 split evaluator 中增加类别选择是不够的。若阶段性不支持，可配置/校验时给出清晰的限制。

### 5.4 约束与采样

`TreeEvaluator` 为单调约束限制孩子权重范围，并更新每个节点上下界；交互约束限制路径上可继续使用的特征。`ColumnSampler` 在树/层/节点层级选择特征，`Sampler` 处理行采样；GPU 还有梯度采样/量化相关机制。候选选择若未集成这些规则，即使基本增益公式正确，训练出的模型也会违反公开参数语义。

---

## 6. CPU、CUDA、SYCL 实现对比

### 6.1 总览

| 维度 | CPU `grow_quantile_histmaker` | CUDA `grow_gpu_hist` | SYCL `grow_quantile_histmaker_sycl` |
|---|---|---|---|
| 主要入口 | `src/tree/updater_quantile_hist.cc` | `src/tree/updater_gpu_hist.cu`、`.cuh` | `plugin/sycl/tree/updater_quantile_hist.cc`、`hist_updater.*` |
| 量化页面 | `GHistIndexMatrix`，CSR bin 索引 | `EllpackPage`，设备 accessor | 公共 `GHistIndexMatrix` + 插件设备索引/USM |
| Histogram 数据/精度 | host `GradientPairPrecise`，线程局部 buffer + bounded cache | 设备 `GradientPairInt64` 量化累加，设备 histogram cache | USM device/shared histogram，FP32/FP64 可选 |
| 行分区 | `CommonRowPartitioner` + `RowSetCollection` | GPU row partitioner，连续段/scan/scatter | 公共 partition builder/row set 的组合 |
| Split 调度 | 公共 `Driver<CPUExpandEntry>` | GPU expand entry + driver/批处理 | 自有 depthwise 队列和 lossguide 优先队列 |
| split evaluator | `HistEvaluator`/`HistMultiEvaluator` | `GPUHistEvaluator`、设备候选，部分 host 侧处理类别 | SYCL `TreeEvaluator`、sub-group/kernel 分裂评估 |
| sibling 减法 | `BuildHistLeftRight` + bounded cache | `AssignNodes`、`SubtractHist`，必要时重建 | `HistSynchronizer`，单机/分布式策略分离 |
| 分布式 | 公共 collective 对 CPU buffer allreduce | GPU histogram allreduce/collective | `DistributedHistSynchronizer` 处理本地保存、规约、减法 |
| 主要优势 | 通用性、易验证、数据布局灵活、CPU 基准 | 大规模并行、设备端 ELLPACK 和整数原子累加 | 插件可扩展，USM/SYCL queue 适配设备 |

这些不是同一个 GPU/CPU kernel 的简单模板实例。它们共享 `TreeUpdater` / `RegTree` / 参数和训练流程契约，但 histogram 计算、数据布局、内存生命周期、并行同步策略均有后端专属实现。

### 6.2 CPU：参考算法与通用实现

CPU 路径由 `QuantileHistMaker` 注册为 `grow_quantile_histmaker`。单目标 `HistUpdater` 通过 `MultiHistogramBuilder`、`HistEvaluator`、`CommonRowPartitioner` 完成主循环；多目标时改用 `MultiTargetHistBuilder`，以目标维度分别维护直方图并评估 vector-leaf 分裂。

其特点是：

- 行索引和 bin 索引在 host，OpenMP 任务处理 node/row blocks；
- 线程先局部累加，再归并，避免每个样本更新全局共享 histogram；
- 稠密数据可选 column-wise 建 histogram，稀疏数据保留 row-wise 读取；
- histogram 缓存有界，父/兄弟可用时应用减法；
- `GHistIndexMatrix` 和数据批次支持外存；
- 公共 evaluator 处理数值/类别、缺失方向、列采样、约束。

CPU 适合作为新后端的正确性参照和概念基线，但不代表所有公共类都适合直接搬到设备侧。例如 evaluator 内部有 host vector、`std::vector`、host cut 访问；这些需要 host/device 分层或重写。

### 6.3 CUDA：设备布局和整数化累计

CUDA 主流程在 `src/tree/updater_gpu_hist.cu`，helper/kernel 在 `src/tree/gpu_hist/`：

- `histogram.cuh`：`DeviceHistogramStorage`、`DeviceHistogramBuilder` 管理设备 histogram；
- `feature_groups.cuh`：组织特征，利用 shared memory 等局部资源；
- `quantiser.cuh`：梯度量化为 `GradientPairInt64`，减少浮点原子累加问题；
- `row_partitioner.cuh`：基于设备 scan/scatter 切分节点内的行索引；
- `evaluate_splits.cuh`、`evaluate_splits.cu`：GPU split evaluator/kernel；
- `EllpackPage`：提供设备访问的量化特征值。

`GPUHistMaker::UpdateTree` 的迭代大体是：初始化 ELLPACK/cuts 和设备梯度，构建 root histogram，评估候选；对候选 `ApplySplit`，再由 `PartitionAndBuildHist` 分区并建小孩子 histogram；`ReduceHist` allreduce 并减法恢复兄弟 histogram；`EvaluateSplits` 找下一组候选；最后 `FinalisePosition` 写出每行叶 id。

CUDA 需要处理 asynchronous stream、device buffer 生命周期、host-device staging、设备内存预算、量化误差和 deterministic 行为。不是把 CPU `GradientPairPrecise` 算法搬进 `.cu` 就自然得到高性能或同样的数值行为。

### 6.4 SYCL：插件化主循环和策略分离

SYCL 实现位于 `plugin/sycl/tree/`，注册名 `grow_quantile_histmaker_sycl`。`QuantileHistMaker::Configure/Update` 取得 SYCL queue，按设备 fp64 能力选择 FP32/FP64 histogram updater；初始化插件 `GHistIndexMatrix`，然后调用 `HistUpdater<GradientSumT>`。

`HistUpdater` 持有 queue、USM split query、设备 histogram 和节点状态；具体 kernel 由 `HistDispatcher` 按设备属性、稠密度、bins、工作组数决定 local histogram、atomic 或 buffer 方案。分布式与单机的 histogram 同步、节点行管理分别由 `DistributedHistSynchronizer`/`BatchHistSynchronizer` 和对应 rows adder 承担。

SYCL 体现了一个可借鉴点：把**算法主循环**、**kernel 选择策略**、**分布式同步策略**和**设备内存类型**拆开。但它有独立实现，不等于 CPU hist 的 SYCL kernel 化。功能覆盖可能与 CPU 不同，新增后端需逐项核实而不能从“hist 可用”推断类别、多目标、所有预测模式均可用。

### 6.5 哪些逻辑能共用，哪些通常需要后端实现

**适合复用（视数据和运行时条件）**：

- `TreeUpdater` 契约、`RegTree` 树模型、训练参数语义；
- host 侧 split/树模型应用逻辑（若设备只负责候选统计，并正确同步结果）；
- 公共 cut 元数据、特征类型/类别模型元数据；
- `Driver` 的调度逻辑（若候选对象和设备异步模式能适配）；
- 公共 collective、`DMatrix` batch 接口、预测缓存模型。

**通常需要实现或明确设计**：

- 新设备的量化页面/accessor，或验证公共 `GHistIndexMatrix` 可有效驻留/访问；
- 设备 histogram 累积、临时缓冲、缓存预算和安全的 sibling subtraction；
- 行分区与 `out_position` 生成；
- 设备 split scan/reduction、类别候选与数据回传；
- stream/queue、异步错误、内存分配和设备间 collective；
- backend TreeUpdater 注册、设备 dispatch、预测器接入和构建链接。

---

## 7. TreeUpdater：接口、组件和执行流程

### 7.1 TreeUpdater 是什么，不是什么

`TreeUpdater` 是“给定一批样本的梯度统计和特征数据，构造或修改树”的插件接口。它位于 `GBTree` 和具体建树算法之间：`GBTree` 负责 boosting 轮次、输出组、创建 `RegTree`、调用 updater 以及提交模型；updater 负责真正决定树的节点、分裂、叶值和每行叶位置。

它不是：

- `GradientBooster`：后者管理整个树集合、DART、boosting layer、预测和模型提交；
- `Predictor`：updater 训练树，predictor 在训练和推理时遍历已完成的树；
- histogram builder：histogram builder 只是 updater 的一个内部组件；
- 一个只返回“最佳 split”的函数：updater 必须把完整树写入 `RegTree`，并输出 `out_position`。

这种分层使同一个 `gbtree` 可以通过不同 updater 使用 exact、approx、CPU hist、CUDA hist 或 SYCL hist，同时复用模型格式和上层训练流程。

### 7.2 公共接口的逐项解释

接口定义在 `include/xgboost/tree_updater.h`：

```cpp
class TreeUpdater : public Configurable {
 protected:
  Context const* ctx_ = nullptr;
 public:
  explicit TreeUpdater(Context const* ctx);
  virtual void Configure(Args const& args) = 0;
  virtual bool CanModifyTree() const { return false; }
  virtual void Update(tree::TrainParam const* param,
                      GradientContainer* gpair,
                      DMatrix* p_fmat,
                      common::Span<HostDeviceVector<bst_node_t>> out_position,
                      std::vector<RegTree*> const& out_trees) = 0;
  virtual char const* Name() const = 0;
};
```

各参数的真实含义如下：

| 参数 | 内容 | updater 的责任 |
|---|---|---|
| `ctx_` | `Context`，包括 device、ordinal、线程数、随机状态和运行时信息 | 选择 queue/stream、内存和 kernel；不能保存失效的设备指针 |
| `param` | `TrainParam`，包括学习率、深度、叶数、正则、采样、列采样、约束等 | 遵循参数语义；注意 `GBTree` 调用时已按并行树数量缩放 learning rate |
| `gpair` | `GradientContainer`，含 split gradient，可能还有 value gradient | 读取正确的 target/row shape；支持或明确限制 reduced gradient |
| `p_fmat` | 输入 `DMatrix`，可提供多个 Sparse/GHist/ELLPACK page | 使用正确的 batch 类型、cuts、page base row 和 MetaInfo |
| `out_position` | 每棵输出树对应一个按全局 row 排列的叶位置向量 | 填满每行；采样删除的行使用负编码（契约是 `~node_id`） |
| `out_trees` | 待创建或待更新的 `RegTree*` 列表 | 修改树内容；通常一棵一棵处理，也要正确处理多棵并行树 |

`CanModifyTree()` 区分两类 updater：hist builder 通常创建新树，返回 `false`；`prune`、`refresh` 等可以修改既有树，返回 `true`。`GBTree::InitNewTrees` 会依据 `process_type=default/update` 检查这个能力，不能把只会建新树的 updater 用来更新旧模型。

`Configure` 由 `GBTree::Configure` 调用，通常在 updater 实例复用期间多次调用，因此应重置会受参数影响的初始化状态。`LoadConfig`/`SaveConfig` 继承自 `Configurable`，用于保存训练配置；配置中不应保存不可序列化的 device pointer、CUDA stream 或 SYCL queue。

### 7.3 创建、注册与调用关系

updater 通过 dmlc registry 按名称创建。实现文件通常包含：

```cpp
DMLC_REGISTRY_FILE_TAG(my_backend_hist);

class MyBackendHistMaker : public TreeUpdater { ... };

XGBOOST_REGISTER_TREE_UPDATER(MyBackendHistMaker, "grow_my_backend_hist")
    .describe("Grow tree with the new backend.")
    .set_body([](Context const* ctx, ObjInfo const* task) {
      return new MyBackendHistMaker{ctx, task};
    });
```

创建路径是：

```text
GBTree::Configure
  ├─ tree_method + Context -> updater name
  ├─ TreeUpdater::Create(name, ctx, task)
  └─ updater->Configure(args)

GBTree::BoostNewTrees
  ├─ InitNewTrees() -> RegTree*
  ├─ tree_param.learning_rate /= num_parallel_tree
  ├─ updater->Update(..., out_position, trees)
  └─ Predictor::PredictFromLeafIds -> 更新 prediction cache
```

一个 updater 序列可以包含多个 updater，例如 exact 建树后接 prune。`Update` 由序列中的每个 updater 依次调用，因此新 hist updater 必须知道自己是“建树”阶段还是可能被其他 updater 修改后的阶段。静态库构建时仅有注册副作用的目标文件可能被链接器丢弃，需要仿照 `DMLC_REGISTRY_FILE_TAG` 和对应 link tag 的做法确保注册生效。

### 7.4 一个 hist TreeUpdater 的内部对象分层

以 CPU `QuantileHistMaker`、CUDA `GPUHistMaker` 和 SYCL `QuantileHistMaker` 为例，可以把对象分成四层：

```text
TreeUpdater（公开插件对象，生命周期跨多轮）
  ├─ 配置/设备/监控/列采样状态
  ├─ 一次数据初始化后可复用的 cuts、page 元数据、实现对象
  └─ Backend tree builder（按目标/精度/数据路径选择）
       ├─ Gradient preparation / sampling
       ├─ Row partitioner(s)
       ├─ Histogram storage + builder + synchronizer
       ├─ Split evaluator + constraints + column sampler
       ├─ ExpandEntry / Driver
       └─ Final position writer
```

具体职责：

1. **Gradient preparation**：将 `GradientContainer` 放到目标设备，必要时复制 split/value gradient，完成行采样、量化或精度转换。
2. **Data/page layer**：建立 `HistogramCuts`、访问量化 bin/原始值，并处理 page 与全局 row 的关系。
3. **Row partitioner**：保存每个节点的行集合，应用 split 后产生左右孩子集合，最后将叶 node id 写回全局位置数组。
4. **Histogram builder/storage**：清零并累加 bins，维护节点缓存，执行 parent-child subtraction 和 distributed allreduce。
5. **Split evaluator**：扫描 histogram，计算 gain、leaf weight、缺失默认方向、类别 bitset 和约束过滤。
6. **Expand scheduler**：通过 `Driver` 或后端自己的队列决定当前扩展的节点，遵守 depthwise/lossguide、max depth/max leaves。
7. **Tree applier**：将候选写入 `RegTree::ExpandNode` 或 `ExpandCategorical`，并同步约束状态。
8. **Finalizer**：确保所有样本都有有效/采样编码的叶位置，供 GBTree 更新预测缓存。

并非每个后端都必须把这些组件写成独立 class，但每项职责都必须存在。把 GPU histogram 写好却没有正确的 final position，会导致训练树看似正确但下一轮 prediction cache 错误；只实现 row partition 而没有全局 histogram 同步，则分布式树会分叉。

### 7.5 CPU TreeUpdater 的状态和流程

CPU updater 的外层类是 `src/tree/updater_quantile_hist.cc::QuantileHistMaker`，内部有单目标 `HistUpdater` 和多目标 `MultiTargetHistBuilder`。关键状态包括 `HistMakerTrainParam`、`ColumnSampler`、`Monitor` 和可复用的实现对象。实际流程为：

```text
QuantileHistMaker::Update
  ├─ 检查目标树类型，选择 single/multi target builder
  ├─ 获取 split gradient，必要时复制并按 sampler 采样
  └─ 对 out_trees 中每棵树：
       UpdateTree<CPUExpandEntry>
         ├─ InitData: 取得 GHistIndexMatrix page，初始化 partitioner/evaluator/hist cache
         ├─ InitRoot: 建根 histogram、求根统计、设置根权重、评估根 split
         ├─ while expand_set 不为空:
         │    ApplyTreeSplit
         │    UpdatePosition
         │    BuildHistogram（显式小孩子 + subtraction 另一个孩子）
         │    EvaluateSplits
         │    Driver.Push/Pop
         └─ LeafPartition -> out_position
```

CPU 的一个重要特点是算法的主循环、histogram 累加、split 评估和 row partition 都在同一 host 内存模型中，因而是新后端做结果对照的最好基线。新后端不一定复用这个类，但应首先实现相同的步骤和输出契约。

### 7.6 CUDA TreeUpdater 的外层与设备内层

CUDA 的外层 `GPUHistMaker` 在 `src/tree/updater_gpu_hist.cu`，设备侧单目标 builder 为 `GPUHistMakerDevice`，多目标 builder 为 `cuda_impl::MultiTargetHistMaker`（定义在 `updater_gpu_hist.cuh`）。这个拆分很适合作为新后端模板：外层负责 XGBoost 接口和生命周期，内层负责设备算法。

外层的关键逻辑是：

```cpp
void GPUHistMaker::Update(..., Span<HostDeviceVector<bst_node_t>> out_position,
                          vector<RegTree*> const& trees) {
  in_gpair->gpair.SetDevice(ctx_->Device());
  for (size_t i = 0; i < trees.size(); ++i) {
    InitData(param, p_fmat, trees[i]);
    if (trees[i]->IsMultiTarget()) {
      p_mtimpl_->UpdateTree(in_gpair, p_fmat, task_, trees[i], &out_position[i]);
    } else {
      p_scimpl_->UpdateTree(in_gpair->gpair.Data(), p_fmat, trees[i], &out_position[i]);
    }
  }
}
```

`InitDataOnce` 只在数据/参数初始化时取得 cuts、batch pointers、dense compression 信息并创建内层 builder。内层 builder 每轮 `Reset` 梯度、采样、partitioner、evaluator 和 histogram storage；这区别于“每个节点重新分配整个 backend”。

CUDA 单目标 `UpdateTree` 的核心顺序是：

```text
Reset
  ├─ GradientQuantiser + quantised gpair
  ├─ Sampler
  ├─ RowPartitionerBatches::Reset
  ├─ ColumnSampler / interaction constraints / GPUHistEvaluator::Reset
  └─ DeviceHistogramBuilder::Reset
InitRoot
  ├─ device reduce root gradient + GlobalSum
  ├─ AllocateHistograms(root)
  ├─ 遍历 EllpackPage 建 root hist + AllReduceHist
  └─ GPUHistEvaluator::EvaluateSingleSplit
while expand_set 非空
  ├─ ApplySplit: RegTree::Expand + interaction constraint/evaluator 更新
  ├─ 过滤 driver 可继续扩展的 candidates
  ├─ PartitionAndBuildHist
  │    ├─ CreatePartitionNodes（把 tree split 转为 kernel 输入）
  │    ├─ AssignNodes（按 Hessian 选择显式构建/减法节点）
  │    ├─ AllocateHistograms
  │    ├─ 每个 EllpackPage: row partition + BuildHistogram
  │    └─ ReduceHist（AllReduce + subtraction + 必要时完整重建）
  ├─ EvaluateSplits（设备 kernel，候选回到 pinned/host 供 Driver）
  └─ stream synchronize 后 Driver.Push/Pop
FinalizePosition
```

CUDA 特有但可借鉴的设计点：`EllpackPage` 使每行访问规则固定；`GradientQuantiser` 将累加转换为 `GradientPairInt64`；`FeatureGroups` 使局部 histogram 能使用 shared memory；`RowPartitioner` 用 scan/scatter 代替逐行 host 分支；`PinnedMemory` 用于候选和 metadata 的 host-device staging。新后端应复用这些**设计意图**，而不是复制 CUDA 类型或调用 CUDA API。

### 7.7 SYCL TreeUpdater 的对照

SYCL 的外层类是 `plugin/sycl/tree/updater_quantile_hist.h/.cc::QuantileHistMaker`。它保存自己的 `HistMakerTrainParam`，持有公共/插件 `GHistIndexMatrix`，依据设备 fp64 能力在 `HistUpdater<float>` 和 `HistUpdater<double>` 中选择实现，并在单机/分布式时注入不同的 `HistSynchronizer` 和 `HistRowsAdder`。

这说明 TreeUpdater 并不要求后端必须与 CUDA 的类层次相同。只要外层完成 `Configure`、`Update`、配置保存和注册，内部可以采用最适合新设备的策略类。SYCL 将 histogram 同步、行添加和 kernel dispatch 独立出来，适合新后端借鉴；但其功能覆盖和数据路径需要单独验证。

### 7.8 TreeUpdater 的生命周期和不变量

通常一个 updater 实例会跨越多轮训练复用，而每轮可能有多棵树。实现时必须区分：

- **跨轮/跨树可复用**：cuts、特征分组元数据、page 形状、设备 allocator、静态 kernel workspace；
- **每轮必须重置**：gpair、采样结果、row partition、hist cache、节点统计、列采样和 interaction constraint 状态；
- **每棵树必须独立**：树节点、candidate queue、hist node map、out position、随机采样（按设计使用不同 seed）。

关键不变量包括：`out_position.size() == out_trees.size()`；每个 output position 的长度与 DMatrix 全局行数一致；histogram cuts 与所有 page 一致；根及每个孩子的 node stats 与参与训练的 gpair 相符；`RegTree` 在 evaluator、partitioner、predictor 看到的 split 语义一致。

---

## 8. 以 CUDA 为参考快速适配新后端

### 8.1 先做“外层复制”，再替换“设备内层”

最短可行路径不是复制整个 `updater_gpu_hist.cu`，而是按下面边界实现：

```text
NewBackendHistMaker : TreeUpdater
  ├─ Configure / LoadConfig / SaveConfig / Name
  ├─ Update：遍历 trees，准备 gpair，调用 BackendHistMaker
  └─ BackendHistMaker
       ├─ Reset
       ├─ InitRoot
       ├─ ApplySplit
       ├─ PartitionAndBuildHist
       ├─ EvaluateSplits
       └─ FinalizePosition
```

可直接参考的 CUDA 文件对应关系：

| 新后端职责 | CUDA 参考实现 | 适配时要保留的语义 |
|---|---|---|
| 外层 updater | `GPUHistMaker`，`updater_gpu_hist.cu:647` | registry、配置、逐树循环、scalar/multi-target 分派、同步树检查 |
| 每轮 reset | `GPUHistMakerDevice::Reset` | gpair 设备化、sampling、partitioner/evaluator/hist 重置 |
| 根初始化 | `GPUHistMakerDevice::InitRoot` | root sum、root hist、全局同步、root leaf weight、首 split |
| 扩展循环 | `GPUHistMakerDevice::UpdateTree` | Apply -> valid candidates -> partition/build -> evaluate -> Driver |
| 行和 hist 合并 | `PartitionAndBuildHist` / `ReduceHist` | 同一次 page 访问中分区与累加、减法失败时完整重建 |
| split 评估 | `gpu_hist/evaluate_splits.cuh` | bin 扫描、gain、missing direction、categorical、约束、tie-break |
| hist 存储 | `gpu_hist/histogram.cuh` | node-id 到 buffer、清零、容量策略、allreduce、subtraction |
| 行分区 | `gpu_hist/row_partitioner.cuh` | node rows、空局部分区、全局 row offset、最终 leaf positions |
| 数据访问 | `EllpackPage` accessor | bin/cut/缺失值/类别判断与树 split 语义一致 |

“参考 CUDA”应理解为流程和职责参考。CUDA 的 `__device__` lambda、Thrust、`cudaMemcpyAsync`、`cudaStream`、`GradientPairInt64` 和 `FeatureGroups` 不能直接假定新设备有等价实现。逐个替换 runtime primitive，同时保持上表的输入、输出和同步点。

### 8.2 最小单目标原型的实施顺序

建议先用一个能通过 CPU 对比的单目标数值特征版本：

1. **后端 runtime**：实现 device ordinal、queue/stream、同步、分配/释放和错误检查；先让 host 可调用设备 kernel。
2. **数据搬运**：读取公共 `GHistIndexMatrix` 或生成新后端 page；先支持单 page、稠密数值数据，固定并验证 cuts。
3. **梯度准备**：将 `GradientContainer::Grad()` 转为后端可读布局；先使用足够精度的 float/double，暂不引入复杂量化。
4. **root histogram**：实现清零、按 bin 累加、root reduce 和 root split；与 CPU 逐 bin 比较。
5. **row partition**：实现按 `RegTree` split 的 left/right 判定，先用简单输出数组，验证每行恰好落入一个孩子。
6. **child histogram**：实现显式构建小孩子；之后添加 parent-sibling subtraction；最后再加 cache eviction 和多节点批处理。
7. **split evaluator**：实现数值特征、缺失默认方向、gain/正则/min child weight 和 tie-break；可暂时在 host evaluator 上完成候选评估，以尽快打通闭环。
8. **tree loop**：接入 `Driver` 或后端等价队列，完成 ApplySplit、深度/叶数限制和 final position。
9. **注册与选择**：注册 `grow_new_backend_hist`，通过显式 updater 先运行；确认 `out_position` 能更新 GBTree prediction cache。
10. **预测**：首版可让普通预测回退 CPU，只要模型是标准 `RegTree`；随后再实现新后端 Predictor。

这种“设备负责累加/分区，host 暂时负责 evaluator/queue”的混合版本通常比一次实现完整 CUDA 风格流水线更容易定位错误。等语义稳定后，再将 split evaluation、candidate staging 和调度移到设备。

### 8.3 从最小版本扩展到 CUDA 级能力

按风险从低到高扩展：

**第一层：批处理和内存效率**

- 多 node 一次 kernel 调用；
- node histogram 连续分配和按 node id 查找；
- row index 由 list 改为 segment/compact buffer；
- page 读取、row partition 和 histogram build 融合，减少重复带宽。

**第二层：精度和吞吐**

- 局部 histogram + block/workgroup reduction，减少全局原子；
- 根据 bins、特征密度和设备片上存储选择 atomic/local/buffer 路径；
- 需要时实现梯度量化，但必须先验证范围、舍入和溢出；
- 设备特征分组或 tiled layout，改善 histogram locality。

**第三层：完整数据和模型能力**

- 稀疏/缺失、类别 bitset、外存多 page；
- 多目标/vector leaf 和 value gradient；
- distributed histogram allreduce、异步 collective；
- DART、in-place prediction、leaf/SHAP/interaction。

不要在第一版同时改变数据分桶规则、梯度精度、缺失编码和 split tie-break。每增加一个变量都应有独立的 CPU reference 测试，否则出现树结构差异时很难判断来源。

### 8.4 新后端代码的推荐目录

可以采用 CUDA/SYCL 的“外层 updater + backend 子目录”结构：

```text
plugin/my_backend/
  CMakeLists.txt
  device_manager.{h,cc}       // 设备枚举和 queue/stream
  memory.{h,cc}               // device/shared buffer
  data/{page,accessor}.*      // 可选的后端量化页面
  tree/
    updater_hist.{h,cc}       // TreeUpdater 外层和 registry
    hist_builder.*             // 清零、累加、缓存、减法
    row_partitioner.*          // split 后行重排
    split_evaluator.*          // gain/categorical/constraints
    expand_entry.*             // 后端 candidate encoding
    synchronizer.*             // single/distributed allreduce
  predictor/                   // 可选，首版可 CPU fallback
```

若新后端必须放在 `src` 而不是插件目录，也应将公共 XGBoost 接口与设备头文件隔离，避免 CPU-only 构建包含设备 SDK。参考 SYCL 的插件构建和 CUDA 的 `#if defined(XGBOOST_USE_CUDA)` 分层。

### 8.5 适配完成的验收顺序

先验证接口和闭环，再验证性能：

1. updater 能注册、创建、配置、保存/加载配置；
2. 单轮单树 scalar hist 训练成功；
3. root/每个 child histogram 与 CPU 对齐；
4. 每个 candidate 的 feature、threshold、default direction、gain 与 CPU 在容差内一致；
5. 最终 `RegTree` 和 `out_position` 正确；
6. 多轮训练 prediction cache 与完整重算预测一致；
7. 模型可在 CPU 加载和预测；
8. 再增加稀疏/缺失、采样、约束、parallel trees、多 page、类别、多目标、分布式；
9. 最后测端到端速度和内存，不只测 histogram kernel。

### 8.6 什么时候可以“复用 CUDA 的 TreeUpdater 外壳”

满足以下条件时可以较多复用 CUDA 的外层设计：

- 新设备能接受一个明确的 device Context；
- `DMatrix` 能提供稳定的量化 cuts 和 page 迭代；
- 新设备能把梯度、树节点 split metadata、候选和 position 在 host/device 间同步；
- 仍输出 `RegTree`，并能满足 `TreeUpdater::Update` 的位置编码契约；
- `GBTree` 的预测器可以 CPU fallback 或已有新设备 predictor。

如果新设备的内存是完全不可由 host 访问的、数据页生命周期异步、或 collective 必须绑定专用通信队列，那么只复用 CUDA 外层代码容易引入隐式同步和悬空 buffer。此时应保留同样的阶段边界，但重写资源生命周期管理。

---

## 9. 添加新后端：复用边界与实现步骤

### 9.1 推荐架构：复用 GBTree/RegTree，新增后端 updater

如果新加速器仍构造 XGBoost 的标量/向量 `RegTree`，优先**复用 `GBTree` 与 `GBTreeModel`**。不要复制整套 Booster。新设备的核心工作一般落在：

1. `TreeUpdater` 新实现：输入梯度和 `DMatrix`，构建树并输出每行叶位置；
2. 新后端 histogram、分区、split evaluator 和设备运行时；
3. 用户设备/`tree_method=hist` 到 updater 名称的选择路径；
4. Predictor 及其在 `GBTree` 中的创建、分发和训练缓存支持；
5. 构建配置、插件注册/强制链接、测试和文档。

只有当模型状态或学习算法无法表达为现有 `RegTree` 与 `TreeUpdater` 契约时，才考虑新建 `GradientBooster`。另一个设备后端通常不是新 Booster。

### 9.2 分阶段实现建议

#### 阶段 A：定义覆盖范围与限制

先选定目标：单目标数值特征、内存数据、hist 建树、普通批量预测等。列出暂不支持的能力：类别特征、多目标/vector leaf、外存、分布式、DART、in-place prediction、SHAP 等。参数不支持时在配置阶段验证并明确报错。

#### 阶段 B：先打通数据和 updater 契约

实现并注册 `TreeUpdater` 派生类（使用 `XGBOOST_REGISTER_TREE_UPDATER`），配置 `Context`、训练参数，消费 `GradientContainer`，修改传入 `RegTree`，填满对应 `out_position`。

需要作出的数据路径选择：

- **直接复用 host `GHistIndexMatrix`**：适合设备可直接读 host/shared memory、数据较小或先做功能原型；需要量化拷贝成本；
- **转换为新设备 page**：适合持续训练/大数据，需要实现量化、缺失编码、batch/cut 生命周期；
- **基于 `EllpackPage` 或公共数据适配器**：仅在布局和运行时实际兼容时复用，不要依赖 CUDA 具体类型假设。

首个版本优先保证 CPU 对齐、模型正确、缓存正确，再做设备专属布局和优化。

#### 阶段 C：实现 histogram 与树生长

可按下列职责拆分内部组件，不必一开始沿用 CPU 类名：

```text
BackendHistBuilder    // 累加、清零、缓存、父减子、全局同步
BackendRowPartitioner // 按 split 将 node rows 划到 child rows
BackendEvaluator      // 扫 bins 计算 split/gain/默认方向/类别
BackendTreeUpdater    // init root -> loop -> apply split -> final positions
```

可以选择复用 host 侧 `TreeEvaluator`、`RegTree::ExpandNode` 和参数数学，但需要规定设备候选的数据编码、精度、复制及同步点。确保 `hist[parent] = hist[left]+hist[right]` 在当前精度下成立；对无父 cache、外存多 page、分布式等情况设置完整重建路径。

#### 阶段 D：将设备加入树选择路径

确认 `Context` 能表示和解析新 device；按现有 dispatch 风格接入设备到 updater 的映射（`src/gbm/gbtree.cc::MapTreeMethodToUpdaters` 等），并处理用户显式 `updater` 的行为。新设备编译关闭时不能产生未定义注册/符号；编译开启时静态库链接要确保注册目标文件没有被 linker 丢弃（可参考 registry file tag / link tag 模式）。

参数 `device=new_device` 本身不会自动令 CPU updater 在新设备执行。设备标识、内存 allocator、数据页、updater 注册和选择必须实际连通。

#### 阶段 E：实现预测器与缓存路径

训练新增树后，GBTree 用 updater 提供的叶位置增量更新训练预测缓存；后续普通预测仍要将新模型树送入正确 `Predictor`。至少审查：

- `PredictBatch`/raw margin；
- 训练期间 `InitOutPredictions` 和 `PredictFromLeafIds`；
- `InplacePredict` 的输入格式和回退策略；
- leaf index、SHAP contribution、interaction contribution；
- DART tree weight override/dropout；
- 多输出组与 `iteration_range`。

阶段性可以让某些推理模式显式回退 CPU 或报不支持，但必须保证普通预测、base score/base margin 和训练 cache 的语义正确。仅实现 updater 不等于完整设备训练/推理支持。

#### 阶段 F：扩展并验证能力

逐步增加类别特征、多目标/vector leaf、分布式、外存、DART 等。每项都涉及不同的统计布局、同步、模型元数据或调用路径，不应默认“hist 基本版通过即自动支持”。

### 9.3 适配工作矩阵

| 层 | 必须回答的问题 | 典型代码位置/范例 |
|---|---|---|
| 设备标识/runtime | device 字符串、ordinal、queue/stream、可用性错误如何处理？ | `include/xgboost/context.h`、`src/context.cc`、`plugin/sycl/device_manager.*` |
| 数据 | cuts 谁生成、page 生命周期、batch base row、缺失/类别如何编码？ | `src/data/gradient_index.h`、`src/data/ellpack_page.*` |
| 梯度与内存 | 梯度如何传输/驻留，精度和转换代价如何管理？ | `GradientContainer`、`HostDeviceVector`、`GradientQuantiser` |
| Histogram | 原子/局部缓冲/分层归并如何选；cache 和减法何时失效？ | `src/tree/hist/histogram.h`、`src/tree/gpu_hist/histogram.cuh` |
| 分区 | 行索引是连续段还是列表；空节点、页偏移和采样如何处理？ | `CommonRowPartitioner`、`src/tree/gpu_hist/row_partitioner.cuh` |
| split | 增益、阈值边界、缺失方向、类别、约束如何一致？ | `src/tree/hist/evaluate_splits.h`、GPU/SYCL evaluator |
| TreeUpdater | 更新既有 RegTree，参数/配置/输出 position 是否满足契约？ | `include/xgboost/tree_updater.h` |
| Predictor | raw/batch/in-place/leaf/SHAP 和 cache 是否可用？ | `include/xgboost/predictor.h`、`src/gbm/gbtree.*` |
| collective | histogram 的全局统计是否与 device buffer/stream 正确同步？ | `src/collective/`、CUDA/SYCL synchronizer |
| 构建/注册 | 可选编译、静态链接、宏、依赖隔离是否正确？ | `src/CMakeLists.txt`、`plugin/`、registry tags |

---

## 10. 容易遗漏的正确性与工程注意事项

### 10.1 数值与分裂一致性

- 每个 rank/设备需使用一致 cuts、类别码、特征类型和树配置；分布式树结构必须一致。
- 累加精度改变会改变接近阈值的候选排序。GPU 定点量化需要验证溢出界、量化尺度、反量化和 deterministic 语义；FP32 histogram 需要定义与 CPU 的误差容忍度。
- 候选 tie-break 规则影响树结构可复现性；应明确分裂相同增益时的顺序。
- 训练端行分区、树模型条件和预测端判定必须一致，尤其 `<=` 边界、NaN 默认方向和类别 bitset。
- 子节点 Hessian 必须满足 `min_child_weight`，`gamma`、`max_delta_step`、L1/L2、learning rate、单调约束均需覆盖。

### 10.2 形状、索引和外存

- `GradientContainer` 可有多个 target；gpair 的 row/target 形状、存储顺序不能假设恒为一维。
- DMatrix page 的局部 row id 与全局 row id 不同。注意 `base_rowid`、page 次序、`out_position` 的全局输出偏移。
- 空分区、极小节点、某个特征全缺失、所有 bin 为空、max_bin 很小等边界情况都要定义。
- 所有外存页应共享相容 cuts；不能让不同 batch 独立分桶后再把 bin id 当成同一空间合并。
- 采样行的位置编码和 `out_position` 大小必须匹配 GBTree 的预测缓存更新预期。

### 10.3 缓存、并发和异步执行

- histogram cache 是受限缓存，不保证父 histogram 永远可用；缓存淘汰时必须完整构建所需 histogram。
- 清零、复用、reallocate、异步 kernel 与 host 对 buffer 的读取之间必须有明确 stream/queue 依赖。
- sibling subtraction 的源和目标不能因复用/别名造成数据竞争；allreduce 必须在本地累加完成后进行，且在消费者读取前完成。
- 多个同时生长节点/多棵并行树需要防止临时缓冲互相覆盖；每棵树 sampling 与列采样随机状态要符合预期。
- 设备异常应在合理同步点抛出，避免异步错误延迟到不相关 API 才暴露。

### 10.4 功能声明和性能

- 把 CPU 做为对照，在同一 `DMatrix`、参数、随机种子下比较预测和树结构；允许规约误差时，不能只测最终指标。
- profiler 需统计页面转换/拷贝、梯度搬运、hist、allreduce、分区、split scan、输出 positions 和预测缓存更新。端到端速度由整条链路决定。
- 小数据可能由 kernel launch 和传输主导；大数据可能由带宽、原子冲突、设备内存与工作集主导。dispatch heuristic 应基于测量，而不是只按设备名称硬编码。
- 报告支持范围：hist 是否支持类别、vector leaf、外存、分布式、预测解释等分别说明。

### 10.5 建议验证场景

1. 数值特征：稠密/稀疏、缺失值、常量特征、不同 `max_bin`。
2. 树约束：浅/深树、`max_leaves`、depthwise/lossguide、`gamma`、`min_child_weight`、正则和单调约束。
3. 采样：行采样、列采样、多棵 parallel trees、重复训练的可复现性。
4. 结构：单/多目标、单/多 page、空 page、小 batch、稀有 bin。
5. 功能：类别特征（若声明支持）、分布式、外存、继续训练、DART、各类预测接口。
6. 结果：逐轮 raw prediction、树节点与 split、叶子位置、模型 save/load、CPU 与新后端交叉预测。

---

## 11. 源码阅读路线与术语表

### 11.1 推荐阅读顺序

1. `include/xgboost/tree_updater.h`：理解 updater 输入/输出契约。
2. `src/tree/updater_quantile_hist.cc::QuantileHistMaker::Update`、`UpdateTree`：读清 CPU 主循环。
3. `src/tree/common_row_partitioner.h::UpdatePosition`：理解行如何进入左右孩子。
4. `src/tree/hist/histogram.h::HistogramBuilder`、`MultiHistogramBuilder`：理解累加、缓存、allreduce、减法。
5. `src/tree/hist/evaluate_splits.h::HistEvaluator::EvaluateSplits`、`EnumerateSplit`：理解候选评估、缺失与类别。
6. `src/tree/driver.h` 与 `src/tree/hist/expand_entry.h`：理解生长队列及候选对象。
7. `src/tree/updater_gpu_hist.cu::UpdateTree`、`PartitionAndBuildHist`、`ReduceHist`：对照 CUDA 流程。
8. `src/tree/gpu_hist/histogram.cuh`、`row_partitioner.cuh`：看设备存储、量化和分区实现。
9. `plugin/sycl/tree/updater_quantile_hist.cc`、`hist_updater.h`、`hist_synchronizer.h`、`hist_dispatcher.h`：看插件化 SYCL 实现。
10. `src/gbm/gbtree.cc::MapTreeMethodToUpdaters` 与 GBTree predictor 选择：确认新 backend 如何被训练/预测选中。

### 11.2 术语表

| 术语 | 说明 |
|---|---|
| bin | 特征值经 cut 量化后的桶编号 |
| cut | 桶的边界值；`HistogramCuts` 保存各特征的边界 |
| gpair | 每行一阶梯度和 Hessian（`GradientPair`） |
| histogram | 某节点各 bin 的梯度/Hessian 累加统计 |
| node stats | 节点全体样本的梯度/Hessian 总和 |
| split gain | 分裂相对不分裂带来的目标改善，需扣除复杂度惩罚并遵循约束 |
| default direction | 特征缺失时默认走左/右的节点属性 |
| row partition | 按树当前 split 管理每节点对应的样本行集合 |
| subtraction trick | 用父 histogram 减一个孩子，恢复另一个孩子 histogram |
| `out_position` | updater 输出的每行最终叶节点 id，供预测缓存增量更新 |
| `TreeUpdater` | 树构建/更新的扩展接口；不是预测器，也不是整个 Booster |
| `RegTree` | XGBoost 树模型结构，保存节点、split、叶值及相关统计 |

## 总结

Histogram 的核心思想是先把浮点特征映射到有限 bins，再在每个树节点累加 bin 内的梯度统计，通过前缀和比较候选分裂。完整的 `hist` 建树还包含行分区、根/子节点统计、候选调度、约束处理、分布式同步、叶位置输出及训练预测缓存更新。

CPU、CUDA、SYCL 共享 `TreeUpdater`/`RegTree` 的上层契约，但使用不同的数据页、内存布局、累加精度、分区算法和同步策略。新后端如果仍产出兼容 `RegTree`，最经济的路径是复用 `GBTree` 与模型格式，新增后端专属 updater、histogram/分区 kernel、设备选择和 Predictor 接入；对未覆盖的类别、多目标、外存、分布式及解释性功能明确界定并分阶段实现。
