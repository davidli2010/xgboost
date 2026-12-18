# XGBoost DMatrix 数据格式与后端实现分析

本文面向首次阅读 XGBoost 数据层的读者，说明 `DMatrix` 的职责、公共数据结构、不同数据格式的布局和用途、CPU/CUDA/SYCL 路径如何产生并消费这些格式，以及新增后端时需要实现的工作。

主要源码入口：

- 公共接口与页面结构：`include/xgboost/data.h`
- 内存 CSR 矩阵：`src/data/simple_dmatrix.h/.cc/.cu`
- 外部内存矩阵：`src/data/sparse_page_dmatrix.h/.cc/.cu`、`src/data/*page_source*`
- Quantile DMatrix：`src/data/quantile_dmatrix.h/.cc/.cu`、`src/data/iterative_dmatrix.*`、`src/data/extmem_quantile_dmatrix.*`
- CPU histogram 索引：`src/data/gradient_index.h/.cc`
- CUDA ELLPACK：`src/data/ellpack_page.h/.cuh/.cu`、`src/data/ellpack_page_source.*`
- SYCL histogram 索引：`plugin/sycl/data/gradient_index.h/.cc`
- 数据导入适配：`src/data/adapter.h`、`src/data/array_interface.*`、`src/data/device_adapter.*`、`src/data/proxy_dmatrix.*`

设备标识、queue/stream 和后端管理的更大范围说明见[后端设备管理与适配分析](xgboost-device-management.md)；`HostDeviceVector` 及其后端实现另见[专门报告](xgboost-host-device-vector.md)。

---

## 1. `DMatrix` 是什么

`DMatrix` 是 XGBoost 内部的数据集抽象，负责让训练算法和预测算法用一致的接口访问：

1. **特征数据**：按算法需要提供行稀疏页、列页、量化 histogram 索引、ELLPACK 页等。
2. **元信息**：标签、样本权重、base margin、排序分组、特征名称/类型、类别信息等，由 `MetaInfo` 提供。
3. **批次和缓存**：数据可以在内存、磁盘缓存或外部迭代器中，算法通过批次迭代器逐页读取。
4. **输入适配**：从文件、内存数组、CSR/CSC/columnar 数据或外部 iterator 接入，再转成内部格式。

`DMatrix` **不是某一种稀疏矩阵格式，也不保证把全部输入装进一个连续数组**。它是接口和数据生命周期容器；具体派生类决定页面如何创建、缓存、重新生成或从外存读取。

标签和特征矩阵分开管理：DMatrix 持有/提供 `X` 的页面；`DMatrix::Info()` 返回 `MetaInfo`，其中有标签、权重等辅助数据。

---

## 2. 使用场景和类型族

### 2.1 常见场景

| 场景 | 常见 DMatrix 类型 | 主要数据表示 |
|---|---|---|
| 小/中型数据已在内存 | `SimpleDMatrix` | 一个内存 `SparsePage`（CSR）为基础，可懒生成 CSC、GHist 或 ELLPACK |
| 大数据无法全部驻留内存 | `SparsePageDMatrix` | `SparsePageSource` 分批读取/缓存，依算法再产生列页、Gradient Index 或 ELLPACK 页面 |
| hist 训练，使用外部数据 iterator | `IterativeDMatrix`（用户侧 QuantileDMatrix） | 初始化时多次遍历批次、计算 cuts 和量化索引；CPU/GPU 表示不同 |
| Quantile DMatrix 外存 | `ExtMemQuantileDMatrix` | 迭代器数据和量化页结合，以减少 CSR 中间数据及内存峰值 |
| 原位预测/临时输入代理 | `DMatrixProxy` | 暂存一批外部输入的适配器和元信息，不是持久化完整矩阵 |

这些类型并不只是“CPU DMatrix / CUDA DMatrix / SYCL DMatrix”三套平行类。大部分 DMatrix 类型是公共 CPU/CUDA 代码共享的；设备差异集中在具体页面格式、页面构建路径和适配器中。SYCL 算法还会在插件中把公共 `SparsePage` 批次转换成 SYCL 自己的数据结构。

特别需要区分**磁盘输入/缓存格式**和**训练时的算法页面格式**：从文件或外部内存读入数据，并不意味着先在 CPU 上构造 `GHistIndexMatrix`，再统一复制并转换到设备。常见文件输入会先经 parser/adapter 构造 `SparsePage`；之后由训练算法请求 `GHistIndexMatrix`、`EllpackPage` 或插件私有格式。外存模式还可能把不同的派生页分别写入 page cache。只有特定 QuantileDMatrix 初始化/加载路径才会直接持有量化索引或 ELLPACK；具体取决于创建时使用的设备路径和矩阵类型。

### 2.2 训练消费的数据路径

```text
输入适配器 / 文件 / iterator
              │
              ▼
       DMatrix + MetaInfo
              │ GetBatches<T>(ctx, BatchParam)
        ┌─────┼─────────────┐
        ▼     ▼             ▼
 SparsePage  GHistIndexMatrix  EllpackPage
    CSR        CPU/SYCL hist      CUDA hist
        │                         │
        └──────► updater / predictor ◄──────┘
```

页面请求由算法的 `GetBatches<T>` 类型、传入的 `Context` 和 `BatchParam` 决定。矩阵实现可以返回已有页面、惰性构建并缓存，或返回外存 page source 的迭代器。

---

## 3. 公共接口和关键数据结构

### 3.1 `DMatrix`

定义在 `include/xgboost/data.h`。核心接口：

| 接口 | 职责 |
|---|---|
| `Info()` | 读取/修改 `MetaInfo` |
| `Ctx()` | 获取创建矩阵时的运行上下文 |
| `GetBatches<T>()` | 按页面类型和可选参数请求数据批次 |
| `PageExists<T>()` | 查询某类格式的页面是否已经存在 |
| `NumBatches()` / `BatchPtr()` | 批次数及页面的全局行边界 |
| `IsDense()` | 通过元信息判断矩阵是否稠密 |
| `Slice(ridxs)` | 产生按行切片的数据矩阵；外存/Quantile 类型有的明确不支持 |
| `Load(uri)` / `Create(adapter,...)` | 加载文件或由适配器创建矩阵 |
| callback `Create(...)` 重载 | 从用户 iterator 创建 Quantile 或外部内存矩阵 |
| `Cats()` / `CatsShared()` | 访问类别信息 |

页面工厂是 protected virtual 接口，由派生类实现：`GetRowBatches`、`GetColumnBatches`、`GetSortedColumnBatches`、`GetEllpackBatches`、`GetGradientIndex` 和 `GetExtBatches`。公共模板特化将 `GetBatches<T>` 映射到相应页面工厂。

### 3.2 `MetaInfo`

`MetaInfo` 是数据集元信息容器，常驻内存。主要字段：

- `num_row_`、`num_col_`、`num_nonzero_`；
- `labels`、`weights_`、`base_margin_`；
- 排序任务的 `group_ptr_`；
- 生存分析的上下界标签；
- `feature_names`、`feature_types`、`feature_weights`；
- 类别特征的 `CatContainer`。

它负责元信息验证、切片、合并、array-interface 读写和二进制序列化。主机数组和设备输入的元信息路径不同；`data.h` 中有 `SetInfoFromHost` 和 CUDA 专用 `SetInfoFromCUDA`，SYCL/新后端设备元信息必须由对应路径支持，不能假定通用 `SetInfo` 会自动理解所有设备指针。

### 3.3 `BatchParam`

用于请求/构建量化页面时控制格式和缓存：

- `max_bin`：每特征最大分箱数；
- `hess`：近似 sketch 使用的 Hessian span；
- `regen`、`forbid_regen`：重建或禁止重建索引；
- `sparse_thresh`：hist 索引列式表示选择等参数；
- `prefetch_copy`、`n_prefetch_batches`：外存/GPU 预取路径参数。

矩阵会保存 `MakeCache()` 后的参数用于判断现有页面能否复用、何时需要重新生成。新增格式时要明确哪些参数影响页面内容，且纳入缓存一致性判定。

### 3.4 批次迭代器

- `BatchIteratorImpl<T>`：多态实现接口，定义 dereference、递增、结束和当前页共享指针。
- `BatchIterator<T>`：对实现做 shared ownership 包装，并提供类似 forward iterator 的访问。
- `BatchSet<T>`：可用于 range-for 的批次集合包装。

例如：

```cpp
for (auto const& page : dmat->GetBatches<SparsePage>()) {
  // 消费一页 CSR 数据
}
```

迭代期间 page 通常以 `shared_ptr<const T>` 语义提供，外存 source 可异步预取但必须限制同时存活的页数，避免调用方无意中把全部数据重新留在内存中。

---

## 4. 具体数据格式及其职责

### 4.1 `Entry` 和 `SparsePage`：基础 CSR 行页

`Entry` 是单个非零项：`index`（特征编号）和 `fvalue`（值）。`SparsePage` 用 CSR 布局保存一批行：

```text
offset: [0, row0_nnz, row0_nnz+row1_nnz, ...]
data:   [(feature,value), (feature,value), ...]
```

字段：

- `offset`：每行的起止位置，长度为行数 + 1；
- `data`：连续的 `Entry` 数组；
- `base_rowid`：该批在全局矩阵中的首行号。

`SparsePage` 还提供排序、转置、列索引重排、追加等操作。`HostSparsePageView` 是由 offset/data span 构成的只读 CSR view，不拥有底层存储。

**用途：**统一输入表示、CPU tree algorithms、生成 CSC/GHist/ELLPACK 的来源，以及 SYCL 插件当前主要读取的标准页格式。`SimpleDMatrix` 的主存储就是一个 `SparsePage`；外存 DMatrix 则由 `SparsePageSource` 按批次产生它。

### 4.2 `CSCPage` 和 `SortedCSCPage`：列式页

两者在类型上继承 `SparsePage`，语义分别是 CSC 列布局和按值排序的列页。主要用于需要按特征扫描/排序的 updater。它们通常从 CSR `SparsePage` 转置生成；SimpleDMatrix 会懒生成并缓存，外存 DMatrix 可通过对应 page source 缓存到文件。

这不是 CUDA/SYCL 独有格式，CPU 树算法也会使用。新设备后端可复用该格式，但应确认访问模式、排序要求和数据能否高效搬到设备侧。

### 4.3 `GHistIndexMatrix`：CPU histogram 的量化索引

`src/data/gradient_index.h` 定义 CPU/common 的 `GHistIndexMatrix`，将浮点特征值映射到特征 cuts 对应的整数 bin index。逻辑布局为按行压缩的 CSR 索引：

- `row_ptr`：每行的 bin index 范围；
- `index`：压缩的 bin id（按 bin 范围选择 8/16/32-bit）；
- `cut`：各特征的 histogram cuts；
- `hit_count`：每个 bin 的命中计数；
- `base_rowid`、`isDense_` 等批次/密度元数据；
- 可选 `ColumnMatrix` 转置组织，供列访问优化。

创建时经 `SketchOnDMatrix`/adapter batch 统计 quantile cuts，再把每个非缺失值转换为 bin。CPU `hist` updater 主要消费这种格式。密集矩阵可利用连续特征位置压缩索引；稀疏矩阵需保留更完整的索引信息，并按 sparse threshold 选择列矩阵表示。

### 4.4 `EllpackPage`：CUDA histogram 的量化压缩页

`EllpackPage` 在公共头文件中用 PImpl 隐藏实现，具体 `EllpackPageImpl` 位于 `src/data/ellpack_page.cuh`。它将特征值量化成 bin index，并按 ELLPACK 思路用每行固定 `row_stride` 表示：

- bin id 使用压缩迭代器按位宽存储；
- 缺失值使用 null sentinel；
- `row_stride` 对稀疏数据通常由最大行长度等信息确定；
- 页面携带 `base_rowid`、行数、特征数和 `HistogramCuts`；
- `EllpackAccessorImpl` 是不 owning 数据的轻量 kernel view，提供 `GetBinIndex` / `GetFvalue`。

ELLPACK 主要服务 CUDA `gpu_hist`，适合驻留 GPU、按行并行遍历；相比 CSR 更紧凑且便于 kernel 访问，但其构建和存储与直方图 cuts、缺失值编码及设备压缩实现耦合。

**bin index 在 ELLPACK 页面构建时就已经建立并编码**，不是 `gpu_hist` 开始每轮建树时才从浮点值转换。普通 `EllpackPageImpl(ctx, dmat, param)` 路径先计算/取得 `HistogramCuts`，再遍历 `DMatrix::GetBatches<SparsePage>()`，由 `CreateHistIndices` 在 CUDA kernel 中把每个有效特征值映射到 bin 并写进压缩 ELLPACK buffer。QuantileDMatrix 的 GPU 初始化也可从 adapter batch 直接构造 ELLPACK。

还有一条转换路径：`EllpackPageImpl(ctx, GHistIndexMatrix const&, ...)` 在 `src/data/ellpack_page.cu` 中实现，它把已有 CPU GHist 索引及其 `row_ptr` 拷到 GPU，再由 `CopyGHistToEllpack` kernel 写成 ELLPACK 压缩符号。因此只有具体矩阵路径先有 CPU GHist 时，才会发生“GHist → ELLPACK”；这不是普通 CUDA DMatrix 的必经步骤。之后 `src/tree/updater_gpu_hist.cu` 请求 ELLPACK 页并通过 accessor 读取 bin，构建梯度 histogram。

### 4.5 SYCL 插件的 histogram index

SYCL 插件在 `plugin/sycl/data/gradient_index.h` 定义自己的 `xgboost::sycl::common::GHistIndexMatrix` 和 `Index`：

- `Index` 用 `USMVector<uint8_t, on_device>` 保存压缩 bin index；
- 还有 hit count、sort buffer、cuts、bin 数、特征数、row stride 等；
- `Init(queue, ctx, dmat, max_num_bins)` 从 `DMatrix` 构建插件侧索引。

SYCL updater 从 `DMatrix::GetBatches<SparsePage>()` 读共享 CSR 页，然后在插件代码中用 queue/kernels 生成 SYCL histogram index。它复用 `DMatrix` 公共输入契约与部分公共 histogram cuts 语义，但不等于直接复用 CPU `GHistIndexMatrix` 的存储实现。

### 4.6 外部内存 page 与缓存

外存矩阵不是一种单一数值布局，而是 page source 加缓存策略：

- `SparsePageDMatrix` 通过 `SparsePageSource` 读取 callback iterator，生成 CSR 行页；
- CSC、sorted CSC、gradient index、ELLPACK 可以由对应 source 从 CSR/source page 派生并写入分片 cache；
- `Cache` 记录 cache 文件名、格式后缀、页 offset、是否 host-resident 及写入完成状态；
- page iterator 以共享页返回，并对异步预取数量设限；数据页对消费者是只读的，修改应通过参数改变后重新生成。

外存需要额外考虑页格式版本/序列化、磁盘与 host/device cache 的转换、预取并发上限、reader 重置、异常清理和模型/数据生命周期。

因此，“从磁盘加载”不是固定的 CPU-GHist 转换流程。`DMatrix::Load(uri)`、文本文件 parser、callback iterator、原始外部数组等入口不同，创建出的矩阵类型和初始页面也不同。即便外存 cache 落盘，也可能缓存 CSR、gradient-index 或 ELLPACK 等不同 page format；加载某种缓存页时只是恢复该缓存格式，不代表所有输入先经过 CPU `GHistIndexMatrix`。

---

## 5. 派生 DMatrix 和格式生成策略

### 5.1 `SimpleDMatrix`：单页内存矩阵

`SimpleDMatrix` 的主存储成员是 `shared_ptr<SparsePage> sparse_page_`，并为其他表示提供懒缓存：`column_page_`、`sorted_column_page_`、`ellpack_page_`、`gradient_index_` 和关联的 `batch_param_`。

CPU adapter 构造会遍历 adapter batches，调用 `SparsePage::Push` 形成 CSR，并收集 labels、weights、base margin、qids/categories 及行列/nnz 信息。读取行批次直接返回已有 CSR；请求 CSC 时转置；请求 sorted CSC 时再排序；请求 GHist/ELLPACK 时依据 `Context` 和 `BatchParam` 构建缓存。

同一个 `SimpleDMatrix` 因此可能在其生命周期中逐渐持有多种表示。内存成本不仅是原始 CSR；是否生成和保留其他格式会影响峰值内存。

### 5.2 CUDA `SimpleDMatrix` 的设备输入

`src/data/simple_dmatrix.cu` 为 CUDA array/columnar adapter 提供构造路径：从 adapter 的 device 信息确定 CUDA ordinal，设置 CUDA device，直接 dispatch CUDA batch，将输入拷贝/整理为 `SparsePage` 结构并保留 CUDA `fmat_ctx_`。这使“DMatrix 主表示叫 SparsePage”并不等于输入只经 CPU 解析；页面数组可由 HostDeviceVector 管理并位于设备侧。

### 5.3 `SparsePageDMatrix`：外部内存

它保存 `MetaInfo`、初始化 context、cache prefix/config、iterator/proxy 及一组 page source。责任链为：

```text
用户 callback iterator → DMatrixProxy → SparsePageSource →
    CSC/SortedCSC/GHist/ELLPACK page source → updater
```

CSR source 是其他表示的来源。`GetGradientIndex` 根据 cuts、`BatchParam`、密度和 feature type 建立或复用缓存；CUDA `GetEllpackBatches` 直接从数据/source 建立设备 ELLPACK cache。CPU 构建的 CUDA ELLPACK 工厂会报 GPU 不支持。

### 5.4 `QuantileDMatrix` / `IterativeDMatrix`

QuantileDMatrix 是为 histogram 训练构造的中间存储，迭代消费输入批次、计算 cuts 和索引，避免拼接完整 CSR。公共 `QuantileDMatrix` 基类明确限制：普通 row/column pages 不一定可用；其 CPU 格式与 GPU 格式不同。`IterativeDMatrix` 保存 `ellpack_` 或 `ghist_` 和对应的 `BatchParam`：

- **CPU 初始化**主要生成 `GHistIndexMatrix`；
- **CUDA 初始化**计算 cuts/row metadata 并逐批生成/合并 `EllpackPage`；
- 请求 Ellpack 时可基于已保存的 gradient index 转换，或由已有 ELLPACK 直接返回；
- cuts/index 等初始化参数需与训练请求一致，禁止不安全重建。

### 5.5 `ExtMemQuantileDMatrix`

将 quantile 预处理与外存 page source 结合：目标是避免将所有输入拼接成一个巨大 CSR，并可按批生成/缓存 gradient-index 或 ELLPACK 页面。后端需处理页面落在 host 还是设备、host/device cache 比例、压缩、页拼接、prefetch 和算法消费速度之间的权衡。

### 5.6 `DMatrixProxy`

代理矩阵不是持久矩阵。它关联一个临时 adapter 或迭代器 batch，服务于 C API 数据导入、external iterator 和 inplace prediction。多数 `GetBatches` 对 proxy 不可用；它通过特定数据设置接口描述当前 batch 的 dense/CSR/columnar/CUDA 数据，并将对应数据视图暴露给适配路径。

---

## 6. 各 DMatrix 类型在哪些后端使用

这里把“DMatrix 类是否被使用”与“页面是否驻留设备端”分开说明。`DMatrix` 是主机侧 C++ 对象；它可以持有或提供 host/device 页面，host 上调用 `GetBatches()` 也可能触发设备页面生成。不能简单把一个 DMatrix 类标成“CPU 类”或“GPU 类”。

| 类型 | CPU 路径 | CUDA 路径 | 当前 SYCL 路径 | 说明 |
|---|---|---|---|---|
| `SimpleDMatrix` | 基本路径：adapter/file 形成主机 CSR `SparsePage`；CPU hist 需要时生成 common `GHistIndexMatrix` | CUDA array/columnar 有专门 adapter 构造路径；`gpu_hist` 从它请求/生成 `EllpackPage`，页面数据可驻留 GPU | SYCL updater 可消费其 `SparsePage`，再在插件中构建 SYCL USM 索引；主机 SparsePage 与 SYCL 设备索引分属不同格式 | 最通用的内存 DMatrix；CSR 是共同输入页，不意味着全部计算都在 CPU |
| `SparsePageDMatrix` | 外存 CPU 路径：iterator → CSR page source；CPU hist 建立/读取 GHist page cache；也可生成列页 | CUDA 外存路径可构建/缓存 ELLPACK，并支持 host/device cache 与 prefetch；CPU `GetGradientIndex` 页也可供相应流程使用 | 插件可读取其 `SparsePage` batches 并构造自有索引；不应假定 CUDA ELLPACK source/cache 自动适用于 SYCL | DMatrix 类本身是共享实现；页来源/派生格式带有后端路径 |
| `IterativeDMatrix` / `QuantileDMatrix` | `InitFromCPU` 多遍扫描 iterator，生成 common `GHistIndexMatrix`；使用 CPU hist 时直接消费该索引 | `InitFromCUDA` 生成/合并 `EllpackPage`；可在特定查询路径从 ELLPACK 派生 GHist index | 构造分支按 `ctx->IsCUDA()` 判断，否则走 `InitFromCPU`；但其 `GetRowBatches()` 明确不提供 SparsePage，而当前 SYCL updater 的插件 `GHistIndexMatrix::Init` 从 `GetBatches<SparsePage>()` 构建。因此不能仅因构造走 CPU 路径就认定 SYCL hist 可用，当前插件路径需按此限制处理/验证 | QuantileDMatrix 是格式受限的中间存储，不等价普通 SimpleDMatrix |
| `ExtMemQuantileDMatrix` | `InitFromCPU` 生成 `GHistIndexMatrix` 外存页；相关 `GetGradientIndex` 有 CPU 格式路径 | CUDA 构造生成 ELLPACK 外存页；`GetGradientIndex` 在 CUDA 初始化来源下会报不能用于 CPU | 构造函数 CPU/非 CPU 分支是 `if CPU -> InitFromCPU; else -> InitFromCUDA`；SYCL 因非 CPU 会落到 CUDA 初始化分支，而非 SYCL 专用实现。因此当前不能视为 SYCL 支持路径 | CUDA 外存 Quantile 实现高度依赖 CUDA ELLPACK source、prefetch 和设备 cache |
| `DMatrixProxy` | 支持 host array/columnar/CSR 设置，供 callback adapter 或临时输入 | 提供 CUDA array/columnar 专用 setter 和 CUDA device input 路径 | 有公共/插件 adapter 通过 host 可访问输入转成 SYCL 数据的路径，但公共 proxy API 没有等同 CUDA 的通用 SYCL device-pointer setter；具体零拷贝能力要看输入 adapter | 它是临时 batch 描述，不是可遍历的持久矩阵；所有 `GetBatches` 都报不支持 |

### 6.1 解读支持矩阵时的三个维度

1. **对象构造设备**：`DMatrix` 通常由 C++ host 代码创建；构造期间可以调用 CUDA/SYCL kernel，但对象本身不在 GPU 上。
2. **页面驻留位置**：SparsePage 的字段可能由 HostDeviceVector 管理；ELLpack/插件索引可能位于 GPU/USM；外存页面还可能落在 host cache、device cache 或磁盘。
3. **算法消费能力**：某 updater 会请求特定页面类型。页面存在或能由另一路径构造，不代表另一个 backend 的 updater 能消费它。比如 SYCL 插件 hist 的输入构建依赖 `SparsePage` 批次，而 QuantileDMatrix 基类明确不提供 row batches。

上述表格描述当前源码路径，不保证每一种 C API 组合都有完整后端支持。对 Quantile/外存/原位输入，适配时应验证实际构造入口、页面工厂和 updater 请求的模板类型是否闭合，而不是只检查设备字符串是否能被 `Context` 解析。

---

## 7. CPU、CUDA、SYCL 路径对比

| 项目 | CPU/common | CUDA | SYCL plugin |
|---|---|---|---|
| 公共 DMatrix API | `DMatrix`、`MetaInfo`、`BatchSet<T>` | 相同公共接口 | 消费相同 `DMatrix`/`SparsePage` 接口 |
| 主要输入页 | CSR `SparsePage`；按需 CSC/sorted CSC | 可从 host 或 CUDA adapter 构造 SparsePage；gpu_hist 主要消费 ELLPACK | 当前 updater 从 SparsePage 批次构建插件侧数据 |
| histogram 输入格式 | common `GHistIndexMatrix`，CSR bin index | `EllpackPage` / compressed ELLPACK accessor | 插件自己的 USM `GHistIndexMatrix`/Index |
| cuts 构建 | CPU quantile sketch | CUDA device sketch，可用 Hessian 加权 | 插件通过公共 DMatrix batches 和插件实现构建 cuts/index |
| 数据生成位置 | host parallel loops + host vectors | CUDA kernel、device vectors、CUDA arrays | SYCL queue/kernel、USM buffers |
| 使用的设备管理接口 | `Context::Threads()`、CPU vector | `CUDACtx`/stream、CUDA runtime、HostDeviceVector | `DeviceOrd`→`DeviceManager::GetQueue`、USM |
| 外部内存 | page source + host cache/disk | 可用 host/device cache、ELLPACK source、异步预取 | 需检查具体插件支持；不能假设 CUDA ELLPACK cache 自动可用 |
| 格式/能力限制 | CPU hist 主要使用 GHist index | ELLPACK 是 GPU hist 关键表示 | 支持算法/输入格式按插件实现；不等价于 CUDA 格式 |

这三列对比的是当前实现路径，不是说数据格式在理论上绑定某个芯片。格式与后端的关系来自布局性能、内存访问和已有 kernel 实现；例如 ELLPACK 有清晰公共 page wrapper，但实现明显按 CUDA GPU histogram 访问模式设计。

### 7.1 新后端选择 ELLPACK 还是 histogram index

这不是由“设备是 GPU/NPU”单独决定的问题。应先确定 updater 如何访问量化数据，再选择或设计页面布局。两种格式在这里代表不同的取舍：

| 考虑项 | ELLPACK 倾向 | GHistIndexMatrix 倾向 |
|---|---|---|
| 行访问方式 | 每行使用固定 `row_stride`，地址计算简单、访问规律，适合规则的行/特征并行遍历 | 通过 `row_ptr` 找到每行实际索引范围，适合行长度差异很大、希望避免 padding 的数据 |
| 稀疏度 | 数据较密或最大行长接近平均行长时，固定步长浪费较少 | 高度稀疏、行长度变化大时，压缩行存储通常更节省空间 |
| 执行模型 | 设备能高效处理压缩 bitstream、固定 stride，且 kernel 适合规整访问时有优势 | 设备/算法更适合 CSR 遍历、按实际 nnz 分配工作，或要复用已有 hist index 流程时有优势 |
| 分箱访问 | 通常按 cuts 生成压缩符号，设备 accessor 解码 bin | 显式保留行指针与 bin index；可根据 dense/sparse 选择压缩宽度/列辅助结构 |
| 内存峰值 | 需估算 `n_rows * row_stride` 加压缩编码和 padding 的成本 | 需估算 row pointer、稀疏索引、临时排序/列矩阵等成本 |
| 外存/分批 | 固定行布局便于固定 stride 的 page 管理，但需处理各页 stride、拼接和缓存格式 | 可自然表达 variable-nnz 页，但要管理 row offset、base row id 和可能的列式辅助页 |

#### 7.1.1 设计时的实际步骤

1. **定义算法热路径。** GPU/NPU 是按行扫全部特征、按非零项扫、按 bin 聚合，还是先做 feature-centric 处理？页面应服务 kernel 的主要访存顺序，而不是只看名字。
2. **用真实稀疏度估算内存。** 对 ELLPACK，至少估算固定 stride 与缺失槽位带来的 padding；对 CSR-like index，估算 row pointer、bin 索引宽度及临时 buffer。不要只比较数据 payload 的元素位宽。
3. **根据设备执行模型评估规整度与负载均衡。** SIMD NPU 可能受益于规则 stride 和向量化，但也可能因高度不均匀的稀疏行造成严重 padding；SIMT GPU 也不必然总适合 ELLPACK。应基于硬件的 gather/scatter、压缩解码、local memory、DMA 和任务调度能力做 benchmark。
4. **检查是否真能复用现有类型。** CUDA `EllpackPage` 实现和 accessor 含 CUDA 专用存储/编译假设；common `GHistIndexMatrix` 是 CPU/common 实现并可能包含 `ColumnMatrix` 等主机侧辅助结构。SYCL 插件虽然也叫 `GHistIndexMatrix`，却是自己的 USM 类型和实现，并非把 common 版直接搬到设备上。
5. **复用语义，必要时另建物理格式。** 可以复用 `HistogramCuts`、missing/categorical 语义、`DMatrix::GetBatches<SparsePage>()` 输入契约和算法结果定义；若现有页面布局不适合设备，可新增后端私有索引页，再在插件/updater 中构建与缓存。
6. **把构建成本纳入比较。** 若 QuantileDMatrix 已提供一种页面，转换成新格式可能比直接从 `SparsePage` 建页多一次完整读写；反之，直接处理原始 CSR 可能需要每轮重复 bin search。应比较初始化时间、每轮计算时间、内存峰值和设备传输总量。

#### 7.1.2 建议的决策规则

- **优先试 ELLPACK 类格式**：当训练 kernel 反复按固定行 stride 读取 bins、设备可高效解码压缩索引、数据足够密或 padding 可接受，并且驻留内存可控时。
- **优先试 CSR/`GHistIndexMatrix` 类格式**：当数据非常稀疏、行长差异大、计算以实际非零项为主，或现有 CPU/common hist-index 页面和算法流程能较低成本复用时。注意 common CPU 类不一定适合直接放到设备端使用。
- **采用专用新格式**：当硬件需要 tile/block/slice 布局、分离索引与 values、分组压缩、显式 SIMD 对齐，或两种现有布局都导致高 padding/不规则访存时。

最终选择应通过代表性数据（密集、稀疏、长尾行长、不同特征数/`max_bin`）测量：预处理耗时、每轮 histogram 耗时、预测耗时、峰值 host/device 内存、外存预取效率和数值一致性。可先实现正确的基线格式，再根据 profiling 决定是否引入新格式，避免仅凭硬件标签预先选型。

---

## 8. 数据格式和后端的运行时互动

以 `gbtree` 的 histogram 训练为例：

```text
Learner/Booster
  └─ TreeUpdater 按当前算法请求页面
       ├─ CPU hist → DMatrix::GetBatches<GHistIndexMatrix>(ctx, BatchParam)
       │              └─ Simple/External DMatrix 从 CSR 生成或读取量化索引
       ├─ CUDA gpu_hist → DMatrix::GetBatches<EllpackPage>(ctx, BatchParam)
       │                   └─ 生成/读取 ELLPACK device page
       └─ SYCL updater → DMatrix::GetBatches<SparsePage>()
                          └─ 插件 kernel 转成 SYCL USM histogram index
```

关键结论：**`DMatrix` 决定提供哪种数据表示；updater 选择消费哪种表示；`Context` 和 `BatchParam` 参与构建/缓存决策；后端专用实现负责把页构造成该算法适用的内存布局。** 页面访问和 kernel 实现之间还要保持设备 ordinal、数据指针、cuts、缺失值 sentinel、类别编码和异步生命周期一致。

这一步不一定发生在磁盘加载时，也不一定是从 CPU `GHistIndexMatrix` 转换：SimpleDMatrix 可以从内存 CSR 按需构造页面；外存 DMatrix 可以从 CSR source 按需生成或读取格式专属 cache；Iterative/QuantileDMatrix 则在初始化时直接从 iterator batch 计算 cuts 和设备/CPU 格式。

预测一般消费 row page 或 proxy 输入，具体 predictor 也可在设备端构造辅助布局。Metric/objective 常消费 `MetaInfo` 而非直接读取所有特征页。不要把所有模块都简化为“拿 DMatrix 后拿一个 device pointer”。

---

## 9. 新后端适配工作

### 9.1 先决定复用还是新增页面格式

回答以下问题：

1. 新后端现有 updater 能否高效读取 `SparsePage` 或 common `GHistIndexMatrix`？
2. 是否需要后端专用量化索引/ELLPACK/CSR block format？它为哪种 kernel 访问模式优化？
3. 页是整矩阵常驻、分批驻留、外存缓存，还是由 kernel 从 host staging 按需取数？
4. 页面是否必须支持 dense/sparse、missing value、categorical feature、multi-target、base row id 和外存？

优先复用已有格式可以减少导入/序列化工作，但若内存访问模型差异大（例如 SIMD NPU 的分块布局），增加内部页面可能是合理的。后端专用格式宜隐藏在 DMatrix 的页面实现或插件数据类型中，不要把 vendor runtime 类型塞进公共 `data.h`。

### 9.2 若选择 ELLPACK：具体要定义/实现什么

先区分“复用 ELLPACK 的**逻辑布局**”和“复用当前 `EllpackPage` 类实现”。公共 `EllpackPage` 在 `src/data/ellpack_page.h` 中是 PImpl wrapper，但当前唯一完整 `EllpackPageImpl` 在 `src/data/ellpack_page.cuh/.cu`，内部含 CUDA 访问器、CUDA 压缩 buffer、CUDA allocator、stream 和 kernel。新后端不能只调用公共构造函数就自动获得兼容实现。

#### 方案 A：把 `EllpackPage` 扩展为多后端 page（适合希望所有算法共用页面语义）

若选择“新后端 plugin 自己提供 `EllpackPageImpl`”，**概念上可行，但不是只新增一个同名类就能工作**。当前 `EllpackPage` 的唯一 PImpl 类型是 `xgboost::EllpackPageImpl`，wrapper 的构造、析构、move 和访问方法也在具体实现编译单元中定义。构建必须保证目标库中只选中一套 `EllpackPageImpl` 和一套 `EllpackPage` wrapper 实现。

在新后端单独构建、`USE_CUDA=OFF` 的情形下，当前 `src/data/ellpack_page.cc` 会提供 CPU stub：它也定义 `xgboost::EllpackPageImpl`，并定义 `EllpackPage` 的构造、析构、Size/Cuts 等 wrapper 方法；这些方法多数直接报“未编译 CUDA”。若 plugin 再定义实现，会有重复定义/ODR 冲突，或者误链接到 stub。可行的构建接法是：

1. 让 `src/CMakeLists.txt` 在新后端构建时从核心 `CPU_SOURCES` 中排除 `src/data/ellpack_page.cc`；
2. 由 plugin 编译单元定义**完整**的 `xgboost::EllpackPageImpl` 和所有 `EllpackPage` wrapper 方法，而非只定义 PImpl 类；
3. 明确该目标不同时纳入 `src/data/ellpack_page.cu`。若同一构建还要支持 CUDA，则必须另做显式后端选择/多实现设计，不能把 CUDA 与新后端的同名实现一起链接；
4. 确保 `EllpackPage` 析构、move、构造和调用 `Impl()` 的代码在看到新 PImpl 完整定义的正确编译单元中生成，正确处理 `unique_ptr<incomplete type>`。

这条路线在“一个构建目标选择一个 ELLPACK 实现”时比重构通用 type-erased PImpl 更直接，但仍要求核心 CMake 负责排除 stub，并且 DMatrix 页面工厂能调用 plugin 提供的实现。**plugin 定义 PImpl 本身不会自动接入 `DMatrix::GetBatches<EllpackPage>()`。**

需要定义或扩展以下数据结构：

1. **页面元数据**：至少包括 `row_stride`、行数、`base_rowid`、dense/稀疏标志、bin symbol 数、missing/null sentinel、对应 `HistogramCuts`、特征类型信息和压缩格式/位宽。
2. **后端存储所有者**：保存新设备的压缩索引 buffer（以及外存双缓冲/host-cache 时需要的第二 buffer）；负责 allocation、释放、容量、异步读写和拷贝。不要把裸 vendor handle 放到公共 `data.h`。
3. **Host/device accessor**：kernel 可按 row/feature 得到 bin 的轻量 view；若 host 端需要检查或序列化，还需定义 host accessor。view 不拥有页面内存，必须明确 page/cache 的生命周期能覆盖设备任务完成时间。
4. **格式描述**：若新后端压缩表示不能由 CUDA `CompressedIterator` 解码，应定义后端专用编码/decoder，或设计可共享的格式说明和后端 accessor。明确版本、位序、padding 和 sentinel 编码。

需实现/接通的接口包括：

- `EllpackPage` 的 PImpl 后端实现及 `Size()`、`BaseRowId()`、`SetBaseRowId()`、`Cuts()` 等 wrapper 契约；当前 wrapper 方法定义在 `ellpack_page.cc` 或 `ellpack_page.cu`，新插件实现必须与所选 source set 配套；
- 页面初始化：从 `DMatrix`/`SparsePage`/adapter batch/Quantile 页面创建 cuts、计算 row stride 和 symbols，并生成压缩 bin buffer；
- `InitCompressedData`、`CreateHistIndices` 等价职责：内存分配、CSR→bin 映射、missing/categorical 处理、压缩编码；
- 页面访问：设备 accessor、host accessor、`Visit`/等价分发、`NumNonMissing`、页面间 `Copy`/拼接（若 Quantile/外存需要）；
- `DMatrix::GetEllpackBatches(ctx, param)` 对新 `DeviceOrd` 的实现和 `EllpackExists()` 缓存状态；当前 `SparsePageDMatrix::GetEllpackBatches` 在 CUDA 实现中有 `CHECK(ctx->IsCUDA())`，必须改成受控的后端分发或新增实现，不能直接假设它接受新设备；
- 矩阵具体路径：检查 `SimpleDMatrix`、`SparsePageDMatrix`、`IterativeDMatrix`、`ExtMemQuantileDMatrix` 的构造和 page factory。CPU stub 存在不代表 Quantile/外存对新后端自动可用；逐类选择实现新后端工厂、限制不支持，或提供明确 CPU fallback；
- 新后端对应的 page source/cache reader-writer，以及外存需要的 `Read/Write` 格式实现；
- 新 updater 的 histogram kernel 和 split/evaluation 代码，使其实际消费该 accessor。

当前 CUDA 相关参考点：`EllpackPageImpl` 的构造函数在 `src/data/ellpack_page.cuh` 声明；`InitCompressedData`、`CreateHistIndices`、`Copy` 和从 GHist 转换在 `src/data/ellpack_page.cu`；外存格式在 `src/data/ellpack_page_source.h`、`src/data/ellpack_page_raw_format.h/.cu`；consumer 在 `src/tree/updater_gpu_hist.cu` 请求 `GetBatches<EllpackPage>()`。CPU stub 和 wrapper 位于 `src/data/ellpack_page.cc`，新增后端需在 CMake 中处理其排除/替代关系。

#### 方案 B：保留公共 DMatrix，只增加新后端私有 ELLPACK page（适合插件隔离）

如果现有 public `EllpackPage` 的 PImpl/序列化/cache 路径难以抽象，可保留公共 DMatrix 输入页面，另定义例如 `BackendEllpackPage`：

- page/metadata/accessor/设备存储定义在后端模块；
- updater 从 `DMatrix::GetBatches<SparsePage>()` 或适配器批次构建该页；
- backend updater 自己持有页面 cache、page source 和外存转换逻辑；
- 不要声称该页受公共 `DMatrix::GetBatches<EllpackPage>()` 管理，除非确实扩展公共页面工厂/类型映射。

该方案避免把后端 runtime 依赖引入公共 page wrapper，但需要自行处理外存、缓存、跨组件复用和 C++ 对象生命周期。SYCL 插件从 `SparsePage` 构造 USM histogram index 就体现了“复用 DMatrix 输入契约、后端自有物理格式”的思路。

### 9.3 页面缓存/序列化接口清单

如果只做内存 ELLPACK，可先不实现磁盘格式，但要实现页面生命周期和 `DMatrix` cache reuse。要支持外存，还需逐项提供：

- **Cache identity**：格式名、参数、设备/内存位置、cuts、row stride 等会影响页面内容的参数要纳入 cache 校验；
- **Page source**：按 batch 创建/读取页面，支持 reset、并发预取上限、错误传播和及时释放；
- **Raw format**：`SparsePageFormat<Page>` 等价的 `Read/Write`，包括 cuts/metadata、压缩数据和格式版本；
- **host/device cache map**：哪页驻留 host、哪页驻留 device、如何复制/解压以及 reader/writer 同步；
- **Quantile/iterator 支持**：从单个 iterator batch 初始化页面、合并页、维护全局 `base_rowid`、处理空 batch。

若新格式只为新 updater 内部使用，可以先把这些职责留在后端插件里；若要与 `SparsePageDMatrix`/`QuantileDMatrix` 的公共 `PageExists`、`GetBatches<T>`、cache source 集成，就必须扩展这些共享路径。

### 9.4 数据导入和 `MetaInfo`

- 复用或实现 adapter：dense、CSR/CSC、columnar、array interface、外部 callback iterator。
- 正确识别设备指针归属和内存所有权；定义是否复制、是否零拷贝，以及生产方 stream/queue 同步。
- 维护 `num_row/num_col/nnz`，缺失值处理、特征名称/类型、类别字典、排序 group、weights、base margin 等元数据。
- 设备侧元信息输入需有明确 setter/import path；目前 CUDA 专有 `SetInfoFromCUDA` 不会自动支持新设备。
- 多批输入必须验证每批列数、类别字典、行边界及 meta info 累积正确。

### 9.5 页面工厂、缓存和迭代

- 实现 DMatrix 页面工厂所需行为，或者复用既有派生类的数据 source：按算法提供 `SparsePage`、`GHistIndexMatrix`、`EllpackPage` 或新页面。
- 对生成页面明确 `BatchParam` 中哪些字段影响结果，更新 `RegenGHist`/cache key/`PageExists` 一类逻辑，防止错误复用旧页面。
- 外存要实现 page read/write、格式版本、offset、预取队列上限、取消/异常清理、page immutability 和 iterator reset。
- 设备页需定义 host cache、device cache、压缩、异步上传及 page eviction 策略；不能无界缓存所有批次。
- 处理空数据、零行本地 worker、末尾短 batch、不同 row stride、不同 ordinal 和分布式 rank。

### 9.6 算法和格式一致性

若新增量化格式，至少保证：

- cut 与 bin index 使用相同的 feature offsets、max_bin 和类别语义；
- missing sentinel 不与合法 bin 冲突，dense/sparse 表示正确；
- 基于页面的梯度统计、split evaluation 和 prediction 对应同一行/特征顺序；
- page `base_rowid` 在分批、拼接和 external memory 中正确；
- 浮点精度、归约顺序、quantile sketch 和 determinism 行为可解释；
- updater/predictor 中的数据视图生命周期覆盖 kernel 执行完成时间。

### 9.7 序列化和可见接口

- 若格式需要落盘，设计 page raw format / stream 序列化、magic/version、portable scalar representation 和向后兼容策略。
- 内存临时页无需成为模型文件格式；DMatrix 数据缓存与 booster 模型持久化是不同事物。
- 公共 `DMatrix` API 应暴露稳定页面语义；后端 device pointer、queue、allocator 保持在后端实现内部。

### 9.8 测试矩阵

至少覆盖：

- dense/sparse、缺失值、重复索引、类别、空矩阵/空 batch；
- `SimpleDMatrix`、Quantile、外存、proxy/inplace 输入；
- 页面首次生成、缓存复用、参数变化后重建、cache reload；
- CPU/GPU 结果对齐、不同页面格式的行/特征映射；
- 多 device ordinal、主机与设备元信息、异步 copy 生命周期；
- 分布式 worker 的切分、空 worker、base row id 和全局列数同步；
- 内存峰值、预取上限、错误退出后的临时文件和设备资源回收。

---

## 10. 常见误解

1. **“DMatrix 就是 CSR。”** CSR `SparsePage` 是常见基础页，但训练可能使用 CSC、GHist index 或 ELLPACK。
2. **“每个 DMatrix 只有一种格式。”** SimpleDMatrix 可惰性生成并缓存多种派生页；Quantile/外存类型则可能只允许特定格式。
3. **“CUDA/SYCL 只是在同一个页面上换 kernel。”** 当前 CUDA hist 使用 ELLPACK；SYCL hist 插件从 SparsePage 构造自己的 USM histogram index；CPU hist 用 common GHist index。
4. **“有公共 `DMatrix` 接口就代表格式已被所有后端实现。”** 接口规定页面工厂契约；实际可用性和 fallback 由具体 DMatrix 实现及后端编译路径决定。
5. **“DMatrix 持有所有标签和特征的一块统一设备内存。”** 特征按页面/缓存组织，标签等单独在 `MetaInfo`；它们可有不同驻留和生命周期。
6. **“外存就是少读几页。”** 外存还需要控制 cache、异步预取、并发在用页面数量、磁盘格式和迭代器重置。

---

## 11. 总结

`DMatrix` 是 XGBoost 数据层的统一数据集和批次访问契约，不是某一种物理布局。`MetaInfo` 承载标签等辅助数据；`SparsePage` 是常见 CSR 基础表示；CSC/sorted CSC 服务列访问；`GHistIndexMatrix` 和 `EllpackPage` 是 histogram 算法的量化表示；外部内存 page source 则控制批次、缓存和预取。

CPU、CUDA、SYCL 共用公共 DMatrix 概念，但页面构造和算法消费格式不同。新增后端时，先决定复用何种页面，再补齐输入适配、页面构造/缓存、设备存储、算法消费、序列化和分批生命周期；只有数据格式、元信息与 updater/predictor 的行列语义保持一致，设备算法才会得到正确结果。
