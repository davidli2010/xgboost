# XGBoost 后端设备管理与适配分析

本文从代码实现角度说明 XGBoost 如何表示、选择和使用 CPU/CUDA/SYCL 设备，数据和资源如何与设备配合，以及新增后端时需要提供哪些能力。这里的“设备管理”不仅指枚举设备，还包括运行时上下文、队列/stream、内存、数据导入、算法分发、能力检测和构建选择。

主要源码入口：

- 设备类型与运行上下文：`include/xgboost/context.h`、`src/context.cc`、`src/context.cu`
- CUDA runtime 封装：`src/common/cuda_rt_utils.h/.cc`、`src/common/cuda_stream.h`、`src/common/cuda_context.cuh`
- SYCL 设备与队列：`plugin/sycl/device_manager.h/.cc`、`plugin/sycl/device_properties.h`、`plugin/sycl/context_helper.cc`
- 数据存储：`include/xgboost/host_device_vector.h`、三份 HostDeviceVector 实现、`include/xgboost/linalg.h`
- 数据输入：`include/xgboost/data.h`、`include/xgboost/c_api.h`、`src/data/`
- 构建选择：根目录 `CMakeLists.txt`、`src/CMakeLists.txt`、`plugin/CMakeLists.txt`
- 资源与全局选项：`include/xgboost/global_config.h`、`src/common/resource.cuh`、`src/common/cuda_pinned_allocator.h`

> `HostDeviceVector` 的内部状态机和 CPU/CUDA/SYCL 三份实现另有逐项说明，见[HostDeviceVector 源码分析与后端适配指南](xgboost-host-device-vector.md)。本文聚焦更广的设备管理架构。

---

## 1. 总体模型：设备管理由多层共同完成

```text
用户配置 device=...
       │
       ▼
Context / DeviceOrd  ── 解析设备名称、类型和 ordinal
       │
       ├── CUDA：CUDA runtime、CUDAContext、stream/event、设备属性
       └── SYCL：DeviceManager、SYCL device、queue、device properties
       │
       ├── HostDeviceVector / Tensor / Span ── 数据驻留与访问同步
       ├── DMatrix / adapters / pages ─────── 输入数据和算法布局
       └── Dispatch / updater / predictor ─── 选择有实现的计算路径
                                               │
                                               ▼
                                   内存分配、kernel、归约和输出
```

要点：

1. `Context` 不等于完整设备运行时。它保存设备选择及线程/随机数等运行参数，并给调用点提供设备分发；实际 CUDA stream、SYCL queue、内存分配和数据传输由其他组件完成。
2. `DeviceOrd` 能表示一个设备，不代表所有功能都已有该设备实现。特定功能可能选择专用 kernel、回退 CPU，或直接报告不支持。
3. 数据管理也不是设备枚举。`HostDeviceVector` 管理单个数组的主机/设备副本；`DMatrix` 组织输入数据和批次；两者都使用设备标识，但层次和职责不同。
4. 当前只有部分能力有公共语义抽象（设备标识、算法分发、主机/设备向量访问）；**没有统一的跨后端 queue/stream、event、设备属性或 allocator 抽象**。CUDA 和 SYCL 的大部分具体设施由各自算法代码直接使用。CPU 构建则提供无加速设备的 fallback 实现。

这意味着 XGBoost 采用的是“**公共控制面 + 后端专用执行面**”：公共层知道选了哪个设备并能在有实现的调用点分发；真正提交 kernel、管理异步依赖、查询架构属性和选择设备级算法，通常由 CUDA/SYCL 专用代码完成。

---

## 2. 设备需要为 XGBoost 提供哪些能力

新设备后端需要提供的并非单一“启动 kernel”能力。应按算法实际需求评估下表各项，可在首个版本中明确哪些能力支持、哪些回退 CPU、哪些不支持。

| 能力 | XGBoost 使用场景 | 现有实现体现 |
|---|---|---|
| 设备枚举、稳定标识和 ordinal | 解析 `device`，选择一张设备；分布式 worker 绑定设备 | CUDA 查询可见 GPU 数；SYCL 枚举 `sycl::device` 并建立 CPU/GPU index 映射 |
| 设备选择和当前执行上下文 | 在正确设备上分配内存、提交 kernel、访问 runtime | CUDA `cudaSetDevice`；SYCL 通过设备到 queue 的映射，不依赖相同的 current-device 模型 |
| 设备内存分配、释放、扩容 | 梯度、预测、树节点、数据页和临时缓冲区 | CUDA `DeviceUVector`、virtual memory/pinned allocator；SYCL USM vector |
| 主机/设备复制与可见性 | 导入主机数据、读取设备输入、取回结果 | CUDA memcpy/stream；SYCL queue memcpy；`HostDeviceVector` 维护副本状态 |
| stream/queue、事件和同步 | kernel 排序、拷贝依赖、异步执行和生命周期管理 | CUDA stream/event；SYCL `queue`/`event` 和 wait/dependency |
| 外部设备数组互操作 | 从 Python/C API、CUDA Array Interface 或代理 DMatrix 接收数据 | 当前 C API 有 CUDA array/columnar 接口；新设备需定义协议及同步语义 |
| 设备 kernel 执行与编译模型 | 训练、预测、objective、metric、数据变换 | CUDA `.cu`/NVCC；SYCL `-fsycl` kernel；各算法需有对应实现或回退 |
| 并行基元 | histogram、扫描、归约、原子更新、分区和排序 | CUDA 原子/warp/CUB/Thrust；SYCL atomic_ref/sub-group/group 算法 |
| 设备属性查询 | 选择 block/work-group、算法策略、FP64 路径、内存策略 | CUDA SM/显存/内存池等查询；SYCL compute units/sub-group/global memory/fp64 查询 |
| 错误报告和资源回收 | 运行时 API 失败、kernel 异步错误、析构时释放 | CUDA safe_cuda；SYCL queue wait/wait_and_throw；RAII 管理资源 |
| 分布式设备协同（如需） | worker 间训练统计或数据同步 | collective 与 CUDA/NCCL 等存在构建约束；设备 collective 是额外能力，不可由设备管理抽象自动获得 |

新后端可以没有某些 GPU 专属能力（如硬件原子、统一地址空间或异步内存池），但必须给依赖它们的算法选择可行替代实现或明确不支持行为。

---

## 3. 核心设备数据结构和接口

### 3.1 `DeviceSym`

定义于 `include/xgboost/context.h`。将设备选择暴露为用户参数字符串：

- `cpu`
- `cuda`（可带 ordinal）
- `sycl`、`sycl:cpu`、`sycl:gpu`（可带 ordinal）

它是配置层符号，不包含 runtime handle，也不负责检测设备。

### 3.2 `DeviceOrd`

定义于 `include/xgboost/context.h` 第 40 行附近，紧凑表示设备类型和序号：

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

CPU ordinal 为 `-1`，无效值为 `-2`，结构被静态断言限制为 32 位。`CPU()`、`CUDA(ordinal)`、`SyclDefault()`、`SyclCPU()`、`SyclGPU()` 建立实例；`IsCPU/IsCUDA/IsSycl*` 查询类型；`Name()` 转回配置字符串；相等比较同时比较 type 和 ordinal。

**适配意义：**如果新后端要作为 XGBoost 通用 `device` 配置出现，需要新增设备类型和查询/构造方法，并同步更新名称转换、参数解析和使用该 enum 的设备分发。若设备只在插件内部创建和调度，可以不加入 `DeviceOrd`，但核心共享设施也不能按统一设备 ordinal 管理它。

### 3.3 `Context`

`Context` 继承 `XGBoostParameter<Context>`，定义于 `context.h`。设备相关成员/接口：

- 私有 `device` 字符串和 `device_` 解析值；
- `Device()`、`Ordinal()`、`DeviceName()`；
- `IsCPU()`、`IsCUDA()`、`IsSycl*()`；
- `DeviceFP64()`：返回支持 FP64 的执行设备路径；SYCL 通过插件 helper 检查，不支持时回 CPU；
- `CUDACtx()`：惰性取得 CUDA allocator/stream 上下文；非 CUDA 构建实现会报 GPU 支持错误；
- `MakeCUDA()`、`MakeCPU()`：由当前 context 复制并切换设备；
- `DispatchDevice(cpu, cuda)`：CPU/CUDA 分发，SYCL 若未提供专用路径会告警并回 CPU；
- `DispatchDevice(cpu, cuda, sycl)`：有三种实现时显式选择 SYCL 路径。

此外 `Context` 还管理 `nthread`、随机种子、每轮播种选项、参数校验等运行配置。设备类别和其他运行参数放在同一上下文中，供 objective、booster、updater、predictor、DMatrix 等调用共享。

#### `Context` 如何把后端能力交给算法代码

`Context` **不是一个运行时多态的“万能设备对象”**：它不会在内部保存一份抽象 queue，然后按 `DeviceOrd` 返回 CUDA 或 SYCL 的同一种 queue 类型。当前代码采用两种不同的后端接入方式：

1. **CUDA：公共 Context 暴露一个明确标为 CUDA 的入口。** `context.h` 前置声明 `CUDAContext`，并提供 `Context::CUDACtx()`。在 CUDA 构建中，`src/context.cu` 实现该方法，第一次调用时惰性创建 `CUDAContext`；该对象提供 CUDA allocator policy 和 `curt::StreamRef`。CUDA 算法代码在 CUDA 编译单元中通过 `ctx->CUDACtx()->Stream()` 或 `CTP()` 取得 stream/Thrust policy。非 CUDA 构建中的同名方法只用于满足链接/API 结构，并会报 GPU 不可用。
2. **SYCL：Context 不暴露 queue；它传递设备标识。** 算法实现拿到 `Context const*` 后调用 `ctx->Device()`，再传给 `DeviceManager::GetQueue(DeviceOrd)`；设备管理器查找/创建与设备对应的 `sycl::queue`。如 `plugin/sycl/tree/updater_quantile_hist.cc::Configure` 先保存 queue，SYCL predictor 则按需取得 queue 并查询 `DeviceProperties`。
3. **CPU：不需要设备执行上下文。** 算法直接走 CPU 实现；如果查询 CUDA-only stub，会明确触发 GPU support error，而不是返回伪造的 stream。

因此“统一 Context 运行时传递”的作用是**把同一个设备选择和运行配置送到子模块**；后端能力的取得由对应后端的代码路径完成。CUDA 专用代码知道 `CUDACtx` 类型，SYCL 专用代码知道 `DeviceManager` 和原生 queue 类型。`Context` 的公共接口本身只提供有限的统一分发：调用点通过 `DispatchDevice(cpu,cuda)` 或 `DispatchDevice(cpu,cuda,sycl)` 传入已编译的实现分支。它不是插件发现器，也不会仅凭运行时 device 字符串装载后端实现。

这个设计的直接结果是：一个算法调用点要支持 SYCL，必须被 SYCL 编译的实现提供 SYCL lambda/专用路径，或者由 SYCL 插件实现并注册/接入；CUDA 算法则通常在 `.cu` 代码里直接用 `CUDACtx`。如果某功能只有两路 CPU/CUDA 分发，SYCL 设备可能回退 CPU；如果 CUDA 专用代码直接调用 `CUDACtx()`、CUDA runtime 或 Thrust/CUB，新的非 CUDA 后端不能通过重载 `Context` 自动复用它。

### 3.4 全局设备配置

`include/xgboost/global_config.h` 的 `GlobalConfiguration` 包括 verbosity、RMM、CUDA async pool 和线程数。需要辨清其后端范围：

- `use_rmm` / `use_cuda_async_pool` 是当前 CUDA 内存分配策略，不会自动成为 SYCL 或其他后端的内存池开关。
- CMake 对 `PLUGIN_RMM` 强制要求 `USE_CUDA`；CUDA async pool 也由 CUDA runtime 能力检查。
- 新后端如需全局分配器策略，应增加有明确语义的后端配置或抽象配置，而不是复用名称中明确写明 CUDA 的开关。

### 3.5 CUDA 的 runtime/context/stream 接口

`src/common/cuda_rt_utils.h/.cc` 将 CUDA runtime 能力集中封装于 `xgboost::curt`，包括：

- `AllVisibleGPUs()`、`CurrentDevice()`、`SetDevice()`；
- 总显存、NUMA id、SM 数、设备 UUID；
- pageable memory、ATS、memory pool 能力检测；
- runtime/driver 版本；
- `MemcpyAsync(...)`。

非 CUDA 编译分支提供 fallback：设备数为 0，当前设备为 `-1`，能力查询返回 false，要求 GPU 的调用通过 `AssertGPUSupport()` 报错。这使一些公共代码可在 CPU 构建中链接，但不代表 CPU fallback 可执行 CUDA 操作。

`src/common/cuda_stream.h` 定义 CUDA `Event`、`StreamRef` 和 `Stream`：

- `StreamRef` 包装非拥有的 `cudaStream_t`，提供事件等待和 stream 同步；
- `Event` 管理 `cudaEvent_t` 并可记录/同步；
- `DefaultStream()` 返回 per-thread default stream；
- 非 CUDA 分支提供占位 `StreamRef`，默认 stream 请求触发 GPU support error。

`src/common/cuda_context.cuh` 的 `CUDAContext` 持有 allocator，并提供基于默认 stream 的 Thrust execution policy (`CTP()`/`TP()`)。它由 `Context::CUDACtx()` 延迟创建，避免仅加载 XGBoost 时初始化 CUDA。

### 3.6 SYCL 的 `DeviceManager` 和设备属性

SYCL 插件不复用 CUDA runtime 封装，而由 `plugin/sycl/device_manager.h/.cc` 管理设备和 queue：

- `DeviceManager::GetDevicesRegister()` 枚举 `sycl::device::get_devices()`，为每个设备建立 queue；
- `DeviceRegister` 保存所有 queue、device 到索引映射，以及 CPU/GPU 设备索引列表；
- `GetQueue(DeviceOrd)` 按默认设备、SYCL CPU/GPU 类型和 ordinal 返回 queue；分布式场景会基于 rank 选择设备；
- 注册表为静态对象，初始化用 mutex 保护。

`plugin/sycl/device_properties.h` 提取算法调度需要的属性：GPU 类型、USM host allocation 支持、compute unit 数、最大 work-group 大小、sub-group 大小、global cache/L2 大小，以及部分 Intel GPU 架构相关 SRAM 信息。`context_helper.cc` 用 queue 查询 fp64 aspect，实现 `Context::DeviceFP64()` 的 SYCL 分支。

SYCL queue 是 kernel/拷贝执行上下文；`DeviceOrd` 只是用户选择的轻量标识。二者由 `DeviceManager` 关联，不把 `sycl::queue` 塞入公共 `Context` 头文件。

### 3.7 哪些能力有公共抽象，哪些是后端私有

这里的“公共”是指普通 XGBoost 算法/容器可以通过稳定接口表达需求，不代表接口完全不含现有后端历史。判断边界时，重点看调用方是否只需要抽象语义，还是必须拿到 CUDA/SYCL runtime 类型。

| 能力 | 当前公共抽象 | 后端专用部分 | 代码现状/含义 |
|---|---|---|---|
| 设备身份 | `DeviceOrd`、`Context::Device()`、`IsCPU/IsCUDA/IsSycl` | CUDA runtime ordinal 验证、SYCL device 枚举和索引映射 | 公共层能描述设备类别；真实 runtime 设备由后端解析 |
| 算法分发 | `Context::DispatchDevice(cpu,cuda)` / 三路重载 | 具体 lambda、kernel 和设备编译单元 | 有统一分发语义，但并非所有函数都通过它，也不保证每个后端有分支 |
| 数据驻留/副本访问 | `HostDeviceVector`、`DevicePointer/Span`、Tensor/Span | `DeviceUVector`、USM、分配和拷贝 API | 容器访问接口公共，具体分配/同步后端化 |
| 异步执行上下文 | **无通用队列/stream 接口**；`Context::CUDACtx()` 是 CUDA 专用 | `CUDAContext::Stream/CTP/TP`；SYCL `DeviceManager::GetQueue` | CUDA 算法取 `CUDACtx()`；SYCL 算法取自己的 queue |
| event / dependency | **无公共 event 抽象** | `curt::Event`、`StreamRef::Wait`；SYCL event、`handler.depends_on` | 每个后端在算法内部建立依赖和等待 |
| allocator / 临时资源 | 有限的 `ResourceHandler`/数据容器概念，但不提供跨后端通用 allocator policy | CUDA caching allocator、Thrust policy、RMM、CUDA virtual memory/pinned pool；SYCL USMVector/自有缓冲区 | 算法直接使用后端资源类型时，调用点也属于后端专用代码 |
| 设备属性 | `Context::DeviceFP64()` 是窄范围公共能力查询 | CUDA `curt` 查询和 `DeviceProperties`；SYCL `device.get_info/aspect` | work-group、SM、cache、内存池等属性未统一成通用 property 接口 |
| 并行算法 | 高层 updater/predictor/线性代数接口 | Thrust/CUB、CUDA atomics/shuffle；SYCL group 算法/atomic_ref | 同一算法目标可以相同，执行原语与实现通常不同 |
| 外部设备数据协议 | C API 有通用主机数据 API 和少量设备 API | CUDA Array Interface、CUDA columnar 导入；SYCL USM/adapter 实现 | 不存在可自动识别任意设备指针的统一协议 |

一个实用判断规则：如果代码需要 `cudaStream_t`、`thrust::cuda::par`、`cudaMemcpyAsync`、`sycl::queue`、`sycl::nd_item` 或 `sycl::device`，它已经进入后端专用层；如果代码只操作 `DeviceOrd`、`HostDeviceVector`、`TensorView` 或调用设备分发接口，它较接近公共层，但仍需检查类型是否能被新编译器编译。

### 3.8 数据/资源设施与设备管理的交界

- `HostDeviceVector<T>`：为数组提供主机/设备存储、访问状态和拷贝同步。CPU/CUDA/SYCL 有不同实现；它抽象的是向量访问，不暴露通用执行队列。
- CUDA `dh::DeviceUVector<T>`：定义在 `src/common/device_vector.cuh`，是 CUDA 后端的底层设备缓冲区，负责 device allocation、容量/大小管理、扩容时保留旧数据以及按 stream 初始化。它既被 `src/common/host_device_vector.cu` 用作 `HostDeviceVector` 的设备副本，也被 CUDA 算法直接用于临时数组/工作区，例如 `src/common/algorithm.cuh`、`src/common/device_compression.cu`、`src/tree/gpu_hist/`。同文件还有 `CachingDeviceUVector`，使用缓存 allocator。它不是公共 XGBoost API。
- SYCL `USMVector<T, memory_type>`：定义在 `plugin/sycl/data.h`，以 `sycl::malloc_shared` 或 `sycl::malloc_device` 分配 USM；通过 queue 进行拷贝、fill 和扩容。它被 `plugin/sycl/common/host_device_vector.cc` 用作 `HostDeviceVector` 的设备存储，也被 SYCL histogram、row partition、gradient index、predictor 等实现直接用于算法数组和临时缓冲区。它同样是 SYCL 插件内部类型，不是公共 XGBoost API。
- 两者的关系不是“后端设备向量只供 HostDeviceVector 使用”。`HostDeviceVector` 是较高层、跨调用方统一的主机/设备数据容器；后端算法若需要设备临时工作区，常直接使用本后端的低层容器。
- `linalg::Tensor` / `TensorView`：在 `DeviceOrd` 上提供张量和非 owning 视图；底层存储常为 HostDeviceVector。
- `DMatrix` / `MetaInfo`：组织数据集、元信息和批次页面。`GetBatches<T>(ctx, param)` 把设备和算法需要传给矩阵实现；并非所有页面都使用 HostDeviceVector。
- CUDA `common::ResourceHandler` 派生资源：包括 `CudaMallocResource`、grow-only virtual memory、pinned host memory 等；其类型标识也参与外存/cache 策略。
- SYCL USM：在 SYCL `HostDeviceVector` 和数据结构中通过 USM vector 与 queue 管理；没有把 CUDA pinned pool 直接套用过来。

#### 哪些能力统一，哪些没有统一

| 层级 | 现有统一能力 | 后端专用能力 |
|---|---|---|
| 用户/算法常用的数据访问 | `HostDeviceVector<T>` 的 host/device pointer、span、状态查询、copy/resize/fill/extend | 它的设备副本由 CUDA `DeviceUVector` 或 SYCL `USMVector` 实现 |
| 非 owning 视图 | `common::Span<T>`、`TensorView<T,D>` 描述指针/shape/device | 视图本身不分配内存，不负责选 allocator、同步队列或初始化数据 |
| 设备临时容器 | **没有公共 `DeviceVector<T>`/通用 allocator 接口** | CUDA 算法直接用 `DeviceUVector`/`CachingDeviceUVector`；SYCL 算法直接用 `USMVector`，按需要选择 shared 或 device memory |
| 调度上下文 | `DeviceOrd`/`Context` 传递设备选择；部分调用点通过 `DispatchDevice` 统一分支 | CUDA stream/Thrust policy 和 SYCL queue/USM 类型仍由后端实现管理 |

因此，新增后端至少要提供一种可用的设备内存容器/分配设施。若只需要让公共模型数组驻留设备，可先为 `HostDeviceVector` 接入该设施；若算法要维护异步临时工作区，还需后端专用 vector/allocator/workspace。只有各后端的尺寸、初始化、扩容保留、异步和内存类型语义确实能统一时，才值得增加公共设备向量抽象；否则用公共 `HostDeviceVector` 管理跨模块数据，用后端私有 buffer 管理 kernel 工作区，边界更清楚。

---

## 4. 设备选择从配置到算法的运行路径

### 4.1 配置解析

`Context::UpdateAllowUnknown()` 更新参数后调用 `SetDeviceOrdinal()`；`src/context.cc::MakeDeviceOrd()` 解析 `device` 字符串：

1. `gpu` 作为 `cuda` 别名处理；SYCL 字符串按 `sycl[:cpu|:gpu][:ordinal]` 解析。
2. CPU、CUDA、SYCL 分别转成对应 `DeviceOrd`。
3. CUDA 分支调用 `CUDAOrdinal()` 检查可见 GPU；无 GPU 时可将 CUDA 设备回退 CPU；ordinal 越界根据 `fail_on_invalid_gpu_id` 报错或 wrap-around。
4. SYCL `DeviceOrd` 由 `DeviceManager` 后续映射到实际 SYCL device/queue。

`gpu_id` 已移除，传入会报错；新后端若增加参数，需要同时更新解析、错误信息、配置序列化和兼容性策略。

### 4.2 运行时执行

配置阶段仅确定设备标识；实际需要资源时才会取得 runtime 上下文：

- CUDA kernel/拷贝路径调用 `SetDevice`，使用 `Context::CUDACtx()` 的 allocator/policy/stream。
- SYCL 路径把 `DeviceOrd` 交给 `DeviceManager::GetQueue()`，再经 queue submit kernel、copy 或 fill。
- `HostDeviceVector` 在访问器处按状态准备主机/设备副本。
- `DMatrix` 根据算法请求所需数据表示；CUDA 输入可由 CUDA array interface 直接适配，SYCL 输入由对应 SYCL 数据适配路径处理。
- 算法调用点决定设备实现：`Context::DispatchDevice` 或后端工厂选择；如无后端分支，不会因 `device` 字符串正确就自动生成设备 kernel。

### 4.3 统一接口与后端接口在算法中的实际使用

当前的统一接口负责“选设备”和“表达数据在哪”；`Context` 将选择传给组件，但 stream/queue 的取得方式依后端而异；执行层通常由算法的后端实现直接使用各自 API。以下例子说明实际边界。

#### CUDA：核心算法直接消费 `CUDAContext`

- **Histogram 建树**：`src/tree/updater_gpu_hist.cu` 中的 `GPUGlobalApproxMaker::Update` 通过 `ctx_->CUDACtx()` 取得 `CUDAContext`，随后用 `CTP()` 创建 Thrust 变换/算法执行策略；`src/tree/gpu_hist/*.cu/.cuh` 进一步直接用 stream 启动 kernel、拷贝或同步。这里没有一个通用 `ExecutionQueue` 接口代替 Thrust/CUDA。
- **预测**：`src/predictor/gpu_predictor.cu` 的 `PredictFromLeafIds` 取 `ctx_->CUDACtx()->Stream()`，并用 `dh::LaunchN` 在 CUDA stream 上执行设备遍历/叶值累加。
- **数据和页面**：`src/data/ellpack_page.cu`、`src/data/data.cu` 等使用 `CUDACtx()->Stream()`、`CTP()`、`cudaMemcpyAsync` 和设备 kernel 构造/转换页面与元信息。
- **分布式 collective**：`src/collective/coll.cu` 将 `Context` CUDA stream 与 NCCL communicator stream 协调。这是 CUDA/NCCL 专用集成，不是 `Context` 的通用 collective-stream 抽象。
- **设备属性**：CUDA helper 直接调用 `cudaDeviceGetAttribute` 等 runtime API；算法可根据 SM 数、内存池支持、pageable memory/ATS 等选择 CUDA 专属策略。

#### SYCL：插件算法直接取得 queue 并查询设备

- **Histogram updater**：`plugin/sycl/tree/updater_quantile_hist.cc::Configure` 通过 `DeviceManager::GetQueue(ctx_->Device())` 取得 queue，并直接检查 `sycl::aspect::fp64` 决定 histogram 精度。
- **split evaluation**：`plugin/sycl/tree/hist_updater.cc` 通过 `queue.submit`、`nd_range`、`nd_item`、sub-group、`inclusive_scan_over_group` 和 `reduce_over_group` 实现候选切分计算。
- **Histogram 建立**：`plugin/sycl/common/hist_util.cc` 接收 queue，使用 queue 的 fill/copy/submit；work-group barrier、SYCL atomic 等由 kernel 本身表达。
- **预测**：`plugin/sycl/predictor/predictor.cc` 按 `Context::Device()` 取 queue，首次或设备变化时构造 `DeviceProperties`，据此配置 SYCL 实现；对未实现的 weighted batch/in-place/leaf prediction 明确回退 CPU。
- **通用线性代数**：核心 `src/common/linalg_op.h` 提供 dispatch 入口，但 SYCL kernel 位于 `plugin/sycl/common/linalg_op.h`，实现内部再次通过 `DeviceManager` 取 queue 并提交 SYCL kernel。

这些例子说明：公共接缝不是“从 Context 取通用 queue”，而是设备标识/参数、少量函数分发和数据容器。CUDA 专用调用链从 `CUDACtx()` 取 CUDAContext；SYCL 专用调用链从 `DeviceOrd` 经 `DeviceManager` 取 SYCL queue。拿到后端资源之后，updater、predictor、页面和计算内核直接使用本后端的 stream/queue、事件、算法库和设备属性。

### 4.4 设备信息对算法的影响

设备属性用于策略选择而不只是日志：例如 CUDA 用 SM 数、显存和内存能力配置 block/cache/allocator；SYCL updater 会根据 subgroup/work-group 和 fp64 能力选取路径或精度。当前这些属性多数由后端实现直接查询并传给算法调度器，而不是由一个公共统一 `DeviceProperties` 接口提供。若新设备对原子、FP64、共享/local memory、group size 等能力不同，应通过新后端属性对象或有明确语义的 capability interface 让算法显式选择可行策略。

---

## 5. 三种执行配置的对比

“CPU、CUDA、SYCL 三种实现”不是三份等价且都负责所有层面的设备管理代码。CPU 是无 accelerator 的 fallback；CUDA 有核心 runtime/资源集成；SYCL 的运行时主要放在插件目录并由 queue 管理。具体算法实现分布也有差异，但下表只比较设备管理相关层次。

| 维度 | CPU 构建/路径 | CUDA 构建/路径 | SYCL 构建/路径 |
|---|---|---|---|
| 设备标识 | `DeviceOrd::CPU()` | `DeviceOrd::CUDA(ordinal)` | `SyclDefault/SyclCPU/SyclGPU` |
| 枚举/验证 | 不枚举加速设备 | CUDA runtime 查询 visible GPU | SYCL device enumeration + 插件索引表 |
| runtime handle | 无 | lazily-created `CUDAContext` | `DeviceManager` 返回 queue |
| 当前设备语义 | host thread | CUDA current device / ordinal | queue 与 device 显式关联 |
| stream/queue | 无 | CUDA stream/event，默认 per-thread stream | SYCL queue/event |
| 向量设备存储 | 只有 `std::vector` | `DeviceUVector` + 主机向量 | USM vector + 主机向量 |
| 设备数据传输 | 不支持，device ptr 空 | CUDA memcpy，部分异步 | queue memcpy，当前向量实现显式 wait |
| 能力查询 | GPU 能力为 false/报错 | curt CUDA runtime 查询 | SYCL device info/aspect |
| 外部设备数组 | 主机输入 | CUDA Array/columnar interface | SYCL plugin adapters/USM paths |
| 计算 dispatch | CPU implementation | CUDA 专用分支/kernel | 有专用 SYCL 分支的功能执行 SYCL，否则部分回退 CPU |
| 构建开关/工具链 | 普通 C++ | `USE_CUDA`、CUDA Toolkit/NVCC | `PLUGIN_SYCL`、`icpx -fsycl` |
| 内存池/分配配置 | host allocator | CUDA allocator、RMM/async pool 等 | SYCL USM/queue allocator；CUDA 开关不控制它 |

CPU fallback 并不与 CUDA/SYCL 功能完全对称：例如 `Context` 中有 SYCL 类型，但两路 `DispatchDevice` 对 SYCL 会回退 CPU；只有三路重载且调用点提供 SYCL lambda 才会进入专用实现。

---

## 6. 构建选择和支持范围

### 6.1 构建时决定有哪些实现

- 根 `CMakeLists.txt` 中 `USE_CUDA` 启用 CUDA 语言、检查 CUDA Toolkit（当前要求 CUDA 12.9+），`src/CMakeLists.txt` 把 `src/**/*.cu` 加到核心对象库。
- `PLUGIN_SYCL` 启用 `plugin/CMakeLists.txt` 的 SYCL OBJECT library；SYCL `.cc` 和被专门加入的部分 objective 源由 `icpx -fsycl` 编译，再将对象链接进 XGBoost 主库。
- `HostDeviceVector` 的 CPU dummy 实现受宏保护；CUDA/SYCL 构建分别编入各自实现。当前构建结构不应假设 CUDA 与 SYCL 双后端组合受支持；若要支持，应先解决编译器冲突、设备 dispatch、实现符号唯一性及双 runtime 链接验证。

### 6.2 运行时可选择不等于每个功能都支持

设备配置是运行时模型参数，但构建时必须编入对应后端。即使 `DeviceOrd` 能表达设备：

- 某个 `Context` 两路分支可能回退 CPU；
- 某个 metric/objective/data transformation 可能没有新设备 kernel；
- 不支持的内存输入协议可能需要复制到 host；
- 特定特征（如 fp64）可能回退到 CPU 或降低精度；
- 设备资源或硬件特性可能限制某些外存路径。

报告/测试应分别验证设备“可被识别”“有资源可用”“具体算法实现可执行”三个层次。

---

## 7. 适配新后端的完整工作

### 7.1 先定义设备契约

先写清楚：

- 设备类型、ordinal 的含义和稳定性；
- 自动选择规则、无效 ordinal 的行为、无设备时的回退策略；
- 同一进程是否支持多设备，分布式 rank 如何映射设备；
- 是否需要加入 `DeviceOrd`，还是仅在插件内部管理；
- 后端运行时初始化何时发生，是否必须延迟初始化。

### 7.2 决定哪些能力做成公共接口，哪些留在后端实现

不要为了“看起来统一”就把所有 API 统统塞进公共 `Context`。应根据多个后端是否共享**稳定语义**来分层：

1. **适合公共层的稳定语义**：设备 identity/ordinal、设备类型判断、CPU/设备函数分发、数据容器的 host/device 访问、统一的“设备是否支持某项算法能力”查询。这类接口应描述需求，不暴露某个 vendor 的 runtime 类型。
2. **适合后端私有的执行机制**：CUDA stream、SYCL queue、event 类型、内存池句柄、kernel launch 参数、CUB/Thrust policy、sub-group/work-group 对象。这些对象的生命周期、同步模型和类型系统不同，不应强制伪装成同一对象。
3. **可选的窄型公共执行抽象**：若多个后端确实需要在多个模块传递同一语义，可设计类似 `DeviceExecutor`/`DeviceQueue` 的接口，只暴露必要能力，例如 submit/copy/fill/event dependency；后端对象通过 pimpl 或 type-erasure 隐藏原生 handle。先由真实调用场景驱动，避免过度抽象。
4. **属性查询优先用 capability，而非硬件同名字段**：算法关心“是否支持 FP64/atomic type/USM host access”时可用 capability；调度器若需要具体 subgroup 大小或共享内存容量，则应保留后端属性对象。不要假定不同架构中同名属性含义、单位或保证一致。
5. **异步语义必须进入契约**：如果抽象接口支持异步 copy/kernel，就必须定义操作依赖、完成事件、异常传播及缓冲区生命周期。若公共层只提供同步接口，则明确同步成本，不能在后端内部悄悄返回尚未完成的结果。

基于当前代码，新后端的最小风险路径通常是：复用 `DeviceOrd`/`Context` 传递设备选择，复用数据容器等公共层，在后端专用模块实现 runtime context/queue、属性对象及算法；调用点通过后端工厂或显式分发进入该实现。只有多个后端和多个核心模块确实需要相同的执行操作时，再把最小稳定语义上提为公共接口。无需也不应假定仅扩展 `Context` 一个类就能把新后端的 queue 自动传遍全部算法。

### 7.3 实现运行时管理

根据后端模型提供必要对象：

- 设备枚举、属性查询、能力检测和异常处理；
- handle/context/queue/stream 创建与生命周期；
- host/device allocator、临时内存、pinned/shared/managed memory（若可用）；
- copy、fill、事件依赖、同步和错误传播；
- 线程安全的设备注册表，以及队列/上下文复用策略。

CUDA 风格 current device 与 SYCL 风格显式 queue 差异很大。新后端不应为了复用 `CUDACtx` 而勉强伪装成 CUDA stream；更适合在共享层定义设备无关接口，或在插件中管理后端私有上下文。

### 7.4 对接数据和模型

- 为 `HostDeviceVector` 提供新后端实现：存储、状态、双向同步、resize、copy、extend、设备切换、异步安全、模板实例化。
- 确保 `Tensor`、`TensorView`、`Span` 和树/梯度结构能在该设备中使用；更新设备函数宏/编译限制。
- 决定 `DMatrix` 页面在哪一侧生成和缓存，哪些页面适合直接设备驻留；支持外存、预取或必要的 host staging。
- 如要从 Python/C API 零拷贝接收设备数组，设计协议、设备身份识别、内存所有权、producer-consumer 同步及生命周期约定。
- 定义设备数据输出/预测返回与第三方 array protocol 的互操作方式。

### 7.5 提供算法实现和回退策略

对目标功能分别检查 objective/gradient、histogram、split evaluation、row partition、predictor、metric、SHAP、linear updater、serialization/collective 等路径。为每个调用点明确：

- 有新后端 kernel；
- 有可接受的 CPU fallback（包括数据回传成本）；
- 或明确报不支持。

若设备是 SIMD 而非 SIMT，或没有通用 atomics，直方图、分区计数、归约等算法应按该设备并行模型重写，不能仅替换 `DeviceOrd` 和内存分配器。

### 7.6 接入配置、CMake 和测试

- 新增构建选项、工具链检查、源文件编译规则、宏定义、依赖查找和最终链接配置；
- 确保 host `.cc` 与设备编译单元使用正确的 compiler/flags；
- 明确与 CUDA/SYCL 的组合是否允许，不允许时 CMake 需显式报错；
- 更新配置 JSON、设备字符串解析、文档和错误消息；
- 测试 CPU fallback、设备不存在/序号无效、单/多设备、不同 ordinal、数据迁移、kernel 异步错误、外部输入、特性能力降级、模型加载到不同设备等情况。

---

## 8. 常见陷阱和设计原则

1. **不要把 `DeviceOrd` 当成运行时对象。** 它是轻量 ID，不拥有 queue、stream、内存或设备。
2. **不要把 `Context` 当作所有数据传输的唯一入口。** `HostDeviceVector` 和后端资源管理各有责任；DMatrix 页面也有具体生成路径。
3. **不要把设备识别等同于算法支持。** 每个需要加速的调用点都必须有 backend implementation 或明确 fallback。
4. **不要忽略异步生命周期。** kernel、DMA、外部数组和容器析构之间必须建立依赖；host 访问时需确保结果完成。
5. **不要默认设备属性一致。** subgroup/workgroup、FP64、内存层级、atomic 类型、内存池和跨设备复制能力都需要查询或声明限制。
6. **不要默认 CUDA API 能抽象所有设备。** CUDA stream、CUDA Array Interface、RMM 和 CUDA async pool 是 CUDA 特定概念；对通用接口应抽象语义，对后端专属功能应保留明确边界。
7. **检查跨设备切换和数据丢失。** 当前 CUDA/SYCL HostDeviceVector 实现都不允许同种后端的向量随意跨 ordinal 迁移；新后端必须定义可验证的策略。
8. **分离设备管理与并行算法适配。** 能创建 queue、分配显存，不代表无原子 SIMD NPU 已具备高效训练算法。

---

## 9. 代码阅读路线

建议按真实运行顺序追踪：

1. `Context::UpdateAllowUnknown` → `SetDeviceOrdinal` → `MakeDeviceOrd`，理解配置解析和 ordinal 验证。
2. CUDA 追踪 `CUDAOrdinal` → `curt::AllVisibleGPUs/SetDevice` → `Context::CUDACtx` → `CUDAContext/StreamRef`。
3. SYCL 追踪 `Context::DeviceFP64` / `HostDeviceVector` → `DeviceManager::GetQueue` → `DeviceRegister`。
4. 追踪一次数据访问：`DMatrix::GetBatches<T>` → 页面/张量 → `HostDeviceVector::DeviceSpan()` 或主机视图。
5. 追踪一个计算分发：`Context::DispatchDevice` 或 updater/predictor 工厂 → CPU/CUDA/SYCL 实现。
6. 从 CMake 确认当前二进制到底编入哪些实现，再检查对应接口是否存在 fallback。

## 10. 总结

XGBoost 的设备管理是一组协作层：`DeviceOrd` 统一表示设备身份，`Context` 保存运行时选择并分发算法，CUDA runtime 或 SYCL `DeviceManager` 提供真正的执行上下文，`HostDeviceVector`/线性代数/数据页面管理设备数据，算法实现消费这些资源，CMake 决定哪些后端进入二进制。

新后端适配的核心任务是形成完整闭环：**设备可识别 → 运行时可创建 → 内存可分配和同步 → 输入数据可达 → 算法有实现或回退 → 结果可取回 → 构建和生命周期可验证**。只增加设备枚举或新增一个 device 字符串远远不够。
