# XGBoost `HostDeviceVector` 源码分析与后端适配指南

本文面向第一次接触 `HostDeviceVector` 的读者，说明它的作用、使用场景、公共接口、CPU/CUDA/SYCL 三种实现的差异，以及为新设备后端提供实现时需要完成的工作。

主要源码：

- 公共接口：`include/xgboost/host_device_vector.h`
- CPU 实现：`src/common/host_device_vector.cc`
- CUDA 实现：`src/common/host_device_vector.cu`
- SYCL 实现：`plugin/sycl/common/host_device_vector.cc`

---

## 1. 先用一句话理解

`HostDeviceVector<T>` 是一个**拥有数据的向量容器**，为调用者提供统一的主机和设备访问接口，并在后端实现中管理数据副本、设备分配和必要的同步/拷贝。

```text
训练/预测组件
      │  HostVector() / DevicePointer() / DeviceSpan()
      ▼
HostDeviceVector<T>        公共 API 和所有权外壳
      │
      ├── 主机存储：std::vector<T>
      ├── 设备存储：后端设备向量或 USM allocation
      └── 访问状态：记录哪一侧可读/可写，按需同步
```

它处在**数据存储与访问层**，而不是设备管理器：`Context`/`DeviceOrd` 描述计算设备，具体后端实现负责设备内存；`HostDeviceVector` 使用这些设施管理某一数组的数据和访问状态。

它也不是一个全局大缓冲区。XGBoost 中通常存在许多独立的 `HostDeviceVector<T>`，分别管理梯度、预测、权重、树节点、类别信息、行位置等数组。

---

## 2. 为什么需要它

训练和预测过程既有 CPU 路径，也可能有 CUDA 或 SYCL 路径。同一类数据可能在主机上初始化或检查，在设备上参与 kernel 计算。如果每个调用者都直接处理各后端分配、复制和同步，就会把大量设备细节散落在目标函数、booster、updater、predictor 和数据结构中。

`HostDeviceVector` 将常见操作统一为：

- 选择主机或设备存储（构造时传入 `DeviceOrd`，或之后调用 `SetDevice`）；
- 通过同一套 `HostVector`、`DevicePointer`、`DeviceSpan` 等方法访问数据；
- 跟踪主机/设备侧的读写状态；
- 在访问另一侧时，按需分配、复制或同步；
- 提供 `Resize`、`Fill`、`Copy`、`Extend` 等容器操作。

该抽象隐藏常规拷贝路径，但**不保证所有访问都零拷贝，也不意味着主机和设备始终共享同一块内存**。具体是否复制、是否同步等待、能否异步重叠，由对应后端实现决定。

---

## 3. 使用场景与边界

### 3.1 常见用途

代码中经常用它管理：

- `GradientPair`、梯度和 Hessian；
- 当前预测、预测缓存和预测输出；
- 树节点、节点统计量、类别切分信息；
- 样本权重、行索引、排序辅助数组；
- 线性模型权重或 objective 的辅助参数；
- 一些 collective 操作的接收/传输缓冲区。

例子包括 `PredictionCacheEntry::predictions`、`MetaInfo::weights_`、`RegTree` 的节点和统计数组，以及 `GradientContainer` 所持矩阵的数据存储。哪些类型能实例化由各实现文件中的显式模板实例化列表决定。

### 3.2 它和 `DMatrix` 的关系

`DMatrix` 是**数据集/算法访问抽象**：通过 `Info()` 提供标签和其他元信息，通过 `GetBatches<T>()` 提供 `SparsePage`、`GHistIndexMatrix`、`EllpackPage` 等批次表示。

`HostDeviceVector` 是**单个数组的存储和访问抽象**。某些 DMatrix 页面或与训练相关的数据结构会用它保存内部数组，但 DMatrix 的页面不必全部使用它，也不一定以单一完整向量形式存储。

典型特征访问链是：

```text
updater/predictor → DMatrix::GetBatches<T>() → 页面/批次 → 页面字段或视图
```

而梯度、预测缓存和树模型数组通常由它们自己的容器管理，可能不经过 DMatrix 页面。

### 3.3 它和 `Context` / `DeviceOrd` 的关系

- `DeviceOrd` 标识 CPU、CUDA 或 SYCL 设备及其 ordinal。
- `Context` 保存运行参数、设备选择并提供设备上下文/分发入口。
- `HostDeviceVector::SetDevice(device)` 指定这个向量的目标设备；向量据此选择或准备存储。
- `HostDeviceVector` 不负责枚举设备、选择训练算法、启动整个训练流程，也不等同于 `DMatrix`。

---

## 4. 公共数据结构与所有权

### 4.1 `HostDeviceVector<T>` 外壳

定义见 `include/xgboost/host_device_vector.h` 第 88 行附近。它是模板类，要求 `T` 满足 `std::is_standard_layout_v<T>`。容器中保存一个私有的 `HostDeviceVectorImpl<T>* impl_`，而不是直接在头文件中暴露 CUDA 或 SYCL 的设备类型。

这个 pimpl 设计有几个效果：

- 公共头文件只依赖 `DeviceOrd`、`Span`、`std::vector` 等类型，不直接要求调用方包含 CUDA/SYCL 运行时；
- CPU、CUDA、SYCL 实现可以在不同编译单元中使用不同的设备存储类型；
- 实现集中在 `.cc`/`.cu`，通过显式模板实例化提供链接符号。

容器**拥有**其主机/设备数据。它不支持拷贝构造和拷贝赋值，支持移动构造和移动赋值；复制内容应使用 `Copy()`。`DevicePointer()`、`HostVector()` 返回的裸指针/引用/视图不转移所有权，其有效期受容器生命周期和后续 resize、设备切换、同步操作影响。

### 4.2 `GPUAccess` 状态

公共头文件定义：

```cpp
enum GPUAccess {
  kNone,
  kRead,
  kWrite
};
```

虽然名字叫 `GPUAccess`，SYCL 实现也复用它。状态表示当前主机/设备副本的访问权限及最新数据位置，可按以下方式理解：

| 状态 | 主机侧含义 | 设备侧含义 | 直观解释 |
|---|---|---|---|
| `kNone` | 可读、可写 | 不应视为当前有效副本 | 主机侧拥有有效数据/写入权限 |
| `kRead` | 可读，不可写 | 可读，不可写 | 两侧副本都可读，避免任一侧静默改写 |
| `kWrite` | 不应读写 | 可读、可写 | 设备侧拥有有效数据/写入权限 |

实现通过状态转换避免主机和设备同时各自写入后无法判断哪个副本最新。访问函数中的非 const/const 区别也会影响状态：可写访问会声明该侧可能修改数据；只读访问只要求当前侧可读。

这不是互斥锁，也不等价于跨线程同步。调用者必须保证访问顺序和异步 kernel 的生命周期正确；后端同步仅处理容器管理的数据传输/队列行为。

---

## 5. 公共接口逐项说明

| 接口 | 作用与适用场景 | 访问/同步含义 |
|---|---|---|
| `HostDeviceVector(size, value, device)` | 创建指定大小并初始化的容器；默认设备是 CPU。 | 设备为 CPU 时建立主机数据；设备为 CUDA/SYCL 时由对应实现创建或准备设备存储。 |
| `HostDeviceVector(initializer_list, device)` / `HostDeviceVector(vector, device)` | 从主机数据初始化容器。 | 若目标为设备，后端需要把初始值传到设备侧，或按其一致性策略延迟处理。 |
| `Size()` / `SizeBytes()` / `Empty()` | 查询元素数、字节数、是否为空。 | GPU 实现可能从当前有效的主机/设备副本取得大小；不要把 `Size()` 当作同步数据内容的操作。 |
| `Device()` | 查询当前绑定的 `DeviceOrd`。 | 返回当前设备身份，不直接访问数据内容。 |
| `SetDevice(device)` | 切换容器的设备归属或请求设备存储。 | 可能需要先同步旧设备数据到主机，再准备新设备存储；后端可限制跨设备切换。 |
| `DevicePointer()` | 获取可写设备指针。 | 通常声明设备侧可能写入；若设备副本无有效数据，先从主机同步。 |
| `ConstDevicePointer()` | 获取只读设备指针。 | 若设备副本不可读，先从主机同步；返回的指针不拥有内存。 |
| `DeviceSpan()` / `ConstDeviceSpan()` | 获取设备侧 `Span` 视图，供算法/模板代码使用。 | 语义对应可写/只读设备访问；`Span` 本身不管理存储和生命周期。 |
| `HostVector()` / `ConstHostVector()` | 获取 `std::vector<T>` 主机引用。 | 可写版本需要主机侧可写，可能从设备复制并等待；const 版本只需主机侧可读。 |
| `HostPointer()` / `HostSpan()` / `ConstHostPointer()` / `ConstHostSpan()` | 便利访问器，基于 `HostVector()` 派生。 | 继承相应主机访问的同步语义。 |
| `HostCanRead/Write()` / `DeviceCanRead/Write()` | 查询状态机当前允许的访问方式。 | 是状态查询，不执行副本同步。 |
| `DeviceAccess()` | 返回当前访问状态枚举。 | 主要供容器实现/诊断使用。 |
| `Resize(n)` | 调整大小，新增长出的元素按值初始化。 | 实现可选择主机或设备侧 resize；保留旧内容与否依照 `std::vector`/设备存储语义和路径而定。 |
| `Resize(n, value)` | 调整大小，并以指定值初始化新增元素。 | 和 `Resize(n)` 一样，可能触发所在侧分配或同步。 |
| `Fill(value)` | 将全部元素设为一个值。 | 可以在主机或设备执行，取决于当前有效副本及后端实现。 |
| `Copy(HostDeviceVector const&)` | 将另一个同类型向量的内容复制到本向量。 | 后端可走 host-host、device-device 或经主机路径；跨设备行为需检查实现约束。 |
| `Copy(vector)` / `Copy(initializer_list)` | 从主机容器复制数据。 | 目标在设备时将数据传到设备侧；要求尺寸匹配。 |
| `Extend(other)` | 将另一个向量追加到当前向量末尾。 | 可能在主机合并，也可能在设备上 resize 后复制；后端需保证来源/目标设备兼容。 |

**调用建议：**知道访问只读时使用 const 接口；设备 kernel 需要写数据时使用非 const 设备接口；避免在每轮计算中交替调用 `HostVector()` 与 `DevicePointer()`，否则会导致反复同步/复制。

---

## 6. 三份实现的结构

三种实现复用相同的外层 `HostDeviceVector<T>` API 和 `GPUAccess` 状态概念，但 `HostDeviceVectorImpl<T>` 的具体结构及后端 API 不同。

### 6.1 CPU 实现：`src/common/host_device_vector.cc`

该文件只在 `!XGBOOST_USE_CUDA && !XGBOOST_USE_SYCL` 时生效。`HostDeviceVectorImpl<T>` 只有一个 `std::vector<T> data_h_`：

- 所有构造、resize、fill、copy、extend 都是主机上的标准向量操作；
- `Device()` 始终返回 `DeviceOrd::CPU()`，构造传入的设备参数被忽略；
- `HostVector()` 返回真实数据；
- `DevicePointer()` 返回 `nullptr`，设备 span 为空；
- 主机始终可读写，设备始终不可读写；
- `SetDevice()` 不做任何操作。

所以 CPU 版是接口兼容实现，不提供仿真设备存储。若上层在 CPU-only 构建中错误要求真正的设备指针，不能指望这个 dummy 实现替它创建设备内存。

### 6.2 CUDA 实现：`src/common/host_device_vector.cu`

`HostDeviceVectorImpl<T>` 保存：

- `device_`：当前 `DeviceOrd`；
- `data_h_`：主机侧 `std::vector<T>`；
- `data_d_`：`dh::DeviceUVector<T>` 设备存储；
- `gpu_access_`：主机/设备访问状态。

这里的 `dh::DeviceUVector<T>` 是它所依赖的**低层 CUDA 设备缓冲区容器**，不是 `HostDeviceVector` 本身，也不是公共接口。它管理 device allocation、容量和 stream 上的 resize/初始化；`HostDeviceVectorImpl` 在它外面再维护主机 `std::vector`、设备标识、访问状态及 H2D/D2H 语义。其他 CUDA 算法也会直接使用 `DeviceUVector`/`CachingDeviceUVector` 作为临时工作区。

主要行为：

- `device_.IsCUDA()` 时才使用设备存储；非 CUDA 设备路径按主机存储处理。
- `DevicePointer` / `DeviceSpan` 调用 `LazySyncDevice`；只读和可写访问分别传入 `kRead` / `kWrite`。
- `HostVector` 调用 `LazySyncHost`；主机写访问可能触发设备到主机同步。
- 主机到设备复制通常使用 `cudaMemcpyAsync(..., curt::DefaultStream())`；设备到主机使用 `cudaMemcpy`。设备内存分配由 `DeviceUVector` 管理，并在相关操作前设置 CUDA device。
- resize 可在设备当前拥有可写数据时走设备侧快速路径，否则先同步到主机再 resize。
- 同一向量从一个 CUDA ordinal 切到另一个 ordinal 会报错；从 CUDA 切回 CPU 时先同步主机副本。
- 有测试钩子 `SetCudaSetDeviceHandler`，可替代测试中的 `cudaSetDevice`。

CUDA 路径可能异步提交 H2D/D2D 操作。使用者必须遵循其默认 stream 依赖和同步约定，不能把“函数返回”一概理解为所有设备工作已完成。

### 6.3 SYCL 实现：`plugin/sycl/common/host_device_vector.cc`

`HostDeviceVectorImpl<T>` 保存：

- `device_`：当前设备；
- `data_h_`：主机侧 `std::vector<T>`；
- `data_d_`：`sycl::USMVector<T, sycl::MemoryType::on_device>`；
- `device_access_`：访问状态；
- `device_manager_`、`qu_`：设备管理器及按需取得的 SYCL queue。

其中 `sycl::USMVector<T, MemoryType::on_device>` 是 SYCL 插件内的**低层 USM 缓冲区容器**，负责 USM allocation、resize、queue copy/fill 及释放；`HostDeviceVectorImpl` 在其上叠加主机向量、副本状态和 host/device 接口。`USMVector` 还被 SYCL histogram、row partition、gradient index、predictor 等算法直接用作工作区，并不限于 HostDeviceVector。

主要行为：

- 只有 `device_.IsSycl()` 时使用 USM 设备存储；CPU 路径仍使用主机 `std::vector`。
- `DevicePointer` / `DeviceSpan` 和主机访问分别调用 `SyncDevice` / `SyncHost`。
- `SetDevice()` 首次需要设备访问时从 `DeviceManager` 获取 queue，并创建 `USMVector`。
- 同一向量不允许从一个 SYCL 设备切换到另一个 SYCL ordinal；切换前先将设备数据同步回主机。
- SYCL `queue.memcpy` 路径通常紧接 `.wait()`；`fill` 路径也等待完成。因此本实现的这些容器操作会显式等待队列操作，而不是照搬 CUDA 的异步默认 stream 处理。
- 支持的显式实例化类型与 CPU/CUDA 列表有差异：例如 SYCL 实例化 `sycl::predictor::Node`，但其列表不含 CUDA 的 `GradientPairInt64`。新增/使用一种 `T` 时需检查 SYCL 实例化列表。

### 6.4 对比表

| 维度 | CPU | CUDA | SYCL |
|---|---|---|---|
| 编译单元 | `src/common/host_device_vector.cc` | `src/common/host_device_vector.cu` | `plugin/sycl/common/host_device_vector.cc` |
| 主机存储 | `std::vector<T>` | `std::vector<T>` | `std::vector<T>` |
| 设备存储 | 无 | `dh::DeviceUVector<T>` | `USMVector<T, on_device>` |
| 活跃设备判断 | 忽略 `DeviceOrd`，始终 CPU | `IsCUDA()` | `IsSycl()` |
| 状态管理 | 固定主机有效 | `GPUAccess gpu_access_` | `GPUAccess device_access_` |
| 主机/设备迁移 | 不适用 | CUDA memcpy | SYCL queue memcpy |
| 同步风格 | 同步主机操作 | H2D/D2D 可异步提交；D2H 同步 | 拷贝/填充后显式 `wait()` |
| 设备切换 | no-op | 不允许 CUDA ordinal 间直接切换；回 CPU 前同步 | 不允许 SYCL ordinal 间直接切换；离开 SYCL 前同步 |
| 设备访问接口 | 空指针/空 span | 实际 CUDA 地址/span | 实际 USM 地址/span |
| 类型实例化 | 显式模板实例化 | 显式模板实例化 | 显式模板实例化，列表略有不同 |

低层容器并没有跨后端公共替代品：CUDA 的 `DeviceUVector` 与 SYCL 的 `USMVector` 都不是 `include/xgboost/` 公共接口。可复用的公共层主要是 `HostDeviceVector`（面向跨模块持有的 host/device 向量）和 `Span`/`TensorView`（非 owning 视图）；后端算法临时 workspace 通常仍直接用其后端容器。

---

## 7. 读写状态与同步示例

假设主机刚写入一组值：

```cpp
HostDeviceVector<float> values(4, 0.0f);
values.HostVector()[0] = 1.0f;
```

随后 GPU 算法请求设备只读访问：

```cpp
auto input = values.ConstDeviceSpan();
```

后端发现设备副本不是最新时，会先准备设备存储并执行 H2D 复制；此后设备可读。CUDA 下复制可由默认 stream 排序，SYCL 当前实现会等待 queue copy 完成。

如果 kernel 会改写数据，应取得可写的设备访问：

```cpp
auto output = values.DeviceSpan();
```

该访问会将状态标记为设备可写、主机不可读写。后续主机读取：

```cpp
auto const& host_values = values.ConstHostVector();
```

将触发 D2H 同步（除非该状态下主机已有可读副本），使主机看到设备结果。

精确状态更新在实现中通过访问器传递的 `GPUAccess` 和 `HostCan*`/`DeviceCan*` 判定完成。由于返回的裸指针/引用可以被调用者长期保留，容器无法自动知道外部访问何时真正结束；调用者必须避免在设备操作尚未完成时访问另一侧，特别是对异步后端。

---

## 8. 三份实现如何被选择

`HostDeviceVector` 不是运行时把 CPU、CUDA、SYCL 三个实现都注册起来，再按向量动态派发。它们是构建时互斥选择的实现：

- CPU dummy 文件通过宏条件排除 CUDA 和 SYCL 构建；
- CUDA 版本由 `.cu` 编译单元提供；
- SYCL 版本由 `PLUGIN_SYCL` 构建的对象文件提供，并以 `XGBOOST_USE_SYCL` 排除 CPU dummy。

三份实现都定义相同命名空间下的 `HostDeviceVectorImpl<T>` 并提供 `HostDeviceVector<T>` 的外层方法。如果同一最终链接目标把多份实现同时纳入，可能出现同名模板实现/外层方法重复定义或构建配置冲突。因此新增后端时，必须明确由构建系统选择唯一的一份实现，或先重构成不会重定义符号的显式多后端架构。

---

## 9. 新后端适配工作清单

新增一个设备后端时，可以保留公共 `HostDeviceVector<T>` API，但要为该后端实现一套完整、语义一致的实现。

### 9.1 设备抽象与编译选择

1. 确认新后端通过 `DeviceOrd` 表示，还是仅由插件私有管理；如加入 `DeviceOrd`，确保初始化、比较和 `SetDevice` 可区分设备种类和 ordinal。
2. 新建后端实现文件，实现 `HostDeviceVectorImpl<T>` 和所有 `HostDeviceVector<T>` 外层方法。
3. 调整 CMake/宏条件，保证每个构建目标只选择一个实现；CPU-only 构建仍应选 CPU fallback。
4. 对需要的 `T` 做完整显式模板实例化。应对照各后端当前列表，覆盖新算法新增的容器元素类型。

### 9.2 存储和访问状态

需要设计并实现：

- 主机存储和新设备存储的所有权、分配、释放及异常安全；
- `GPUAccess`（或经设计调整后的通用状态）在所有操作后的正确转换；
- 只读接口与可写接口的区别；
- `Size()` 在主机/设备副本分别有效时的正确结果；
- resize、move、destruction 时旧数据和设备资源的一致性；
- 空向量、重复设置同一设备和设备 ordinal 检查。

特别要确认构造时指定设备、后续 `SetDevice`、CPU↔新设备迁移、以及不支持的跨设备迁移分别采用何种明确行为。不能静默丢弃有效数据。

### 9.3 拷贝与异步语义

为 H2D、D2H、D2D（或新设备间复制）选择同步/异步策略，并满足接口用户预期：

- 异步复制要正确连接 stream/queue/event 依赖；
- 不能在源内存被复用或释放之后仍有未完成的读操作；
- `HostVector()` 返回前，主机读取所需的数据必须可用；
- `DevicePointer()`/`DeviceSpan()` 返回后，调用者提交的 kernel 何时完成需要有可执行的生命周期/同步规则；
- `Copy` 和 `Extend` 要检查源、目标设备兼容，避免错误地把另一设备的指针传给当前队列；
- 检查对 pageable/pinned 主机内存、统一内存或 NPU 专用内存的约束。

不能简单复制 SYCL 实现的 `.wait()` 或 CUDA 的异步拷贝写法：应根据新后端的队列模型、内存模型和上层调用依赖设计，并在正确性与并发性之间作出明确取舍。

### 9.4 接口完整性与验证

至少逐项实现并测试：

- 所有构造函数、移动构造/赋值、析构；
- `Size`、`Device`、所有 Host/Device pointer/span 访问器；
- `Fill`、三种 `Copy`、`Extend`、两种 `Resize`、`SetDevice`；
- `HostCanRead/Write`、`DeviceCanRead/Write`、`DeviceAccess`；
- 主机写→设备读、设备写→主机读、两侧只读、连续同侧访问（不重复拷贝）；
- 空向量、重新分配、扩容/缩容、move 后资源释放、同设备和不同 ordinal；
- 异步 kernel 后紧接 host read、连续队列操作及容器销毁时的同步安全。

还要搜索 `HostDeviceVector<T>` 的全部消费者，确认它们传入的设备类型、访问方式和同步约定适用于新后端。公共 API 可复用，不代表每个调用点会自动选择新后端的 kernel。

---

## 10. 常见误解

1. **“它就是 DMatrix。”** 不是。DMatrix 表达数据集和批次，HostDeviceVector 表达单个向量数组。
2. **“所有 DMatrix 页面都存进一个 HostDeviceVector。”** 不是。页面可以组合多种容器、视图、磁盘/外存结构；向量只是常见底层存储之一。
3. **“有 `DevicePointer()` 就表示所有构建都支持 GPU。”** 不是。CPU fallback 返回空设备指针；真实设备存储取决于构建选择的实现。
4. **“Host 和 Device 两边始终同步。”** 不是。状态机按需同步，读写发生后另一侧可能是旧数据或不可访问。
5. **“设备访问器返回后 kernel 已完成。”** 不一定。CUDA 可能异步提交工作；SYCL 当前实现的拷贝路径会显式等待，但 kernel 生命周期仍由提交它的调用方/队列管理。
6. **“多个后端实现可以无条件同时链接。”** 不是。当前设计是构建选择一个实现；要同时支持多种设备运行，需要更深层的实现/符号架构设计。

---

## 11. 总结

`HostDeviceVector<T>` 是 XGBoost 在算法层与主机/设备数据存储之间的桥接容器：它统一拥有数组、标识当前设备，并通过访问状态机按需安排主机与设备副本的读写和同步。

CPU、CUDA、SYCL 三份实现提供同一公共 API，但资源类型、设备判断、数据传输和等待策略不同。适配新后端的核心工作不是简单增加一个设备指针，而是实现完整的存储所有权、访问状态转换、双向数据迁移、异步生命周期和构建互斥选择，并补全所有需要的模板实例化及测试。
