# XGBoost 分布式 Collective 实现与后端适配分析

本文从源码实现出发，说明 XGBoost collective（集合通信）的概念、API、数据流、现有后端差异，以及新增后端时需要实现和复用的内容。目标读者不需要预先了解 MPI、NCCL 或分布式训练。

主要源码入口：

- 公共接口与分发：`src/collective/coll.h`、`coll.cc`、`comm_group.h`、`comm_group.cc`
- 通信抽象与 CPU/Rabit：`comm.h`、`comm.cc`、`loop.h/.cc`、`protocol.h`、`topo.h`
- CPU 算法：`allreduce.h/.cc`、`allgather.h/.cc`、`broadcast.h/.cc`
- CUDA/NCCL：`comm.cuh`、`comm.cu`、`coll.cuh`、`coll.cu`、`nccl_stub.h/.cc`
- Federated 插件：`plugin/federated/federated_comm.*`、`federated_coll.*`、`federated.proto`
- 测试：`tests/cpp/collective/`、`tests/python/test_collective.py`、`tests/test_distributed/test_federated/`

---

## 1. Collective 是什么，为什么训练需要它

分布式训练会把一个训练任务拆到多个进程（worker）执行。每个 worker 通常持有不同训练数据的分片，但训练过程需要让这些分片共同决定同一份模型参数。Collective 是一组约定好参与者、输入输出和同步语义的通信操作：所有参与进程以兼容的顺序调用操作，通信层交换数据，操作结束后每个进程得到规定的结果。

最重要的三个操作：

| 操作 | 输入 | 输出与直观例子 | XGBoost 常见用途 |
|---|---|---|---|
| Allreduce | 每个 worker 一份相同形状的数值数组和归约运算 | 每个 worker 都得到逐元素归约结果；例如各 worker 梯度相加或取最大值 | 聚合梯度、统计量和训练过程中需要一致的数值 |
| Broadcast | 根 rank 的数据；所有 rank 给出相同的根编号 | 根的数据被复制到所有 worker | 分发公共状态、通信初始化信息或根产生的数据 |
| Allgather | 每个 worker 一段等长数据 | 所有 worker 得到按 rank 排列的所有段 | 收集固定大小的元数据或数组分片 |
| AllgatherV | 每个 worker 一段可变长度数据 | 所有 worker 得到全部数据和各段边界 | 收集长度不同的索引、记录、文本或稀疏元数据 |

这里的“所有 worker 得到相同结果”是操作语义，而不意味着实现一定采用一次网络广播。实现可以使用环、树、服务端 RPC、专用 GPU collective 库，甚至多步组合完成。

### 1.1 Rank、World 和 collective 顺序

- **rank**：进程在本通信组中的整数编号，范围为 `[0, world)`。rank 是通信身份，不等同于主机编号或 GPU 编号。
- **world**：通信组中的 worker 总数。
- **root**：Broadcast 中指定的源 rank。
- **collective 顺序**：同一通信组中的所有 rank 必须以一致次序参与兼容的操作。若 rank 0 调用 Allreduce，而 rank 1 同一位置调用 Broadcast，或者某个 rank 根本没有进入操作，其他 rank 会等待、超时或报错。参与 rank 对 dtype、元素数、root、变长数据布局等参数也必须遵循各 API 的契约。

单进程时 `Comm::World()` 返回 1，算法通常直接成功返回；这使同一训练代码可在本地和分布式环境运行。

---

## 2. 总体架构：通信通道和 collective 算法分层

源码将职责拆成两种对象：

1. **`Comm`（communicator）**描述“谁在通信、如何连接、如何发送接收”。它持有 `rank/world`、超时和重试参数、peer 通道、错误/关闭能力等。`Channel` 是到某个 peer 的点对点通道。
2. **`Coll`**描述“怎样实现 Allreduce/Broadcast/Allgather/AllgatherV”。它接收 `Comm` 和字节缓冲区，可以调用 peer channel，也可以委托外部 collective 库或服务端。
3. **`CommGroup`**将 host communicator 与 host collective backend 组合起来，并在需要时惰性创建设备侧 communicator/backend。它是上层 API 进行双重分发（先选设备，再选实现）的入口。

```text
训练代码 / C++ collective API
          │ TensorView、设备、dtype、Op、root
          ▼
模板包装：连续性检查、类型擦除、数据大小和 offsets 准备
          ▼
CommGroup：Backend(device) + Ctx(context, device)
          ├── CPU ── Coll + RabitComm ── TCP Channel / CPU 算法
          └── CUDA ─ NCCLColl + NCCLComm ─ NCCL stream / NCCL API
                         （Federated 可使用 CUDA staging 包装器）
```

“双重分发”不是单纯选择一个算法：

- `CommGroup::Backend(device)` 选择针对 CPU 或 CUDA 的 `Coll`。
- `CommGroup::Ctx(ctx, device)` 选择对应通信资源/communicator。CUDA 情况会通过 host communicator 的 `MakeCUDAVar` 懒创建设备 communicator，并复用对应 backend。
- `Coll` 虚函数最终接收抽象 `Comm`、设备 context 和擦除为字节的缓冲区。

CPU 和 CUDA 是当前核心代码中的设备路径；Federated 是可选插件并共享 CPU/GPU 上层分发框架。不要把“设备后端”（例如 CUDA）和“网络/服务后端”（例如 Rabit 或 Federated）误认为同一维度：一个决定数据所在设备和执行流，一个决定参与者如何连接及数据如何跨 worker 传输。

---

## 3. 核心数据结构与接口契约

### 3.1 `Comm`、`HostComm`、`Channel`

`src/collective/comm.h` 中的 `Comm` 是 communicator 抽象基类，核心状态包括：

- `world_`、`rank_`：参与规模与当前身份。`world_ == -1` 表示非分布式；`World()` 对本地执行返回 1。
- `timeout_`、`retry_`、`tracker_`、`task_id_`：连接/任务参数。
- `channels_`：按 rank 索引的 peer channel 数组；稀疏拓扑中，不相邻的 rank 对应空指针。
- `loop_`：CPU/Rabit 的异步 socket 操作事件循环。

主要虚接口包括 `IsFederated()`、`LogTracker()`、`Shutdown()`、`SignalError()`、`ProcessorName()`、`Block()`、`Chan(rank)`。`Block()` 是重要同步边界：等待本地已经提交的通信操作完成，并返回其错误状态。

`HostComm` 增加 `MakeCUDAVar(ctx, pimpl)` 工厂，允许 host communicator 建立设备通信实例。`RabitComm` 实现 tracker bootstrap、worker 间连接、关闭和错误传播。

`Channel` 封装 peer 点对点 `SendAll` / `RecvAll` / `Block`。默认实现把读写操作提交到 `Comm::Submit` 的 `Loop`，实际 socket I/O 在后台执行；因此调用者需要在算法规定的位置 `Block()`，保证缓冲区不会在 I/O 完成前被释放或复用。NCCL 路径则用 `NCCLChannel` 覆盖发送接收，提交到 NCCL stream。

### 3.2 `Coll` 的稳定算法接口

`src/collective/coll.h` 定义四个主要虚函数：

```cpp
virtual Result Allreduce(Context const*, Comm const&,
                         Span<int8_t> data, DType type, Op op);
virtual Result Broadcast(Context const*, Comm const&,
                         Span<int8_t> data, int32_t root);
virtual Result Allgather(Context const*, Comm const&,
                         Span<int8_t> data);
virtual Result AllgatherV(Context const*, Comm const&,
                          Span<int8_t const> data,
                          Span<int64_t const> sizes,
                          Span<int64_t> recv_segments,
                          Span<int8_t> recv, AllgatherVAlgo algo);
```

这里用 `Result` 统一返回成功/失败；`Span<int8_t>` 是**非拥有型字节视图**，只提供指针和长度，不分配内存、不知道真实类型。具体所有权属于调用方，后端不能在异步工作未完成时保留指向临时缓冲区的指针。

`Allreduce` 的 `Op` 为 `kMax/kMin/kSum/kBitwiseAND/kBitwiseOR/kBitwiseXOR`。类型由 `ArrayInterfaceHandler::Type` 传入，后端需验证类型/运算支持组合。CPU 通用实现明确禁止浮点数执行 bitwise 运算。NCCL 实现对 bitwise 运算使用 Allgather 后自定义 CUDA kernel 归约，因为其 NCCL 原生归约映射只覆盖 max/min/sum。

`Allgather` 的内部接口假设输入/输出是同一缓冲区，空间已由调用方预分配，整体字节数可以整除 world；每个 rank 的输入段位于自己的 rank 对应分段中。公开模板还会检查输入大小是 worker 数的倍数。

`AllgatherV` 的 `sizes` 单位是**字节**，长度为 `world`；`recv_segments` 长度为 `world + 1`，其值是前缀和偏移，`recv_segments[0] == 0`，worker `r` 的输出区间为 `[recv_segments[r], recv_segments[r + 1])`；`recv` 是预分配总字节缓冲区。调用层先 Allgather 各 rank 的大小，再计算 offset 和分配接收缓冲区。`AllgatherVAlgo` 让调用方提示/选择 `kRing` 或 `kBcast`；CPU 和 GPU 后端实现能力不同，设备路径会选择适合的算法。

### 3.3 类型化 API 与擦除边界

`allreduce.h`、`broadcast.h`、`allgather.h` 提供模板接口，接收 `TensorView`、`VectorView`、`std::vector` 或标量等类型化数据。模板包装负责：

1. 检查 tensor/vector 连续性（当前核心 collective 不接受任意 stride 的非连续数据）。
2. 用 `EraseType` 将元素视图转为字节视图，将 C++ 类型映射为后端可识别的 dtype。
3. 从数据设备取得 backend 和 communicator，并调用 `Coll` 虚接口。
4. 在变长收集时先收集大小，算偏移、分配输出并选择 ring/broadcast 算法。

上层还提供 `AllreduceV`，供自定义变长元素归约使用。CPU 版本使用 binomial tree 先向 rank 0 归约，再广播结果；GPU 有 NCCL 专用路径以及 host fallback。此 API 使用用户提供的 reduction 函数，语义不是普通固定长度 `Coll::Allreduce` 的 `Op` 枚举。

### 3.4 `CommGroup` 与配置入口

`CommGroup` 持有 `shared_ptr<HostComm>`、host `Coll`，并缓存惰性创建的 `gpu_comm_`/`gpu_coll_`。`CommGroup::Create(Json)` 当前核心内建配置分支为：

- 默认或 `dmlc_communicator: "rabit"`：创建 `RabitComm` + `Coll`。可配置 `dmlc_tracker_uri`、`dmlc_tracker_port`、`dmlc_timeout`、`dmlc_retry`、`dmlc_task_id`、`dmlc_nccl_path`、`dmlc_worker_port`。
- 若以 `PLUGIN_FEDERATED` 构建，并选择 `dmlc_communicator: "federated"`：创建 Federated 配对对象。插件配置包括 `federated_server_address`、`federated_world_size`、`federated_rank` 和可选 TLS 证书/密钥路径。

Global API 通过 `GlobalCommGroup()`、`GlobalCommGroupInit()`、`GlobalCommGroupFinalize()` 管理线程局部的默认通信组。初始化和结束时所有 worker 必须保持一致的生命周期；Finalize 会关闭 GPU communicator（若已创建）和 host communicator。

---

## 4. 初始化、一次 collective 与关闭的执行流程

### 4.1 Rabit/TCP 初始化

Rabit 是核心默认 worker 间通信路径。简化流程如下：

1. worker 连接 tracker，交换任务 ID、世界规模/身份等启动信息。
2. worker 开启监听 socket，并向 tracker 注册 worker 端口和错误监听端口。
3. tracker 确定 `world` 与 rank 排列，向 worker 返回 bootstrap peer 信息。
4. `ConnectWorkers` 先用 bootstrap ring 邻居交换 hostname/端口，再建立最终稀疏连接：ring 邻居加上 rank 0 根的 binomial-tree 邻居。这样每个 worker 不需要与所有其他 worker 建立 TCP 连接，连接规模约为 O(log n)（并包含 ring 邻居）。
5. 建立 `Channel`，读写提交到 `Loop` 后台线程执行。算法通过 `Block()` 等待提交的阶段完成。

worker 之间的控制操作由 `protocol.h` 定义；tracker 处理启动、关闭、错误和打印等命令。`RabitComm::Shutdown()` 先完成 barrier/block，再通知 tracker、清理 channel、通知本地错误线程退出。

### 4.2 CPU 一次 Allreduce

默认 `Coll::Allreduce` 在 `coll.cc` 中将 dtype 分发为 C++ 类型，将 `Op` 转为逐元素函数，再调用 `cpu_impl::RingAllreduce`：

1. 若 `world == 1` 或数据为空，直接成功。
2. 将数组按 rank 数切分。worker 数大于元素数时，使用 small 路径：环形 Allgather 收集每个 rank 的完整输入副本，然后在本地逐段归约。
3. 一般情况使用 ring reduce-scatter：每轮向下一个 rank 发送一个分段，从上一个 rank 接收另一分段并逐元素累加；`world - 1` 轮后每个 rank 拥有已归约的一个分段。
4. 再进行 ring Allgather，把已归约分段传播到每个 worker。
5. 在通信阶段用 `Block()` 等待异步 socket 操作结束。

Reduce-scatter + Allgather 能把较大数组分摊到环上的多个 rank 处理，避免每个 worker 先收齐全部数据再由单点归约。分段按元素大小对齐；最后一段允许因整除取整而稍大。

### 4.3 CPU Broadcast 与 Allgather

- Broadcast 使用 rank 0 为根的 binomial tree。非零 root 时先沿 tree 将数据 relay 到 rank 0，再从 rank 0 广播。树的每轮传播距离翻倍，通常需要 O(log n) 阶段；非根 rank 先从 parent 收数据，再向自己的 child 转发。
- 固定长度 Allgather 使用 ring，每轮向 next 发送一段、从 prev 接收一段，传播所有 rank 的分段。
- 变长 Allgather 先得到每个 rank 的 byte size，计算 offsets 并复制本地分段，再通过 ring 逐段交换。另有逐 rank Broadcast 的变体，代码注释引用其算法来源；CPU `Coll` 会按 `AllgatherVAlgo` 选择。

### 4.4 CUDA/NCCL 一次 collective

NCCL 负责 GPU worker 间的设备缓冲区通信。CUDA communicator 初始化时：

1. 使用 host communicator 的 Allgather 交换每个 worker 的 GPU UUID，检查一个通信组内没有多个进程错误地使用同一设备。
2. rank 0 创建 NCCL unique ID，再通过 host collective Broadcast 发给所有 worker。
3. 每个进程用 rank/world/unique ID 创建 NCCL communicator，建立 NCCL stream 和基于 NCCL send/recv 的 `NCCLChannel`。

`NCCLColl` 将类型和运算映射到 NCCL。`AsyncLaunch` 在用户 CUDA stream 和 NCCL stream 之间插入 event 顺序，在线程池中调用 NCCL API，并检查异步错误/超时；必要时 abort communicator。最终同步/错误通过 `Block()` 和 `Result` 返回。此 stream 桥接很关键：否则 collective 可能在输入 kernel 尚未写完时读取数据，或调用者在输出可见前继续执行。

- 原生 NCCL Allreduce 支持的 max/min/sum 直接调用 `ncclAllReduce`。
- bitwise Allreduce 使用 NCCL Allgather，再在设备上运行自定义逐元素 kernel。
- Broadcast 将字节缓冲区作为 `ncclInt8` 广播。
- 固定 Allgather 从本 rank 在输入/输出区域中的段开始收集。
- 变长 Allgather 可用环形点对点路径或将每个 rank 的段作为 root 依次执行 grouped NCCL broadcast。

NCCL 符号可以通过 `NcclStub` 静态调用或按配置动态加载；stub 负责 API 错误转换、版本检查、异步错误查询和超时相关操作。新增 CUDA 通信后端时可以参考其生命周期/stream/error 模式，不应假定同步 CPU 代码可直接套用到设备指针。

### 4.5 Federated 路径

Federated 插件不开放 worker 之间的 `Channel` 点对点通信，而是通过 gRPC 调用联邦服务。每个 RPC 请求携带 sequence number、rank 和输入，服务端负责协调参与者并返回结果。`FederatedColl` 为四种 collective 实现 RPC；插件构建要求 gRPC/protobuf（见 `plugin/federated/README.md`）。

Federated CUDA wrapper 不使用 NCCL：它将设备缓冲区拷贝到 host vector，调用共享的 CPU FederatedColl，再把结果拷回设备。这个例子展示了后端适配可以先用可移植但有拷贝成本的 host staging 实现功能，再根据硬件/服务协议增加原生设备路径。

---

## 5. 后端实现对比

| 维度 | CPU/Rabit（默认） | CUDA/NCCL | Federated 插件 |
|---|---|---|---|
| 参与者建立方式 | tracker 协调 TCP bootstrap，worker 间直接连接 | 先复用 host communicator 交换 UUID/unique ID，再建立 NCCL communicator | 预先提供 server address、world size、rank，连接 gRPC 服务 |
| 实际数据路径 | host buffer，经 TCP peer channels | device buffer，经 NCCL stream/网络传输 | host buffer 经 gRPC 到服务端；CUDA 先 D2H、RPC、再 H2D |
| 点对点通信 | `Channel` + socket + `Loop` 异步 I/O | `NCCLChannel` 用 NCCL send/recv | 不支持 `Chan()`，collective RPC 是唯一通信路径 |
| 算法归属 | XGBoost CPU 代码：Ring Allreduce、ring Allgather、tree Broadcast | NCCL 原生算法；bitwise 和变长操作有 XGBoost 包装/自定义逻辑 | gRPC service 执行协调/归约，客户端序列化请求并复制结果 |
| 固定 Allreduce | 泛型 dtype + max/min/sum/bitwise，CPU 逐元素 reduction | NCCL 原生 max/min/sum；bitwise 用 Allgather + CUDA kernel | RPC 传 datatype 和 op，由 server 处理 |
| 设备上下文 | 无设备 stream；loop 的 Block 是主要完成边界 | 独立 NCCL stream，与用户 stream 通过 event 排序 | CUDA staging wrapper 依赖 CUDA stream；RPC 本身是主机侧同步调用 |
| 故障/同步 | socket Result、tracker error signal、timeout、关闭 barrier | NCCL async error 查询、timeout、abort、stream sync | gRPC status 转换为 Result；通过 sequence number 匹配调用轮次 |
| 构建/依赖 | 核心构建 | CUDA + NCCL 构建/运行时依赖 | `PLUGIN_FEDERATED=ON`，依赖 gRPC/protobuf |

CPU `Coll` 同时是通用 host 实现和有参考价值的后端适配基础：新 communicator 若提供与 `Comm`/`Channel` 兼容的点对点能力，通常可以直接复用 CPU collective 算法。反之，如果新服务只允许 RPC，不要伪造 peer `Channel`；像 Federated 一样覆写 `Coll` 的操作更合适。

---

## 6. 新增后端：先确定接入层，再最小化实现

“新后端”可能指新的**通信/集群传输**（例如新的 tracker、RPC 或消息总线），也可能指新的**设备侧 collective**（例如非 CUDA 加速器上的原生通信库）。先回答以下问题：

1. worker 如何得到 rank/world，如何发现/认证 peer 或服务端？
2. 是否允许任意 peer 点对点读写，还是只能调用服务端 collective？
3. 数据在 host 还是设备内存？传输能否直接读取设备指针？是否有异步 stream/queue？
4. 必须支持哪些 dtype、Op 和四种 collective？是否可以先用 CPU 实现或 host staging？
5. 错误、超时、取消、进程退出以及 collective 调用序号怎样传播？

### 6.1 可复用现有 CPU 算法：实现 `HostComm` / `Channel`

若新 transport 支持 worker 间点对点通信，建议实现一个 `HostComm` 子类：

- 填充有效的 `rank/world`、超时/重试和生命周期状态；实现 `IsFederated`、`LogTracker`、`Shutdown`，按需要实现 `SignalError`、`ProcessorName`。
- 建立 peer 通道并覆盖 `Chan(rank)` 或实现兼容的 `Channel`。确保所有算法需要的 peer 都存在；最简单的全连接可工作，但连接资源会随 world 增长。若复用当前 ring/tree CPU 算法，连接拓扑至少必须覆盖 ring 邻居和 binomial tree parent/children（`SparsePeers`）。
- 使 `SendAll`/`RecvAll` 的长度、错误语义正确；异步实现必须有明确的完成操作。`Block()` 应等待此前提交的操作，并在所有参与者一致的阶段返回可解释错误。
- 之后可先用默认 `Coll`：它已经实现 CPU Allreduce、Broadcast、Allgather 和 AllgatherV。该复用前提是 `Comm::Chan` 与算法的点对点假设兼容。

Rabit 初始化可以参考 `Comm::ConnectTracker`、`RabitComm::Bootstrap`、`ConnectWorkers` 和 `protocol.h`，但不要机械复制 Rabbit 特有的 tracker wire protocol；新后端应接入自己的服务发现和认证协议。

### 6.2 只能使用 RPC/集中式服务：覆写 `Coll`

若通信拓扑不允许 peer send/recv，沿用 `HostComm` 表示 world/rank、server handle 和关闭信息，再派生 `Coll` 覆写四个 collective。Federated 是模板：

- 请求必须带 rank 和防止不同 collective 轮次串线的 sequence number（或服务端认可的等价 ID）。
- 传入并验证 dtype、op、root、长度；对返回消息长度与调用方 buffer 严格校验。
- `Coll` 实例中的计数器若用于多线程，应明确线程安全与调用顺序保证；当前 Federated 的递增序号假定该实例按通信顺序使用。
- 将网络错误、服务错误、超时映射为 `Result`，避免静默返回部分结果；限制/配置最大消息大小。
- 不提供点对点语义时，让 `Chan()` 明确失败，防止 CPU 的 `AllreduceV` 等直接使用 channel 的算法被误用。需要支持此类 API 时，需额外提供基于 RPC 的实现或明确限制。

覆写某个 `Coll` 操作后，其他未覆写操作默认仍会走 CPU ring/tree 实现并使用 `Channel`。因此若 communicator 不支持 peer channel，必须覆写上层会调用的全部路径，不能只覆写训练常见的 Allreduce。

### 6.3 新设备通信库：增加设备 communicator 和 `Coll` 变体

如果新设备已有与 NCCL 类似的原生 collective 通信库（能在该设备上创建 rank/world communicator，并直接对设备 buffer 执行 collective），那么它正适合参考 CUDA/NCCL 的实现模式。**collective 操作本身不必重写 ring/tree 算法**：大多可以把 `Coll` 方法映射到原生库调用。适配的主要工作是把新设备和新库贯通 XGBoost 当前以 CPU/CUDA 为主的设备分发与数据生命周期。

当前代码的关键限制是：`DeviceOrd` 虽然已经有 SYCL 类型，但 `CommGroup::Backend()`/`Ctx()` 只在 `device.IsCUDA()` 时创建设备侧 backend/communicator；否则走 host 路径。`AllgatherV` 也以 `IsCUDA()` 选择 device span 和算法；`AllreduceV` 的设备特化明确要求 CUDA/NCCL。因此，若目标设备不是 CUDA，不能只增加一个 NCCL 风格的 `Coll` 子类就完成集成。需要检查并调整这些显式 CUDA 分支。

适配清单：

1. **确认设备基础设施是否已存在。** 若新设备已经能通过 `DeviceOrd`、`Context`、`TensorView` 和 `HostDeviceVector` 表示及分配，collective 不必重新实现设备系统；若没有，需先接入设备类型、ordinal/context、内存分配、主机/设备复制和构建支持。
2. **增加设备 communicator。** 类似 `NCCLComm`，从 host communicator 取得相同 rank/world，交换新库初始化所需的信息，并管理设备通信 handle。将 CUDA 专属的 `MakeCUDAVar` 工厂抽象/扩展为新设备可达的工厂或按设备类型分发，保证 host 与 device communicator 的创建、销毁顺序。
3. **增加设备 `Coll`。** 可参考 `NCCLColl`：实现四个方法，完成 dtype/Op 映射、原生库调用、异步错误转换、timeout/abort 和 `Result` 返回。原生库不支持的组合再考虑 fallback 或明确返回不支持。
4. **接入 `CommGroup` 和 API 分发。** `Backend(device)` 与 `Ctx(ctx, device)` 要能返回新设备实现；调整 `AllgatherV` 的 output buffer/algorithm 选择，避免把新设备数据当 host 指针。检查 `AllreduceV` 等独立设备特化是否要新增该后端实现或 fallback。
5. **适配执行队列和同步。** NCCL 用 CUDA event 将用户 stream 与 NCCL stream 排序。新设备库需要以其原生 queue/event/fence 实现同等保证：通信前输入已完成写入，操作返回时输出满足 API 可见性约定。同步库调用虽可先实现正确性，但可能损失异步性能。
6. **配置、构建和验证。** 增加新库的构建选项/依赖、配置选择和无库时诊断；测试真实多进程下不同 world、dtype/op、零长度与变长数据、非零 root、queue 顺序和故障处理。

如果设备类型和数据容器已由 XGBoost 其他部分支持，且通信库具有成熟 communicator、collective、queue 同步与错误查询 API，那么工作量通常是**中等、边界清楚**：实现 device communicator/`Coll`，改设备分发与少量硬编码分支，再补构建配置和多进程测试。相比“CUDA 上替换 NCCL”，新增设备仍会多出设备 context、buffer 路径和框架分发的适配，但不需要从零设计 collective 算法。若设备基础设施尚未接入，则工作量会明显扩大，设备系统和训练算法支持也会成为独立工作流。

### 6.4 接入配置、构建和生命周期

完整集成通常还包括：

1. 在 `CommGroup::Create(Json)` 增加配置选择和参数验证；需要可选依赖时用构建选项隔离实现与头文件，并更新相应 CMake 目标。
2. 为 host/device pair 实现工厂、共享资源所有权和 Finalize 顺序。GPU communicator 通常依赖 host 初始化阶段；销毁设备通道前必须先排空异步工作。
3. 为配置文档说明 rank/world 来源、地址格式、认证、环境变量/JSON 优先级、超时和依赖安装。
4. 提供缺失依赖和后端未编译时清晰的诊断，而不是链接错误或空指针失败。
5. 考虑 world=1、空 buffer、零长度分段、非二次幂 world、非零 broadcast root、超大消息、重复初始化/Finalize 和网络失败。

---

## 7. 新后端实现检查要点

### 7.1 API 与数据正确性

- 全 rank 以相同次序调用 collective；在进入调用前检查参数的一致性可减少难诊断的等待。
- 明确计数的单位：`Coll` 缓冲区长度是字节；`AllgatherV::sizes/recv_segments` 也是字节偏移；类型化 API 的元素数必须正确换算成字节。
- 检查 dtype 与 op 的合法组合、整数/浮点语义、溢出、归约结合性以及是否允许重排。并行 sum 的浮点结果可能因运算顺序不同而有微小差异。
- Allgather 输入/输出布局要符合 rank 分段约定；AllgatherV 必须保证 offsets 单调、末尾等于总字节数，空段不造成无效访问。
- `root` 必须在 `[0, world)`。非 root 的 broadcast 输出要完整覆盖；不要只更新返回长度的一部分而不验证。
- `Span` 不拥有内存；跨线程/异步提交时要保证底层缓冲区活到操作完成。

### 7.2 同步、错误与资源管理

- Collective 的网络成功不必然意味着设备 stream 上的数据已经可见；把 API 返回契约写清楚并实现 stream/queue event 依赖。
- 一侧失败后，其他 rank 不能无限等待。超时、取消、错误通知和 communicator abort 要能打断同一轮其他 worker。
- 每个异步任务都要在释放 channel、stream、buffer 前完成或可靠取消。析构顺序应先排空工作，再销毁 channel，再释放底层 communicator/库句柄。
- 区分错误的原始来源（系统 socket、RPC status、GPU runtime、collective library），保留上下文信息，避免转换错误时丢失根因。
- 一个通信组复用多个线程/设备时，验证 sequence counter、handle、stream 和 communicator 是否允许并发；必要时加锁或限制调用约束。

### 7.3 性能和拓扑

- TCP ring 算法依赖 ring 邻居；Broadcast/AllreduceV 依赖 binomial tree peer。连接拓扑必须覆盖实现需要的边。
- ring 对大消息带宽利用较好，但有多轮链式阶段；树的阶段数较少，但根/中间节点负载不同。不要只看单次 API 延迟，应按消息尺寸、world、跨机/机内拓扑测量。
- 设备 host staging 会产生 D2H/H2D 拷贝和同步成本；正确性可用它打通，性能路径可后续引入原生设备 collective。
- NCCL 的调用和 CUDA stream 有线程/设备上下文约束；正确设置设备、处理多个 GPU UUID、选择 communicator stream 并桥接用户 stream。
- 对消息尺寸、RPC 最大接收长度、整数乘法溢出及累计 offset 做边界检查。

### 7.4 测试策略

以现有 `tests/cpp/collective/` 为样板，至少覆盖：

- Allreduce 的每个支持 dtype/op、单 worker、多 worker、元素数小于 world、空输入及 bitwise 浮点拒绝。
- Broadcast 的 root=0 和非零 root、不同消息大小。
- 固定 Allgather 的 rank 数据排列，以及 AllgatherV 的不同长度、空段和 segments 边界。
- 多轮调用顺序、worker 错误/超时、Finalize 和重复初始化等生命周期场景。
- 后端专属：RPC 断连/服务错误/sequence mismatch；设备后端 stream 先写后通信、通信后读、异步错误和多设备初始化。
- 与 CPU 参考实现对照。分布式测试需以多个进程运行；只测单进程无法验证协议、rank 次序、死锁和跨进程数据一致性。

---

## 8. 关键结论

1. Collective 是训练 worker 之间有固定输入输出和同步语义的协作操作；理解 rank/world、数据布局和所有参与者的调用顺序是读懂实现的基础。
2. XGBoost 的核心扩展边界是 `Comm`（成员与传输）和 `Coll`（操作实现）。`CommGroup` 按设备选择二者，并在 host 与设备 communicator 间建立对应关系。
3. 对支持 peer 点对点的 host 传输，新增 `HostComm/Channel` 后通常能直接复用默认 CPU ring/tree `Coll`；对 RPC-only 服务，应覆写 `Coll`，不能依赖默认 channel 算法。
4. 对新设备后端，应复用类型化模板与公共 API，在设备层实现 communicator/stream/Coll。host staging 是可行的功能性起点；原生设备通信需要额外处理设备指针、异步 stream、错误和资源生命周期。
5. 能否“新增一个后端类”不是唯一工作：配置工厂、构建选项、启动协议、同步/失败语义、操作覆盖范围、生命周期和多进程测试共同决定适配是否完整。
