# XGBoost 项目深度调研分析

> 代码版本：XGBoost 3.4.2（`include/xgboost/version_config.h`）
>
> 分析对象：`/home/cod/projects/xgboost`
>
> 目标读者：没有 XGBoost 背景、但具备基本编程与机器学习概念的工程师；也适合希望理解其架构、二次开发或适配新硬件的读者。

---

## 目录

- [0. 阅读指南：三句话认识 XGBoost](#0-阅读指南三句话认识-xgboost)
- [1. XGBoost 是什么](#1-xgboost-是什么)
- [2. 算法原理：从决策树到梯度提升](#2-算法原理从决策树到梯度提升)
- [3. 功能特性全景](#3-功能特性全景)
- [4. 总体技术架构](#4-总体技术架构)
- [5. 代码模块划分](#5-代码模块划分)
- [6. 核心数据结构与接口设计](#6-核心数据结构与接口设计)
- [7. 系统执行流程](#7-系统执行流程)
- [8. 多硬件适配架构](#8-多硬件适配架构)
- [9. 如何适配新的加速硬件](#9-如何适配新的加速硬件)
- [10. 关键参数与调优逻辑](#10-关键参数与调优逻辑)
- [11. 工程质量保障](#11-工程质量保障)
- [12. 总结](#12-总结)
- [附录 A：源码阅读路线](#附录-a源码阅读路线)
- [附录 B：核心文件地图](#附录-b核心文件地图)
- [附录 C：术语表](#附录-c术语表)

---

## 0. 阅读指南：三句话认识 XGBoost

1. **XGBoost 是一个“梯度提升树（GBDT）”的高性能实现**：它把很多棵小决策树串行地叠加起来，每一棵新树都专门去修正前面所有树留下的预测误差。
2. **它的核心不是“发明了新模型”，而是把模型训练做成了工业级系统**：用二阶梯度、正则化、直方图近似、并行化、GPU、分布式、外存等技术，把训练速度和精度同时推到很高。
3. **它的代码架构是“接口 + 注册工厂 + 多后端”**：`Learner` 负责训练主流程，`GradientBooster` 决定用树还是线性模型，`TreeUpdater` 决定树怎么长，`Predictor` 决定怎么预测，`DMatrix` 决定数据怎么存，`Context/DeviceOrd` 决定在哪个硬件上跑。

如果你只记住一句话：**XGBoost = 梯度提升算法 + 工程化系统架构 + 多硬件后端**。

---

## 1. XGBoost 是什么

### 1.1 一句话定义

XGBoost（eXtreme Gradient Boosting）是一个开源的、分布式的、可移植的梯度提升决策树库，主要用于表格数据的分类、回归、排序、生存分析等任务。

官方 README 的定位是：

> An optimized distributed gradient boosting library designed to be highly **efficient**, **flexible** and **portable**.

即：**高效、灵活、可移植**。

### 1.2 它解决什么问题

在表格数据（如风控、广告点击率、推荐排序、销量预测、生物信息）场景中，深度神经网络并不总是最优；梯度提升树往往能以更小的调参成本获得很强的效果。XGBoost 解决的核心问题是：

- **精度**：通过二阶泰勒展开、正则化、缺失值处理、类别特征、单调约束等，获得很强的拟合能力。
- **速度**：通过直方图分桶、特征并行、行并行、GPU 加速，把训练时间压到可接受范围。
- **规模**：通过分布式通信（TCP/NCCL）和外存（external memory），支持单机内存放不下的数据。
- **可移植**：同一套 C++ 核心，向上提供 C、Python、R、JVM、Ruby、Julia 等接口；向下支持 CPU、CUDA GPU、SYCL 设备。

### 1.3 与“普通决策树/随机森林”的区别

| 维度 | 单棵决策树 | 随机森林 | 梯度提升树（XGBoost） |
|---|---|---|---|
| 树的生成方式 | 一次建一棵 | 多棵独立并行 | 多棵串行叠加，后一棵修正前一棵 |
| 偏差/方差 | 高方差 | 降低方差 | 同时降低偏差和方差 |
| 训练目标 | 纯度/信息增益 | 自助采样 + 随机特征 | 对损失函数做二阶近似并加正则 |
| 典型效果 | 弱 | 稳 | 通常更强，但更依赖调参 |

### 1.4 适用与不适用

**适合**：

- 中小规模到大规模表格数据；
- 特征有缺失值、类别值、稀疏值；
- 需要可解释性（特征重要性、SHAP）；
- 需要分布式/GPU/外存训练；
- 需要把模型部署到不同语言和平台。

**不适用或需谨慎**：

- 图像、语音、自然语言等非结构化数据（通常深度学习更合适）；
- 需要在线增量学习且数据分布快速变化的场景（XGBoost 支持继续训练，但不是流式在线学习框架）；
- 对训练过程有严格可微、端到端梯度要求的场景。

---

## 2. 算法原理：从决策树到梯度提升

这一节不假设读者了解 XGBoost，但假设读者知道“监督学习”和“损失函数”的基本概念。

### 2.1 监督学习与决策树

监督学习的目标是：给定输入特征 $x_i$，预测目标 $y_i$。

决策树把输入空间划分成若干区域，每个区域给一个预测值。对于回归树，叶子节点存一个实数分数；对于分类，叶子分数经过变换后得到概率。

一棵树可以写成函数 $f(x)$。树的“结构”决定样本落到哪个叶子，“叶子权重”决定输出多少分。

### 2.2 树集成：把很多弱树叠加成强模型

XGBoost 的模型是 $K$ 棵树的加性集成：

$$
\hat{y}_i = \sum_{k=1}^{K} f_k(x_i), \quad f_k \in \mathcal{F}
$$

其中 $\mathcal{F}$ 是所有可能的回归树。每棵树只贡献一点点，合起来就很强。

### 2.3 加法训练：一棵一棵地加

直接同时优化所有树非常困难。XGBoost 采用**加法训练（additive training）**：

$$
\hat{y}_i^{(t)} = \hat{y}_i^{(t-1)} + f_t(x_i)
$$

第 $t$ 轮时，前面 $t-1$ 棵树已经固定，只学习新树 $f_t$。

### 2.4 目标函数：损失 + 正则

XGBoost 的目标函数是：

$$
\text{obj} = \sum_{i=1}^{n} l(y_i, \hat{y}_i) + \sum_{k=1}^{K} \Omega(f_k)
$$

其中正则项为：

$$
\Omega(f) = \gamma T + \frac{1}{2}\lambda \|w\|^2 + \alpha \|w\|_1
$$

- $T$：叶子数，控制树复杂度；
- $w$：叶子权重；
- $\lambda$：L2 正则；
- $\alpha$：L1 正则；
- $\gamma$：每增加一个叶子所需的最小损失下降。

正则项是 XGBoost 相比早期 GBDT 的重要改进：它直接惩罚模型复杂度，降低过拟合。

### 2.5 二阶泰勒展开：为什么 XGBoost 用一阶和二阶梯度

把损失函数在当前预测 $\hat{y}^{(t-1)}$ 处做二阶泰勒展开：

$$
\text{obj}^{(t)} \approx \sum_{i=1}^{n}
\left[
g_i f_t(x_i) + \frac{1}{2} h_i f_t^2(x_i)
\right]
+ \Omega(f_t) + \text{constant}
$$

其中：

$$
g_i = \frac{\partial l(y_i, \hat{y}_i^{(t-1)})}{\partial \hat{y}_i^{(t-1)}},
\quad
h_i = \frac{\partial^2 l(y_i, \hat{y}_i^{(t-1)})}{\partial (\hat{y}_i^{(t-1)})^2}
$$

一阶梯度 $g_i$ 表示“预测应该往哪个方向调整”，二阶梯度 $h_i$ 表示“调整的曲率/置信度”。使用二阶信息让 XGBoost 对损失函数的近似更准确，也让叶子权重有闭式解。

### 2.6 叶子权重与分裂增益

对于某个叶子，记样本集合为 $I$，定义：

$$
G = \sum_{i \in I} g_i, \quad H = \sum_{i \in I} h_i
$$

在忽略 L1 时，最优叶子权重为：

$$
w^* = -\frac{G}{H + \lambda}
$$

加入 L1 时使用软阈值：

$$
w^* = -\frac{\text{sign}(G)\max(|G|-\alpha, 0)}{H+\lambda}
$$

对应的最优目标值为：

$$
-\frac{1}{2}\frac{G^2}{H+\lambda} + \gamma T
$$

因此，一次分裂带来的增益为：

$$
\text{Gain} =
\frac{1}{2}
\left[
\frac{G_L^2}{H_L+\lambda}
+
\frac{G_R^2}{H_R+\lambda}
-
\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}
\right]
- \gamma
$$

只有 Gain > 0 且满足 `min_child_weight` 等约束时才分裂。

> 代码对应：`src/tree/param.h` 中的 `CalcWeight`、`CalcGain`；`src/tree/split_evaluator.h` 中的 `CalcSplitGain`。代码里通常省略了公式中的 $1/2$ 常数，因为不影响比较。

### 2.7 缺失值、类别特征与约束

- **缺失值**：XGBoost 在分裂时学习“默认方向”（default left/right），缺失样本自动走默认分支。这比简单填充更灵活。
- **类别特征**：支持 one-hot 分裂和 partition 分裂（把类别排序后切成两组），由 `max_cat_to_onehot`、`max_cat_threshold` 控制。
- **单调约束**：可指定某些特征对预测值的单调方向，分裂时通过上下界约束叶子权重实现。
- **交互约束**：限制哪些特征可以出现在同一棵树的路径上。
- **采样**：行采样 `subsample`、列采样 `colsample_bytree/bylevel/bynode`；还支持基于梯度的采样（gradient_based）。

### 2.8 三种建树方法

XGBoost 支持三种 `tree_method`：

| 方法 | 核心思想 | 优点 | 缺点 |
|---|---|---|---|
| `exact` | 枚举每个特征的所有真实取值找最优分裂 | 精度高 | 慢，难并行/分布式/外存 |
| `approx` | 每轮用全量数据做分位数草图，再在草图桶上找分裂 | 比 exact 快，支持分布式 | 每轮要重新 sketch |
| `hist` | 训练前做一次全局分位数草图，之后所有节点复用 | 最快，内存省，支持外存/GPU | 精度依赖 `max_bin` |

`hist` 是 2.0 之后的默认方法。它把连续特征离散成最多 `max_bin`（默认 256）个桶，之后所有直方图统计都在整数桶上进行。

### 2.9 并行、近似与分布式

- **特征并行**：不同线程/设备处理不同特征的分裂候选。
- **行并行**：不同线程处理不同样本，构建直方图时做局部累加再合并。
- **分布式**：每个 worker 持有一部分行，局部建直方图后通过 allreduce 合并梯度统计。
- **外存**：数据分页缓存在磁盘/主机内存，按需预取，避免一次性载入。

### 2.10 预测与可解释性

训练完成后，预测就是把样本分别送进每棵树，落到叶子，累加叶子分数，再加上 `base_score`，最后按目标函数做反变换（如 sigmoid）。

XGBoost 还支持：

- `pred_leaf`：输出每棵树的叶子索引；
- `pred_contribs`：输出 SHAP 特征贡献；
- `pred_interactions`：输出 SHAP 交互值；
- `iteration_range`：只用模型的一部分树预测；
- `inplace_predict`：不构造 DMatrix，直接对内存数组预测。

---

## 3. 功能特性全景

| 类别 | 能力 | 关键实现 |
|---|---|---|
| 任务 | 回归、二分类、多分类、排序、生存分析、分位数/期望分位数回归 | `src/objective/` |
| 模型 | 梯度提升树、DART、线性模型（已弃用）、随机森林风格 | `src/gbm/` |
| 建树 | exact / approx / hist；depthwise / lossguide | `src/tree/` |
| 数据 | 稠密/稀疏/CSR/CSC/列式/迭代器/外存 | `src/data/`、`src/data/adapter.h` |
| 缺失值 | 自动学习默认方向 | `src/tree/`、`src/predictor/` |
| 类别特征 | one-hot / partition 分裂 | `src/common/categorical.h`、`src/tree/hist/` |
| 约束 | 单调约束、交互约束 | `src/tree/constraints.*`、`src/tree/split_evaluator.h` |
| 多目标 | 多输出树、vector leaf | `include/xgboost/multi_target_tree_model.h` |
| 解释性 | 特征重要性、SHAP、交互 SHAP | `src/predictor/interpretability/` |
| 分布式 | TCP、NCCL、Federated | `src/collective/`、`plugin/federated/` |
| 硬件 | CPU、CUDA、SYCL | `src/`、`plugin/sycl/` |
| 接口 | C API、Python、R、JVM、CLI | `include/xgboost/c_api.h`、各语言包 |
| 模型 IO | JSON / UBJSON、内存快照、模型切片 | `src/learner.cc`、`src/gbm/gbtree_model.cc` |
| 自定义 | 自定义目标、评估指标、回调、插件 | 注册宏 + `plugin/` |

---

## 4. 总体技术架构

### 4.1 分层架构图

```
┌─────────────────────────────────────────────────────────────────────┐
│ 语言绑定层                                                          │
│ Python (core.py / sklearn.py / dask)  R  JVM  CLI  Ruby  Julia      │
└───────────────────────────────┬─────────────────────────────────────┘
                                │ C API / JNI / .Call
┌───────────────────────────────▼─────────────────────────────────────┐
│ C API 层  src/c_api/                                                │
│ XGDMatrix*  XGBooster*  XGBoosterTrainOneIter  XGBoosterPredict*    │
│ 统一错误处理 API_BEGIN/API_END、线程本地返回缓冲、句柄管理            │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
┌───────────────────────────────▼─────────────────────────────────────┐
│ 训练编排层  Learner（src/learner.cc）                                │
│ Configure / UpdateOneIter / BoostOneIter / EvalOneIter / Predict     │
│ 组合 Objective + GradientBooster + Metric + Context                  │
└───────────────┬───────────────────────────────┬─────────────────────┘
                │                               │
┌───────────────▼──────────────┐  ┌─────────────▼─────────────────────┐
│ 目标函数层 ObjFunction        │  │ 模型层 GradientBooster             │
│ 回归/分类/排序/生存/分位数     │  │ gbtree / dart / gblinear            │
│ 产出 GradientPair(g,h)        │  │ DoBoost / PredictBatch / Slice      │
└──────────────────────────────┘  └───────┬─────────────────────────────┘
                                          │
                    ┌─────────────────────┼─────────────────────┐
                    │                     │                     │
        ┌───────────▼─────────┐ ┌─────────▼─────────┐ ┌─────────▼─────────┐
        │ TreeUpdater          │ │ Predictor          │ │ Metric             │
        │ 建树算法             │ │ CPU/GPU/SYCL       │ │ 评估指标           │
        │ hist/approx/exact    │ │ 预测/SHAP          │ │ rmse/logloss/auc   │
        └───────────┬─────────┘ └─────────┬─────────┘ └───────────────────┘
                    │                     │
        ┌───────────▼─────────────────────▼─────────────────────────────┐
        │ 数据层 DMatrix + MetaInfo                                      │
        │ SparsePage / GHistIndexMatrix / EllpackPage / CSC / 外存页      │
        └───────────┬───────────────────────────────────────────────────┘
                    │
        ┌───────────▼───────────────────────────────────────────────────┐
        │ 基础设施层                                                     │
        │ Context/DeviceOrd  HostDeviceVector  linalg  collective  JSON │
        │ 线程池/OpenMP  CUDA stream  日志  错误  缓存  序列化            │
        └───────────────────────────────────────────────────────────────┘
```

### 4.2 运行时对象关系

```
Learner
 ├── Context ctx_                 // 设备、线程、随机种子、全局配置
 ├── ObjFunction obj_             // 目标函数：把预测和标签变成梯度
 ├── GradientBooster gbm_         // 模型：gbtree / gblinear
 │    └── GBTree
 │         ├── GBTreeModel        // 树集合、tree_info、叶子权重
 │         ├── TreeUpdater[]      // 建树算法链，例如 grow_quantile_histmaker
 │         ├── Predictor          // cpu_predictor / gpu_predictor / sycl_predictor
 │         └── GBTreeTrainParam   // tree_method / updater / process_type
 ├── Metric[] metrics_            // 评估指标
 └── PredictionContainer          // 每个 DMatrix 的预测缓存
```

`DMatrix` 是数据容器，`MetaInfo` 存标签、权重、分组、特征名/类型等。训练时 `Learner` 从 `DMatrix` 取批次，交给 `TreeUpdater`。

### 4.3 关键设计模式

#### 4.3.1 注册工厂（Registry + Factory）

XGBoost 大量使用 `dmlc::Registry`，把“名字”映射到“构造函数”。例如：

```cpp
XGBOOST_REGISTER_TREE_UPDATER(QuantileHistMaker, "grow_quantile_histmaker")
    .describe("Grow tree using quantized histogram.")
    .set_body([](Context const* ctx, ObjInfo const* task) {
      return new QuantileHistMaker{ctx, task};
    });
```

运行时通过字符串创建：

```cpp
TreeUpdater::Create("grow_quantile_histmaker", ctx, &task);
```

好处：

- 新增算法只需注册，不需要改主流程；
- 插件可以在不修改核心代码的情况下扩展；
- 配置（`tree_method`、`updater`、`objective`、`metric`）可以完全由字符串驱动。

注册宏包括：

- `XGBOOST_REGISTER_TREE_UPDATER`
- `XGBOOST_REGISTER_GBM`
- `XGBOOST_REGISTER_PREDICTOR`
- `XGBOOST_REGISTER_OBJECTIVE`
- `XGBOOST_REGISTER_METRIC`
- `DMLC_REGISTER_PARAMETER`

#### 4.3.2 接口 + PImpl

- `DMatrix` 是抽象接口，具体实现有 `SimpleDMatrix`、`QuantileDMatrix`、`SparsePageDMatrix`、`DMatrixProxy`、`ExtMemQuantileDMatrix`。
- `EllpackPage` 用 PImpl 把 CUDA 细节藏在 `.cuh` 中，头文件不暴露 CUDA 类型。
- `HostDeviceVector` 用 PImpl 在 CPU/CUDA/SYCL 三套实现之间切换。

#### 4.3.3 设备分发（Dispatch）

`Context::DispatchDevice` 是运行时分发点：

```cpp
ctx->DispatchDevice(
    [] { return "grow_quantile_histmaker"; },   // CPU
    [] { return "grow_gpu_hist"; },             // CUDA
    [] { return "grow_quantile_histmaker_sycl"; } // SYCL
);
```

两参数版本在 SYCL 上会回退 CPU 并打印警告；三参数版本才真正支持 SYCL。

#### 4.3.4 HostDeviceVector：统一主机/设备内存

`HostDeviceVector<T>` 是 XGBoost 最重要的基础设施之一：

- 数据可以驻留在 host 或 device；
- 调用 `HostVector()` 会按需把数据拷回主机；
- 调用 `DevicePointer()` 会按需把数据拷到设备；
- 通过 `GPUAccess` 状态机维护一致性；
- CPU-only 构建时退化为 `std::vector`；
- CUDA 构建使用 `src/common/host_device_vector.cu`；
- SYCL 构建使用 `plugin/sycl/common/host_device_vector.cc`。

它让上层算法不必到处写 `cudaMemcpy`，是“同一套代码跑多设备”的关键。

### 4.4 构建与后端开关

顶层 `CMakeLists.txt` 的关键选项：

| 选项 | 作用 |
|---|---|
| `USE_CUDA` | 编译 CUDA 后端（要求 CUDA >= 12.9） |
| `USE_NCCL` | 分布式 GPU 通信 |
| `USE_NVCOMP` | GPU 稀疏数据压缩（实验） |
| `PLUGIN_SYCL` | 编译 SYCL 后端（需要 Intel oneAPI DPC++） |
| `PLUGIN_RMM` | RAPIDS 内存池 |
| `PLUGIN_FEDERATED` | 联邦学习 |
| `USE_OPENMP` | CPU 多线程 |
| `BUILD_STATIC_LIB` | 静态库 |

`src/CMakeLists.txt` 用 `GLOB_RECURSE` 收集 `.cc/.h`，`USE_CUDA` 时再收集 `.cu`；SYCL 时把部分目标函数从 CPU 源列表中移除，改由插件编译，并定义 `XGBOOST_USE_SYCL=1`。

---

## 5. 代码模块划分

### 5.1 顶层目录

```
xgboost/
├── include/xgboost/        # 公共 C++ 头文件（稳定接口）
├── src/                    # C++ 核心实现
│   ├── c_api/              # C API
│   ├── learner.cc          # 训练编排
│   ├── gbm/                # 梯度提升模型（gbtree/gblinear）
│   ├── tree/               # 建树算法、树模型、约束、分裂评估
│   ├── data/               # DMatrix、数据页、适配器、外存
│   ├── objective/          # 目标函数
│   ├── metric/             # 评估指标
│   ├── predictor/          # 预测与 SHAP
│   ├── collective/         # 分布式通信
│   ├── common/             # 基础设施：直方图、量化、线程、IO、JSON...
│   └── encoder/            # 类别特征编码
├── plugin/                 # 可选插件（SYCL、联邦学习、示例）
├── python-package/         # Python 绑定
├── R-package/              # R 绑定
├── jvm-packages/           # JVM/Scala/Spark/Flink 绑定
├── tests/                  # C++/Python/分布式/GPU/SYCL 测试
├── doc/                    # 文档
├── demo/                   # 示例
├── dmlc-core/              # 依赖：参数、注册、IO、线程
└── amalgamation/           # 单文件合并构建
```

### 5.2 核心模块职责

| 模块 | 主要类/文件 | 职责 |
|---|---|---|
| 训练编排 | `Learner`, `LearnerImpl`, `LearnerConfiguration`, `LearnerIO` | 参数配置、训练循环、评估、预测、模型 IO、切片 |
| 梯度提升 | `GradientBooster`, `GBTree`, `GBLinear` | 决定模型类型，组织建树/预测 |
| 树模型 | `RegTree`, `GBTreeModel`, `MultiTargetTree` | 节点、叶子权重、统计量、树集合 |
| 建树 | `TreeUpdater`, `QuantileHistMaker`, `ColMaker`, `GlobalApproxBuilder`, `GPUHistMaker` | 根据梯度构建树 |
| 分裂评估 | `HistEvaluator`, `TreeEvaluator`, `SplitEntry` | 计算增益、约束、缺失方向、类别分裂 |
| 数据 | `DMatrix`, `MetaInfo`, `SparsePage`, `GHistIndexMatrix`, `EllpackPage` | 数据存储、批次、元信息、量化索引 |
| 预测 | `Predictor`, `CPUPredictor`, `GPUPredictor`, `SYCL Predictor` | 遍历树、累加叶子、SHAP |
| 目标 | `ObjFunction` 及子类 | 计算一阶/二阶梯度、反变换、默认指标 |
| 指标 | `Metric` 及子类 | 评估预测质量 |
| 通信 | `Comm`, `Coll`, `CommGroup`, `Tracker` | 初始化、allreduce、broadcast、allgather |
| 基础设施 | `Context`, `HostDeviceVector`, `linalg`, `common/*` | 设备、内存、线性代数、直方图、线程、JSON |

### 5.3 注册与强制链接

静态库构建时，链接器可能丢弃“只注册但没被引用”的目标文件。XGBoost 用 `DMLC_REGISTRY_LINK_TAG` 强制链接：

```cpp
DMLC_REGISTRY_LINK_TAG(updater_quantile_hist);
DMLC_REGISTRY_LINK_TAG(updater_gpu_hist);   // 仅 CUDA
```

对应文件里用 `DMLC_REGISTRY_FILE_TAG(updater_quantile_hist);` 标记。

---

## 6. 核心数据结构与接口设计

### 6.1 DMatrix 与 MetaInfo

`DMatrix` 是数据抽象基类（`include/xgboost/data.h`），核心接口：

```cpp
class DMatrix {
 public:
  virtual MetaInfo& Info() = 0;
  virtual Context const* Ctx() const = 0;

  template <typename T> BatchSet<T> GetBatches();
  template <typename T> BatchSet<T> GetBatches(Context const*, BatchParam const&);
  template <typename T> bool PageExists() const;

  virtual DMatrix* Slice(common::Span<int32_t const> ridxs) = 0;
  virtual std::int32_t NumBatches() const;
  virtual std::vector<bst_idx_t> BatchPtr() const;
};
```

`MetaInfo` 存：

- `num_row_`、`num_col_`、`num_nonzero_`；
- `labels`、`weights_`、`base_margin_`；
- `group_ptr_`（排序任务）；
- `labels_lower_bound_`、`labels_upper_bound_`（生存分析）；
- `feature_names`、`feature_types`、`feature_weights`；
- 类别容器 `CatContainer`。

### 6.2 三种关键数据布局

XGBoost 的性能很大程度来自“按算法选择数据布局”。

#### 6.2.1 SparsePage（CSR）

```cpp
class SparsePage {
 public:
  HostDeviceVector<bst_idx_t> offset;  // 行偏移
  HostDeviceVector<Entry> data;        // (index, fvalue)
  size_t base_rowid;
};
```

用途：通用稀疏数据、精确算法、外部内存的源页。

#### 6.2.2 GHistIndexMatrix（CPU 直方图索引）

```cpp
class GHistIndexMatrix {
 public:
  RefResourceView<std::size_t> row_ptr;   // CSR 行偏移
  RefResourceView<std::uint8_t> data;     // 压缩后的 bin index
  Index index;                            // 支持 uint8/16/32
  RefResourceView<std::size_t> hit_count;
  HistogramCuts cut;                      // 每个特征的分桶边界
  bst_bin_t max_numeric_bins_per_feat;
  bst_idx_t base_rowid;
};
```

它把连续特征值映射成整数桶号，之后直方图统计只需累加 `GradientPair`。`Index` 会在稠密数据上把桶号压缩成 1/2/4 字节，显著省内存。

`HistogramCuts` 用 CSC 形式存每个特征的分桶边界：

```
cut_ptrs:   [0, 3, 7, 10, ...]   // 每个特征在 cut_values 中的起止
cut_values: [v0, v1, v2, ...]    // 分桶上界
```

#### 6.2.3 EllpackPage（GPU 直方图索引）

ELLPACK 是“每行固定步长”的稀疏格式，适合 GPU 并行访问。XGBoost 把量化后的 bin index 压缩存储，并用 `row_stride` 表示每行槽位数。

关键结构 `EllpackAccessorImpl`：

- `row_stride`：每行槽位数；
- `gidx_iter`：bin index 迭代器；
- `feature_segments`：特征到 bin 区间的映射；
- `gidx_fvalue_map`：bin 到特征值的映射；
- `feature_types`：数值/类别；
- `null_value_`：缺失值标记。

GPU 上 `GetBinIndex(ridx, fidx)` 通过二分查找或直接偏移定位 bin。

### 6.3 RegTree 与 GBTreeModel

#### 6.3.1 RegTree

`RegTree` 是标量叶子树；多目标时内部持有 `MultiTargetTree`（vector leaf）。

节点 `RegTree::Node` 的精巧设计：

```cpp
int32_t parent_;   // 最高位表示“是否左孩子”
int32_t cleft_;    // 左孩子，叶子时为 kInvalidNodeId
int32_t cright_;   // 右孩子
uint32_t sindex_;  // 特征索引，最高位表示 default_left
union Info {
  bst_float leaf_value;  // 叶子
  SplitCondT split_cond; // 内部节点的分裂阈值
} info_;
```

一个节点只有 20 字节左右，缓存友好。缺失方向、父子关系都塞进高位，减少内存。

`RTreeNodeStat` 存：

- `loss_chg`：分裂带来的损失下降；
- `sum_hess`：覆盖度（二阶梯度之和）；
- `base_weight`：叶子基础权重；
- `leaf_child_cnt`：已确定的叶子孩子数。

#### 6.3.2 GBTreeModel

```cpp
struct GBTreeModel : public Model {
  LearnerModelParam const* learner_model_param;
  GBTreeModelParam param;                 // num_trees, num_parallel_tree
  std::vector<std::unique_ptr<RegTree>> trees;
  std::vector<std::unique_ptr<RegTree>> trees_to_update;
  HostDeviceVector<bst_target_t> tree_info; // 每棵树属于哪个输出组
  std::vector<bst_tree_t> iteration_indptr; // 每轮对应哪些树
  std::vector<bst_float> weight_drop;       // DART 权重
  std::shared_ptr<CatContainer> cats_;
};
```

`iteration_indptr` 让“按 boosting 轮次切片”变得容易：第 `i` 轮对应 `trees[iteration_indptr[i]:iteration_indptr[i+1]]`。

### 6.4 五个核心接口

> 本节提供接口概览；六个核心头文件的逐项说明、关键数据结构和调用依赖见[核心接口源码解析](xgboost-core-interfaces.md)。

#### 6.4.1 Learner

`include/xgboost/learner.h`：

```cpp
class Learner : public Model, public Configurable, public dmlc::Serializable {
 public:
  virtual void Configure() = 0;
  virtual void UpdateOneIter(int iter, std::shared_ptr<DMatrix> train) = 0;
  virtual void BoostOneIter(int iter, std::shared_ptr<DMatrix> train,
                            GradientContainer* in_gpair) = 0;
  virtual std::string EvalOneIter(int iter, ...) = 0;
  virtual void Predict(std::shared_ptr<DMatrix> data, bool output_margin, ...) = 0;
  virtual void InplacePredict(std::shared_ptr<DMatrix> p_m, PredictionType type, ...) = 0;
  virtual Learner* Slice(bst_layer_t begin, bst_layer_t end, bst_layer_t step, ...) = 0;
};
```

它是用户面（C API/Python）唯一直接持有的训练对象。

#### 6.4.2 ObjFunction

```cpp
class ObjFunction : public Configurable {
 public:
  virtual void GetGradient(HostDeviceVector<float> const& preds,
                           MetaInfo const& info,
                           std::int32_t iter,
                           linalg::Matrix<GradientPair>* out_gpair) = 0;
  virtual const char* DefaultEvalMetric() const = 0;
  virtual void PredTransform(HostDeviceVector<float>*) const {}
  virtual void EvalTransform(HostDeviceVector<float>*) { ... }
  virtual void ProbToMargin(linalg::Vector<float>*) const {}
  virtual void InitEstimation(MetaInfo const&, linalg::Vector<float>*) const;
  virtual ObjInfo Task() const = 0;
  virtual bst_target_t Targets(MetaInfo const&) const;
};
```

关键点：

- 目标函数只负责“预测 + 标签 → 梯度”，不负责建树；
- `Task()` 返回 `ObjInfo`（回归/分类/排序/生存等），影响建树策略；
- `PredTransform` 负责把 margin 变成概率/类别；
- `InitEstimation` 负责估计 `base_score`（3.x 的 intercept）。

#### 6.4.3 GradientBooster

```cpp
class GradientBooster : public Model, public Configurable {
 public:
  virtual void DoBoost(DMatrix* p_fmat, GradientContainer* in_gpair,
                       PredictionCacheEntry* prediction, ObjFunction const* obj) = 0;
  virtual void PredictBatch(DMatrix* dmat, PredictionCacheEntry* out_preds,
                            bool training, bst_layer_t begin, bst_layer_t end) = 0;
  virtual void PredictLeaf(...) = 0;
  virtual void PredictContribution(...) = 0;
  virtual void PredictInteractionContributions(...) = 0;
  virtual void Slice(...) const;
};
```

`GBTree::DoBoost` 是训练核心：

1. 处理多目标/多分类分组；
2. 为每组创建新树；
3. 调用 `TreeUpdater::Update`；
4. 用新树的叶子索引更新预测缓存；
5. `CommitModel` 把新树加入模型。

#### 6.4.4 TreeUpdater

```cpp
class TreeUpdater : public Configurable {
 public:
  virtual void Configure(const Args& args) = 0;
  virtual void Update(tree::TrainParam const* param,
                      GradientContainer* gpair,
                      DMatrix* p_fmat,
                      common::Span<HostDeviceVector<bst_node_t>> out_position,
                      std::vector<RegTree*> const& out_trees) = 0;
  virtual char const* Name() const = 0;
  virtual bool CanModifyTree() const { return false; }
};
```

`out_position` 是每个样本最终落在哪个叶子（采样掉的样本用负数编码）。这个输出让 `GBTree` 能直接更新预测缓存，避免重新跑一遍所有树。

#### 6.4.5 Predictor

```cpp
class Predictor {
 public:
  virtual void PredictBatch(DMatrix* dmat, PredictionCacheEntry* out_preds,
                            gbm::GBTreeModel const& model,
                            bst_tree_t tree_begin, bst_tree_t tree_end = 0,
                            std::vector<float> const* tree_weights_override = nullptr) const = 0;
  virtual bool InplacePredict(std::shared_ptr<DMatrix> p_fmat, ...) const = 0;
  virtual void PredictLeaf(...) const = 0;
  virtual void PredictContribution(...) const = 0;
  virtual void PredictInteractionContributions(...) const = 0;
};
```

CPU/GPU/SYCL 各有一个实现，通过 `Predictor::Create("cpu_predictor"/"gpu_predictor"/"sycl_predictor", ctx)` 创建。

### 6.5 Context、DeviceOrd 与 HostDeviceVector

#### 6.5.1 DeviceOrd

```cpp
struct DeviceOrd {
  enum Type : std::int16_t {
    kCPU = 0,
    kCUDA = 1,
    kSyclDefault = 2,
    kSyclCPU = 3,
    kSyclGPU = 4
  } device{kCPU};
  bst_d_ordinal_t ordinal{CPUOrdinal()};  // CPU 为 -1
};
```

它被压成 32 位，方便放进 `linalg::TensorView` 等轻量视图。

#### 6.5.2 Context

`Context` 存：

- `device` 字符串与解析后的 `DeviceOrd`；
- `nthread`、`seed`、`seed_per_iteration`；
- `fail_on_invalid_gpu_id`、`validate_parameters`；
- 随机引擎 `rng_`；
- 惰性初始化的 `CUDAContext`；
- 容器 CPU 限额缓存。

`Context::DispatchDevice` 是后端分发的核心模板：

```cpp
template <typename CPUFn, typename CUDAFn>
decltype(auto) DispatchDevice(CPUFn&& cpu_fn, CUDAFn&& cuda_fn) const;

template <typename CPUFn, typename CUDAFn, typename SYCLFn>
decltype(auto) DispatchDevice(CPUFn&& cpu_fn, CUDAFn&& cuda_fn, SYCLFn&& sycl_fn) const;
```

### 6.6 接口契约表

| 接口 | 输入 | 输出 | 谁调用 | 典型实现 |
|---|---|---|---|---|
| `ObjFunction::GetGradient` | 当前预测、MetaInfo、迭代号 | `GradientPair(g,h)` 矩阵 | `LearnerImpl::UpdateOneIter` | `reg:squarederror`、`binary:logistic`、`rank:ndcg` |
| `GradientBooster::DoBoost` | DMatrix、梯度、预测缓存 | 新树 + 更新缓存 | `LearnerImpl` | `GBTree`、`GBLinear` |
| `TreeUpdater::Update` | 训练参数、梯度、DMatrix、输出位置 | 修改 `RegTree` | `GBTree::BoostNewTrees` | `grow_quantile_histmaker`、`grow_gpu_hist` |
| `Predictor::PredictBatch` | DMatrix、模型、树范围 | 预测值 | `GBTree::PredictBatchImpl` | `cpu_predictor`、`gpu_predictor` |
| `Metric::Evaluate` | 预测值、DMatrix | 标量指标 | `LearnerImpl::EvalOneIter` | `rmse`、`logloss`、`auc` |
| `DMatrix::GetBatches<T>` | Context、BatchParam | 批次迭代器 | 各算法 | `SparsePage`、`GHistIndexMatrix`、`EllpackPage` |

### 6.7 模型序列化

XGBoost 3.x 默认使用 **UBJSON**（`.ubj`），也支持 JSON（`.json`）。模型文档结构大致为：

```
{
  "version": [...],
  "learner": {
    "learner_train_param": {...},
    "learner_model_param": {...},
    "gradient_booster": {
      "name": "gbtree",
      "model": {
        "gbtree_model_param": {...},
        "trees": [...],
        "tree_info": [...],
        "iteration_indptr": [...]
      }
    },
    "objective": {...},
    "metrics": [...],
    "generic_param": {...}
  }
}
```

区分两种保存语义：

- **模型（model）**：只保存树、目标函数、必要参数，保证向后兼容；
- **内存快照（memory snapshot）**：保存完整训练状态，用于 checkpoint/pickle，不保证跨版本兼容。

`Learner::Slice` 可以在不重新训练的情况下按 boosting 轮次切出子模型。

---

## 7. 系统执行流程

### 7.1 从 Python 到 C++ 的调用链

以 `xgboost.train` 为例：

```
xgboost.train(params, dtrain, num_boost_round)
  └── training.train(...)
        ├── Booster(params, [dtrain])
        │     └── _LIB.XGBoosterCreate(...)
        └── for i in range(num_boost_round):
              bst.update(dtrain, i)
                └── _LIB.XGBoosterUpdateOneIter(handle, i, dtrain.handle)
                      └── LearnerImpl::UpdateOneIter(i, dtrain)
```

`python-package/xgboost/core.py` 用 `ctypes` 加载 `libxgboost`，所有 C 函数都通过 `_check_call` 检查返回值。

### 7.2 单轮训练时序

```
LearnerImpl::UpdateOneIter(iter, train)
  │
  ├── Configure()                       // 参数解析、创建 obj/gbm/metrics
  ├── FitIntercept(tparam, train)       // 首次训练估计 base_score
  ├── ValidateDMatrix(train, true)      // 校验行数、列数、标签
  ├── predt = prediction_container.Cache(train, device)
  │
  ├── PredictRaw(train, predt, training=true)
  │     └── GBTree::PredictBatch(...)
  │           └── Predictor::PredictBatch(...)
  │
  ├── GetGradient(predt->predictions, info, iter, &gpair)
  │     └── ObjFunction::GetGradient(...)
  │
  └── gbm_->DoBoost(train, &gpair, predt, obj)
        └── GBTree::DoBoost(...)
              ├── 对每个输出组：
              │     ├── InitNewTrees()          // 创建 RegTree
              │     ├── TreeUpdater::Update()   // 建树
              │     └── Predictor::PredictFromLeafIds() // 更新预测缓存
              └── CommitModel(new_trees)        // 加入 GBTreeModel
```

### 7.3 hist 建树内循环

`src/tree/updater_quantile_hist.cc` 的 `UpdateTree` 是核心：

```
UpdateTree(updater, p_fmat, p_tree, gpair)
  ├── updater->InitData(p_fmat, p_tree, gpair)
  │     ├── 遍历 GHistIndexMatrix 批次
  │     ├── 初始化 CommonRowPartitioner
  │     └── 初始化 MultiHistogramBuilder / HistEvaluator
  │
  ├── driver.Push(updater->InitRoot(...))
  ├── expand_set = driver.Pop()
  │
  └── while (!expand_set.empty()):
        ├── 对每个候选节点 ApplyTreeSplit()
        ├── 收集还能继续分裂的 valid_candidates
        ├── updater->UpdatePosition()        // 把行分到左右孩子
        ├── updater->BuildHistogram()        // 构建子节点直方图
        │     └── 常见优化：只建较小孩子，另一个用“父直方图 - 兄弟直方图”
        ├── updater->EvaluateSplits()        // 在直方图上找最优分裂
        ├── driver.Push(best_splits)
        └── expand_set = driver.Pop()
  │
  └── updater->LeafPartition()               // 输出每个样本的叶子索引
```

`Driver`（`src/tree/driver.h`）决定生长策略：

- `depthwise`：按层扩展，用优先队列按深度排序；
- `lossguide`：按损失下降最大优先扩展，类似 LightGBM。

### 7.4 直方图构建与“减法技巧”

对每个节点，理想做法是遍历该节点的所有样本累加梯度。但这样每个节点都要扫一遍数据，代价高。

XGBoost 的优化：

1. 先建父节点直方图；
2. 分裂后，只显式构建“样本较少”的孩子直方图；
3. 另一个孩子用 `父直方图 - 已建孩子直方图` 得到。

这叫 **subtraction trick**，能显著减少计算量。CPU 在 `MultiHistogramBuilder::BuildHistLeftRight` 中实现，GPU 在 `AssignNodes`/`BuildHist` 中实现，SYCL 在 `HistSynchronizer` 中实现。

### 7.5 预测流程

#### 7.5.1 批量预测

```
Booster.predict(data)
  └── XGBoosterPredictFromDMatrix
        └── Learner::Predict
              └── GBTree::PredictBatch
                    ├── 选择 Predictor（CPU/GPU/SYCL）
                    ├── InitOutPredictions（填充 base_score/base_margin）
                    └── Predictor::PredictBatch
                          └── 对每个样本、每棵树：
                                从根节点开始，按分裂条件走到叶子
                                累加 leaf_value * tree_weight
```

#### 7.5.2 原地预测

`inplace_predict` 不构造完整 DMatrix，而是用 `DMatrixProxy` 包装 NumPy/CuPy 数组，直接走 `InplacePredict`：

```
Booster.inplace_predict(X)
  └── XGBoosterPredictFromDense / FromCudaArray / FromColumnar
        └── Learner::InplacePredict
              └── GBTree::InplacePredict
                    └── Predictor::InplacePredict
```

优点：避免数据拷贝和 DMatrix 构造开销，适合在线推理。

#### 7.5.3 预测缓存

`PredictionContainer` 为每个 `DMatrix` 缓存预测值，并用 `version` 记录已累积的 boosting 轮数。训练时每加一棵树，只需把新树的叶子值加到缓存上，不必重跑全部树。

### 7.6 分布式训练流程

XGBoost 的分布式通信抽象在 `src/collective/`：

```
Worker 启动
  └── RabitComm(tracker_host, tracker_port, ...)
        ├── 连接 tracker
        ├── tracker 分配 rank / world
        ├── 建立 worker 间 TCP 通道
        └── 可选：为每个 GPU 创建 NCCL 通信器

训练时
  └── collective::Allreduce(ctx, data, Op::kSum)
        ├── CPU：Ring Allreduce（分片、散射归约、全收集）
        ├── GPU：NCCL Allreduce
        └── Federated：gRPC
```

`CommGroup` 做“通信器 + 集合操作”的双重分发：

- `Comm` 负责连接、rank、channel、错误信号；
- `Coll` 负责 Allreduce/Broadcast/Allgather；
- `CommGroup::Backend(device)` 根据设备选择 CPU 或 GPU 后端。

`Tracker` 的职责：

1. 初始化：收集 worker 地址，分配 rank；
2. 日志；
3. 错误传播：某个 worker 异常时通知其他 worker。

### 7.7 外部内存流程

`SparsePageDMatrix` 的责任链：

```
用户 DataIter（Python/C/R）
  → DMatrixProxy
    → SparsePageSource（磁盘缓存）
      → EllpackPageSource / GradientIndexPageSource
        → SparsePageDMatrix
          → 算法按批次取数据
```

关键设计：

- 写入缓存是顺序、阻塞的；
- 读取是异步的，默认预取 3 页；
- 数据不可变，返回 `const` 页；
- 通过 `BatchParam` 控制是否重新生成页；
- GPU 外存可以把缓存放在主机内存或磁盘。

### 7.8 C API 与语言绑定

C API 的约定：

- 所有函数返回 `int`，0 表示成功，-1 表示失败；
- 失败信息通过 `XGBAPISetLastError` 设置，Python 用 `XGBGetLastError` 读取；
- 句柄是 `void*`，实际指向 `std::shared_ptr<DMatrix>` 或 `Learner*`；
- 返回数组/字符串使用线程本地缓冲 `XGBAPIThreadLocalEntry`，避免调用者释放；
- `API_BEGIN()` / `API_END()` 宏统一捕获异常。

Python 绑定：

- `core.py`：`DMatrix`、`Booster`、`QuantileDMatrix`、`ExtMemQuantileDMatrix`；
- `training.py`：`train`、`cv`、回调、早停；
- `sklearn.py`：`XGBRegressor`、`XGBClassifier`、`XGBRanker`；
- `dask.py` / `spark`：分布式封装；
- `collective.py`、`tracker.py`、`federated.py`：分布式/联邦学习。

R 绑定通过 `.Call` 调用 C API；JVM 通过 JNI 调用 C API。

---

## 8. 多硬件适配架构

这是本项目的架构重点，也是“如果要适配新硬件应如何做”的基础。

### 8.1 设计目标

XGBoost 的多硬件适配不是“写一个通用 kernel 抽象层”，而是：

1. **同一套上层算法流程**：`Learner`、`GBTree`、`ObjFunction`、`Metric` 不关心底层设备；
2. **按设备选择实现**：在少数关键分叉点选择 CPU/CUDA/SYCL 的 `TreeUpdater`、`Predictor`、数据页、通信后端；
3. **统一内存抽象**：`HostDeviceVector` 隐藏主机/设备拷贝；
4. **统一数据抽象**：`DMatrix::GetBatches<T>` 让算法按需取 `SparsePage`/`GHistIndexMatrix`/`EllpackPage`；
5. **编译期 + 运行期双重开关**：编译期决定有哪些后端，运行期由 `device` 参数选择。

### 8.2 五个抽象层

| 层次 | 抽象 | CPU | CUDA | SYCL |
|---|---|---|---|---|
| 设备标识 | `DeviceOrd` | `kCPU` | `kCUDA` | `kSyclDefault/CPU/GPU` |
| 内存 | `HostDeviceVector` | `std::vector` | `device_vector` + cudaMemcpy | USM shared/device |
| 数据页 | `DMatrix::GetBatches<T>` | `SparsePage`/`GHistIndexMatrix` | `EllpackPage` | `GHistIndexMatrix`（设备版） |
| 建树 | `TreeUpdater` | `grow_quantile_histmaker` | `grow_gpu_hist` | `grow_quantile_histmaker_sycl` |
| 预测 | `Predictor` | `cpu_predictor` | `gpu_predictor` | `sycl_predictor` |
| 通信 | `Comm`/`Coll` | TCP Ring | NCCL | TCP（可扩展） |

### 8.3 设备选择与分发

#### 8.3.1 用户参数

```python
params = {
    "device": "cuda:0",       # 或 "cpu" / "sycl:gpu:0"
    "tree_method": "hist",
}
```

`Context::SetDeviceOrdinal` 解析字符串：

- `cpu` → `DeviceOrd::CPU()`
- `cuda` / `gpu` → `DeviceOrd::CUDA(0)`
- `cuda:N` / `gpu:N` → `DeviceOrd::CUDA(N)`
- `sycl` → `DeviceOrd::SyclDefault()`
- `sycl:cpu[:N]` → `DeviceOrd::SyclCPU(N)`
- `sycl:gpu[:N]` → `DeviceOrd::SyclGPU(N)`

#### 8.3.2 建树算法分发

`src/gbm/gbtree.cc` 的 `MapTreeMethodToUpdaters`：

```cpp
switch (tree_method) {
  case kAuto:
  case kHist:
    return ctx->DispatchDevice(
        [] { return "grow_quantile_histmaker"; },       // CPU
        [] { return "grow_gpu_hist"; },                 // CUDA
        [] { return "grow_quantile_histmaker_sycl"; }); // SYCL
  case kApprox:
    return ctx->DispatchDevice(
        [] { return "grow_histmaker"; },                // CPU
        [] { return "grow_gpu_approx"; });              // CUDA（SYCL 回退 CPU）
  case kExact:
    CHECK(ctx->IsCPU()) << "The `exact` tree method is not supported on GPU.";
    return "grow_colmaker,prune";
}
```

#### 8.3.3 预测器分发

`GBTree::GetPredictor` 根据 `ctx_->Device()` 和数据类型选择：

- CPU 数据 + CPU 上下文 → `cpu_predictor`；
- 设备数据（Ellpack/设备 SparsePage）+ CUDA → `gpu_predictor`；
- SYCL → `sycl_predictor`；
- 训练时如果预测缓存为空且已有树，可能故意用 CPU predictor 避免把数据拷到 GPU。

#### 8.3.4 其他分发点

- `ObjFunction` 的 CUDA 版本：`src/objective/*.cu`，通过 `#if defined(XGBOOST_USE_CUDA)` 和 `DispatchDevice` 选择；
- `Metric` 的 CUDA 版本：`src/metric/*.cu`；
- `SHAP`：`src/predictor/interpretability/shap.cu`；
- `InitOutPredictions`：`cuda_impl` / `sycl_impl`；
- `HostDeviceVector`：三套实现；
- `linalg`：CPU/CUDA/SYCL 的 `linalg_op`。

### 8.4 CPU 后端

CPU 后端是“基准实现”，特点：

- OpenMP 并行；
- `GHistIndexMatrix` 用 CSR + 可选压缩；
- `QuantileHistMaker` 用 `CommonRowPartitioner` 管理行分区；
- `HistEvaluator` 在 CPU 上枚举直方图桶；
- 支持 exact/approx/hist；
- 支持外存、分布式；
- 支持所有目标/指标/约束。

CPU 后端也是新硬件后端的“正确性参考”：任何新后端都应先与 CPU 结果对齐。

### 8.5 CUDA 后端

CUDA 后端是当前最成熟的加速后端，核心文件：

```
src/tree/updater_gpu_hist.cu          // GPU hist 主流程
src/tree/updater_gpu_hist.cuh         // 多目标 GPU hist
src/tree/gpu_hist/
  ├── histogram.cuh                   // 设备直方图存储与构建
  ├── feature_groups.cuh              // 特征分组，利用 shared memory
  ├── row_partitioner.cuh             // 行分区
  ├── evaluate_splits.cuh             // 分裂评估
  ├── quantiser.cuh                   // 梯度量化（float -> int64）
  ├── sampler.cuh                     // 行采样
  ├── expand_entry.cuh                // 扩展节点
  └── leaf_sum.cuh                    // 叶子梯度和
src/data/ellpack_page.cu              // ELLPACK 数据页
src/predictor/gpu_predictor.cu        // GPU 预测
```

关键优化：

1. **ELLPACK 数据布局**：每行固定步长，GPU 线程可以直接按地址访问，避免 CSR 的间接寻址。
2. **梯度量化**：把 `float` 梯度转成 `int64` 定点数，使原子加可复现且更快；`GradientQuantiser` 负责转换。
3. **FeatureGroups**：把特征分成若干组，使一组特征的直方图能放进 shared memory，减少全局内存原子操作。
4. **RowPartitioner**：用并行 scan 把行分到左右孩子，避免逐行分支。
5. **减法技巧**：只建较小孩子的直方图。
6. **确定性**：量化 + 固定归约顺序，尽量保证多次运行结果一致。
7. **外存**：`EllpackPageSource` 支持分页、预取、压缩。
8. **NCCL**：多 GPU 分布式 allreduce。

### 8.6 SYCL 后端

SYCL 后端是一个“插件式”的完整实现，适合作为新硬件适配的参考模板。

#### 8.6.1 目录结构

```
plugin/sycl/
├── device_manager.{h,cc}       // 枚举 SYCL 设备，创建 queue
├── device_properties.h         // 设备属性（sub-group 大小等）
├── context_helper.{h,cc}       // fp64 能力检测
├── data.h                      // USMVector、MemoryType
├── data/gradient_index.{h,cc}  // 设备版 GHistIndexMatrix
├── common/
│   ├── hist_util.{h,cc}        // 设备直方图、减法
│   ├── host_device_vector.cc   // SYCL 版 HostDeviceVector
│   ├── partition_builder.h     // 行分区
│   ├── row_set.h               // 行集合
│   ├── linalg_op.{h,cc}        // 线性代数
│   └── optional_weight.cc
├── tree/
│   ├── updater_quantile_hist.{h,cc}  // 注册 grow_quantile_histmaker_sycl
│   ├── hist_updater.{h,cc}           // 建树主循环
│   ├── hist_synchronizer.h           // 直方图同步（单机/分布式）
│   ├── hist_row_adder.h              // 直方图行分配
│   ├── hist_dispatcher.h             // kernel 分发
│   ├── split_evaluator.h             // 分裂评估
│   ├── expand_entry.h
│   └── param.h
└── predictor/
    ├── predictor.cc            // 注册 sycl_predictor
    └── node.h                  // 设备端树节点
```

#### 8.6.2 关键设计

- **USM（Unified Shared Memory）**：`USMVector<T, MemoryType::shared/on_device>` 封装 `sycl::malloc_shared` / `sycl::malloc_device`，用 `shared_ptr` 管理生命周期。
- **设备管理器**：`DeviceManager::GetQueue(DeviceOrd)` 按 `sycl`/`sycl:cpu`/`sycl:gpu` + ordinal 选择 queue；分布式时用 rank 作为设备序号。
- **fp64 回退**：如果设备不支持 `fp64`，自动把 `single_precision_histogram` 设为 true，或者把 `DeviceFP64()` 回退到 CPU。
- **直方图同步策略**：用策略模式分离“单机”和“分布式”：
  - `BatchHistSynchronizer`：单机，用减法技巧；
  - `DistributedHistSynchronizer`：分布式，先 allreduce 再减法。
- **行分配策略**：`BatchHistRowsAdder` / `DistributedHistRowsAdder` 分离单机和分布式的直方图行管理。
- **预测器**：把树节点压平成 `Node` 数组，kernel 里用 `BinarySearch` 或直接索引取特征值。

#### 8.6.3 SYCL 的局限

- 只实现了 `hist` 建树（`grow_quantile_histmaker_sycl`）；
- `approx` 会回退 CPU；
- 预测器不支持类别特征（代码里 `LOG(FATAL) << "Categorical features are not yet supported by sycl"`）；
- `sycl:cpu` 功能完整但性能不佳，主要用于测试；
- 需要 Intel oneAPI DPC++ 编译器。

### 8.7 通信后端

| 后端 | 文件 | 适用 |
|---|---|---|
| TCP Ring | `src/collective/allreduce.cc`、`allgather.cc`、`broadcast.cc` | CPU 分布式、无 NCCL 环境 |
| NCCL | `src/collective/nccl_stub.*`、`comm.cu`、`coll.cu` | 多 GPU 分布式 |
| Federated | `plugin/federated/` | 联邦学习，gRPC |

`Coll::MakeCUDAVar()` 是“CPU 通信器 → GPU 通信器”的转换点；`CommGroup` 懒初始化 GPU 后端。

### 8.8 适配能力矩阵

| 能力 | CPU | CUDA | SYCL |
|---|---|---|---|
| `hist` 建树 | ✅ | ✅ | ✅ |
| `approx` 建树 | ✅ | ✅ | ❌（回退 CPU） |
| `exact` 建树 | ✅ | ❌ | ❌ |
| 预测 | ✅ | ✅ | ✅ |
| SHAP | ✅ | ✅ | ⚠️（CPU 回退，不保证设备数据可用） |
| 类别特征 | ✅ | ✅ | ❌（预测器） |
| 多目标/vector leaf | ✅ | ✅ | 部分 |
| 外存 | ✅ | ✅ | ❌ |
| 分布式 | ✅ | ✅（NCCL） | 部分 |
| 自定义目标/指标 | ✅ | ✅（部分） | 部分 |

### 8.9 硬件后端横向比较

本项目当前实际提供三类执行后端：**CPU、CUDA GPU、SYCL 设备**。其中 SYCL 可以选择 GPU 或 CPU；后文的“SYCL”主要指 SYCL 后端路径，不意味着它只运行在 GPU 上。CUDA 与 SYCL 是需要相应工具链编译的可选后端，不是所有二进制包都会同时包含它们。

#### 8.9.1 总览

| 对比维度 | CPU | CUDA GPU | SYCL 设备 |
|---|---|---|---|
| 执行模型 | C++ + OpenMP，多线程共享内存 | CUDA kernel、线程块/warp、Thrust/CUB 等 | SYCL queue、kernel、sub-group、USM |
| 设备选择 | `device="cpu"` | `device="cuda"` 或 `cuda:N` | `device="sycl"`、`sycl:gpu[:N]`、`sycl:cpu[:N]` |
| 主要训练路径 | `hist`、`approx`、`exact` | `hist`、`approx`；不支持 `exact` | `hist`；`approx` 走 CPU 实现，`exact` 不支持 |
| 主要建树实现 | `grow_quantile_histmaker`、`grow_histmaker`、`grow_colmaker` | `grow_gpu_hist`、`grow_gpu_approx` | `grow_quantile_histmaker_sycl` |
| 训练数据表示 | 通用 CSR/SparsePage；hist 使用压缩 `GHistIndexMatrix` | GPU hist 使用压缩 ELLPACK 页面 | 设备版量化梯度索引，基于 SYCL USM |
| 内存管理 | 主机内存，`HostDeviceVector` 退化为 `std::vector` | 主机/设备双份或设备驻留，CUDA stream 与设备内存分配 | USM shared/device 内存；设备管理器维护 queue |
| 预测实现 | `cpu_predictor` | `gpu_predictor` | `sycl_predictor` |
| 类别特征 | 支持 | 支持 | 训练实现有类别处理路径，但 SYCL predictor 当前明确拒绝类别分裂模型 |
| 外部内存 | 支持 | 支持，GPU 数据页可分页/预取 | 当前不是 SYCL 后端的完整支持能力 |
| 分布式 | TCP collective | GPU collective 可通过 NCCL | SYCL updater 有分布式直方图同步路径；设备通信仍依赖现有 collective 接口，部署需验证具体组合 |
| 典型构建依赖 | C++ 编译器、OpenMP（视构建配置） | CUDA Toolkit（项目当前要求 CUDA >= 12.9）；NCCL 可选 | Intel oneAPI DPC++/`icpx`，`PLUGIN_SYCL=ON` |
| 定位 | 通用、兼容性基准、无专用设备依赖 | 当前主要的高性能 GPU 后端 | 面向 SYCL 生态的可选后端，功能面较窄 |

#### 8.9.2 CPU：通用基准后端

CPU 是默认后端，也是功能覆盖最广、最容易部署的路径。它使用 OpenMP 并行处理样本和特征，hist 路径把数据转成压缩的 bin 索引，按线程累加局部统计后合并。

**优势**：

- 不依赖 GPU 运行时和专用硬件，部署简单；
- `exact`、`approx`、`hist` 都有实现；
- 外存和数据迭代路径成熟，能处理内存放不下的数据；
- 适合小中型数据、服务端 CPU 部署，以及作为新后端的正确性参照。

**代价与限制**：

- 大规模直方图构建受 CPU 核心数、内存带宽和缓存影响；
- `exact` 虽枚举更细，但计算成本高，且不支持外存/分布式等扩展场景；
- CPU 多线程与宿主程序并行时需要管理线程数，避免过度订阅。

#### 8.9.3 CUDA GPU：高吞吐训练与推理后端

CUDA 后端是仓库中专门为 GPU 优化最完整的路径。训练时通常将量化数据放在 ELLPACK 页面上；kernel 并行构建直方图、分区样本和评估分裂。预测则由 `gpu_predictor` 执行，也可以用 `inplace_predict` 减少数据包装和拷贝。

**优势**：

- 对大批量 hist 训练和预测，可利用 GPU 的高并行度和带宽；
- ELLPACK、feature grouping、shared memory、梯度定点量化、并行 scan 等都是面向设备特性设计的优化；
- 支持 GPU 外存路径；结合 NCCL 可用于多 GPU 分布式训练；
- 目标函数、指标和 SHAP 中也存在 CUDA 实现。

**代价与限制**：

- 需要 CUDA 兼容设备、驱动和对应版本工具链；本仓库 CMake 要求 CUDA Toolkit >= 12.9；
- 小数据可能被主机到设备传输、启动 kernel 的开销抵消；
- 设备内存有限，数据格式、直方图缓存和批次策略会影响 OOM 风险；
- `tree_method="exact"` 不支持 GPU；
- 结果与 CPU 可能因浮点累加顺序、量化和并行归约而有微小差异。

#### 8.9.4 SYCL：可移植并行编程模型后端

SYCL 后端位于 `plugin/sycl/`，通过 `PLUGIN_SYCL=ON` 编译。它使用 `DeviceManager` 枚举设备并创建 queue，以 USM 管理共享/设备内存，自己的 hist updater 和 predictor 通过注册机制接入 XGBoost。

**优势**：

- 编程模型不限定 CUDA，理论上可运行于支持相应 SYCL 实现的设备；
- 在核心上层训练框架不变的情况下，能提供独立的 hist 建树和预测实现；
- 对理解如何把不同 kernel API 接入 `TreeUpdater`/`Predictor` 很有参考价值。

**代价与限制**：

- 需用 DPC++/`icpx` 编译，不能把它理解为无需厂商运行时的“通用后端”；
- 当前只直接选择 SYCL hist updater；`approx` 等路径会落到 CPU 实现；
- SYCL predictor 当前不支持含类别分裂的模型；SHAP、外存和其他功能不能仅凭“SYCL 设备可运行”就假定有设备原生加速；
- 设备 fp64 能力、USM 类型、sub-group 大小会影响实现路径和性能；
- SYCL CPU 设备可用于功能验证，但它不是 GPU 加速路径。

#### 8.9.5 如何选择

| 使用情形 | 推荐路径 | 原因 |
|---|---|---|
| 没有专用加速卡、数据量较小或需要最高兼容性 | CPU + `hist` | 构建部署简单，功能覆盖广 |
| 有 NVIDIA GPU，且数据/批次足以摊薄拷贝和 kernel 开销 | CUDA + `hist` | GPU hist 与相关预测/内存路径优化最完整 |
| 目标设备提供经过验证的 SYCL 工具链，且需求落在 SYCL 已支持范围内 | SYCL + `hist` | 复用 SYCL 后端；需先核对类别、外存、解释性等功能约束 |
| 训练可在 CPU/CUDA 完成，线上只需要快速预测 | 对应设备的 `inplace_predict` 或专用 Predictor | 避免为了推理而实现完整训练后端 |
| 多节点、多 GPU | 分布式框架 + CUDA/NCCL（或经验证的 collective 配置） | 通信库与设备绑定，需同时考虑网络和设备拓扑 |

性能不能只按设备峰值算力判断。实际速度还受数据稀疏度、特征数、`max_bin`、树深、批次大小、设备间数据搬运、内存容量和通信比例影响。建议用目标数据集分别测量数据构造、单轮训练、预测、峰值内存与端到端耗时。

### 8.10 现有架构的优点与局限

**优点**：

- 上层算法与设备解耦，新增后端不需要改 `Learner`/`GBTree` 主流程；
- 注册工厂让“按名字选择实现”非常自然；
- `HostDeviceVector` 和 `DMatrix::GetBatches<T>` 提供了统一的内存/数据抽象；
- SYCL 插件证明了“非 CUDA 后端”可以以插件方式接入。

**局限**：

- **没有统一的 kernel 编程模型**：CPU 用 OpenMP，CUDA 用 `.cu`，SYCL 用 `.cc` + `sycl::queue`，代码重复度高；
- **设备类型是枚举**：`DeviceOrd::Type` 是硬编码的，新增硬件要改核心头文件；
- **数据格式按后端分化**：CPU 用 `GHistIndexMatrix`，GPU 用 `EllpackPage`，SYCL 用设备版 `GHistIndexMatrix`；
- **分发点分散**：`MapTreeMethodToUpdaters`、`GetPredictor`、`ObjFunction`、`Metric`、`SHAP`、`HostDeviceVector` 都有各自的 `#if`/`DispatchDevice`；
- **构建期开关**：`XGBOOST_USE_CUDA`/`XGBOOST_USE_SYCL` 决定编译哪些代码，不能运行时动态加载任意后端（NCCL 除外）。

这决定了“适配新硬件”不是改一个文件，而是沿着这些扩展点系统性接入。

---

## 9. 如何适配新的加速硬件

假设你要让 XGBoost 跑在一种新的加速器上（例如某国产 GPU、NPU、FPGA 加速卡，或一个新的并行编程模型）。下面给出一条可执行的路线。

### 9.1 先做决策：三条路线

| 路线 | 适用 | 工作量 | 建议 |
|---|---|---|---|
| A. 硬件支持 SYCL | 新硬件有 SYCL 实现 | 小 | 直接复用 `PLUGIN_SYCL`，补设备选择/特性即可 |
| B. 新增独立后端 | 硬件有自有编程模型（如 CUDA-like、HIP、OpenCL） | 大 | 参考 SYCL 插件，新增 `plugin/<hw>/` |
| C. 只做推理 | 只需要在硬件上预测，不需要训练 | 中 | 只实现 `Predictor` + 数据页，训练仍用 CPU/GPU |

如果硬件厂商提供了 SYCL/oneAPI 支持，优先走 A；否则走 B。只做推理可以显著降低工作量。

### 9.2 总体路线图

```
1. 设备标识与参数解析
2. 构建系统与插件骨架
3. 内存/张量抽象
4. 数据格式（量化索引/页）
5. TreeUpdater（训练）
6. Predictor（推理）
7. Objective/Metric（可选）
8. 通信后端（分布式，可选）
9. 注册与分发接线
10. 正确性/性能/稳定性测试
```

下面逐步展开。

### 9.3 Step 1：扩展设备标识

当前 `DeviceOrd` 只有 CPU/CUDA/SYCL。新增硬件需要：

1. 在 `include/xgboost/context.h` 的 `DeviceOrd::Type` 增加枚举，例如 `kMyAccel = 5`；
2. 增加构造函数、`IsMyAccel()`、`Name()` 分支；
3. 在 `src/context.cc` 的 `MakeDeviceOrd` 中解析 `myaccel[:N]`；
4. 在 `Context` 增加 `IsMyAccel()`；
5. 注意 `static_assert(sizeof(DeviceOrd) == sizeof(std::int32_t))`，新增枚举不能破坏大小；
6. 如果新硬件支持 fp64，扩展 `Context::DeviceFP64()`。

示例：

```cpp
// include/xgboost/context.h
enum Type : std::int16_t {
  kCPU = 0,
  kCUDA = 1,
  kSyclDefault = 2,
  kSyclCPU = 3,
  kSyclGPU = 4,
  kMyAccel = 5,
};

[[nodiscard]] bool IsMyAccel() const { return device == kMyAccel; }
[[nodiscard]] static constexpr auto MyAccel(bst_d_ordinal_t ordinal) {
  return DeviceOrd{kMyAccel, ordinal};
}
```

```cpp
// src/context.cc
thread_local static std::regex pattern{
    "gpu(:[0-9]+)?|cuda(:[0-9]+)?|cpu|sycl(:cpu|:gpu)?(:-1|:[0-9]+)?|myaccel(:[0-9]+)?"};
```

> 注意：这是对核心头文件的修改，意味着新后端不是“纯插件”，而是与核心耦合。若希望零核心修改，需要先把 `DeviceOrd` 重构成可扩展的 `DeviceType` 注册表（这是一个更大的重构）。

### 9.4 Step 2：构建系统与插件骨架

参考 `plugin/sycl/CMakeLists.txt`：

```cmake
if(PLUGIN_MYACCEL)
  file(GLOB_RECURSE MYACCEL_SOURCES "myaccel/*.cc")
  add_library(plugin_myaccel OBJECT ${MYACCEL_SOURCES})
  target_include_directories(plugin_myaccel
    PRIVATE
    ${xgboost_SOURCE_DIR}/include
    ${xgboost_SOURCE_DIR}/dmlc-core/include)
  target_compile_definitions(plugin_myaccel PUBLIC -DXGBOOST_USE_MYACCEL=1)
  target_link_libraries(plugin_myaccel PUBLIC myaccel_runtime)
  target_sources(objxgboost INTERFACE $<TARGET_OBJECTS:plugin_myaccel>)
endif()
```

顶层 `CMakeLists.txt` 增加：

```cmake
option(PLUGIN_MYACCEL "Build with MyAccel support" OFF)
```

如果新后端需要替换 `HostDeviceVector` 实现，像 SYCL 那样在 `src/common/host_device_vector.cc` 中用 `#ifndef XGBOOST_USE_MYACCEL` 排除默认实现，并在插件里提供自己的实现。

### 9.5 Step 3：内存与张量抽象

新后端至少需要提供：

1. **设备内存分配/释放**：封装成类似 `USMVector` 或 `device_vector` 的 RAII 容器；
2. **主机↔设备拷贝**：同步/异步；
3. **`HostDeviceVector` 实现**：如果新后端要支持 `SetDevice`、`DevicePointer`、`HostVector` 自动同步；
4. **`linalg` 操作**：`linalg_op` 中的逐元素、矩阵乘法、reduce 等，至少实现训练/预测用到的子集；
5. **流/队列**：类似 `cuda_stream.h` / `sycl::queue`，支持异步执行和事件。

如果新后端只做推理，可以跳过 `HostDeviceVector` 的设备端实现，直接把数据拷到设备后用自定义 `Predictor`。

### 9.6 Step 4：数据格式

训练后端需要一种“量化后的数据页”，让建树算法能高效取 bin index。

有两种选择：

**选择 1：复用 `GHistIndexMatrix`**

- 如果新硬件能访问主机内存或统一内存，可以直接用 CPU 的 `GHistIndexMatrix`，把 `data`/`row_ptr`/`cut` 拷到设备；
- SYCL 就是这么做的：`plugin/sycl/data/gradient_index.h` 提供设备版 `GHistIndexMatrix`；
- 优点：复用 CPU 的量化逻辑，正确性容易保证；
- 缺点：CSR 式访问在 GPU 上不如 ELLPACK 高效。

**选择 2：自定义 ELLPACK 类格式**

- 如果硬件适合定长行访问，参考 `EllpackPage`；
- 需要实现 `GetBinIndex`、`GetFvalue`、`NumRows`、`NumFeatures` 等访问器；
- 需要处理缺失值、类别特征、压缩、外存分页。

无论哪种，都要让 `TreeUpdater` 能按批次取到新数据页。需要注意：`DMatrix::GetBatches<T>` 不是任意页面类型都能自动接入的开放注册接口；当前实现通过 `data.h` 中显式的模板特化和受保护虚函数分发到固定页面类型。新增页面类型通常还需要扩展 `DMatrix`/具体矩阵实现中的取页接口，或将数据转换/包装成已有页面类型。还要同步处理页面缓存、外存迭代、`PageExists<T>()` 和对应的批次迭代器。

### 9.7 Step 5：实现 TreeUpdater（训练）

这是工作量最大的部分。最小实现只需支持 `hist`：

```cpp
class MyAccelHistMaker : public TreeUpdater {
 public:
  explicit MyAccelHistMaker(Context const* ctx, ObjInfo const* task)
      : TreeUpdater{ctx}, task_{task} {}

  void Configure(const Args& args) override {
    param_.UpdateAllowUnknown(args);
  }

  void Update(tree::TrainParam const* param,
              GradientContainer* in_gpair,
              DMatrix* p_fmat,
              common::Span<HostDeviceVector<bst_node_t>> out_position,
              const std::vector<RegTree*>& trees) override {
    // 1. 把梯度搬到设备
    // 2. 初始化行分区
    // 3. 构建根直方图
    // 4. 循环：找最优分裂 -> 分裂 -> 更新行位置 -> 建子直方图
    // 5. 写回叶子权重和 out_position
  }

  char const* Name() const override { return "grow_myaccel_hist"; }
};
```

需要实现的子模块（可参考 SYCL 的拆分）：

| 子模块 | 作用 | 参考文件 |
|---|---|---|
| 直方图存储 | 每个节点的 `GradientPair` 数组 | `plugin/sycl/common/hist_util.h` |
| 直方图构建 | 遍历行，累加到 bin | `hist_updater.cc` 的 `BuildHist` |
| 直方图同步 | 单机减法/分布式 allreduce | `hist_synchronizer.h` |
| 行分区 | 按分裂条件把行分到左右 | `partition_builder.h`、`row_set.h` |
| 分裂评估 | 枚举 bin，算增益，处理缺失/类别/约束 | `split_evaluator.h` |
| 叶子权重 | 用 `CalcWeight` 算叶子值 | `src/tree/param.h` |
| 树扩展 | 调用 `RegTree::ExpandNode` | `include/xgboost/tree_model.h` |

**关键正确性点**：

- 直方图累加顺序会影响浮点结果；如果要确定性，使用定点量化（参考 CUDA 的 `GradientQuantiser`）或固定归约顺序；
- 缺失值方向必须和 CPU 一致；
- 类别特征的 one-hot/partition 逻辑必须和 CPU 一致；
- 单调约束/交互约束必须传给 `TreeEvaluator`；
- `out_position` 必须正确编码采样掉的样本（负数）。

### 9.8 Step 6：实现 Predictor（推理）

如果只做推理，这是核心。参考 `plugin/sycl/predictor/predictor.cc`：

```cpp
class MyAccelPredictor : public Predictor {
 public:
  void PredictBatch(DMatrix* dmat, PredictionCacheEntry* out_preds,
                    gbm::GBTreeModel const& model,
                    bst_tree_t tree_begin, bst_tree_t tree_end,
                    std::vector<float> const* tree_weights_override) const override {
    // 1. 把模型树压平成设备数组
    // 2. 把数据页搬到设备
    // 3. kernel：每个样本遍历每棵树，走到叶子
    // 4. 累加 leaf_value * tree_weight + base_score
  }

  bool InplacePredict(std::shared_ptr<DMatrix> p_fmat, ...) const override {
    // 可选：直接消费 NumPy/CuPy 数组
  }

  void PredictLeaf(...) const override;
  void PredictContribution(...) const override;
  void PredictInteractionContributions(...) const override;
};
```

预测器需要处理：

- 数值分裂：`fvalue < split_cond` 走左，否则走右；
- 缺失值：按 `default_left` 走；
- 类别分裂：查 bitset；
- 多分类/多目标：每棵树属于哪个 group；
- DART 权重：`tree_weights_override`；
- `iteration_range`：只遍历部分树；
- `base_score`/`base_margin` 初始化。

如果新硬件不支持 SHAP，可以只实现 `PredictBatch`，`PredictContribution` 回退 CPU（参考 `sycl_predictor` 持有 `cpu_predictor` 的做法）。

### 9.9 Step 7：Objective/Metric（可选）

大多数目标函数和指标在 CPU 上计算梯度/评估即可；只有数据量大时才需要设备端实现。

如果要实现设备端目标函数：

- 参考 `src/objective/regression_obj.cu`；
- 用 `ctx->DispatchDevice` 或 `#if defined(XGBOOST_USE_MYACCEL)` 分支；
- 保证 `GetGradient` 输出的 `GradientPair` 布局与 CPU 一致；
- 保证 `PredTransform`/`EvalTransform` 的反变换一致。

如果新后端只支持 `hist` 训练，目标函数可以继续用 CPU 计算梯度，再把梯度拷到设备；这会多一次拷贝，但实现简单。

### 9.10 Step 8：通信后端（分布式，可选）

单机训练可以跳过。分布式训练需要实现：

- `Comm`：连接、rank、world、channel；
- `Coll`：`Allreduce`、`Broadcast`、`Allgather`、`AllgatherV`；
- `CommGroup`：根据设备选择后端；
- 错误传播、超时、重试。

参考：

- CPU：`src/collective/allreduce.cc` 的 Ring Allreduce；
- GPU：`src/collective/coll.cu` + `nccl_stub`；
- 联邦：`plugin/federated/`。

新硬件如果有集合通信库（类似 NCCL），封装成 `Coll` 的子类即可；否则可以先用 TCP 把数据拷回主机做 allreduce（性能差但可用）。

### 9.11 Step 9：注册与分发接线

1. 注册 `TreeUpdater`：

```cpp
XGBOOST_REGISTER_TREE_UPDATER(MyAccelHistMaker, "grow_myaccel_hist")
    .describe("Grow tree using MyAccel histogram.")
    .set_body([](Context const* ctx, ObjInfo const* task) {
      return new MyAccelHistMaker{ctx, task};
    });
```

2. 注册 `Predictor`：

```cpp
XGBOOST_REGISTER_PREDICTOR(MyAccelPredictor, "myaccel_predictor")
    .describe("Make predictions using MyAccel.")
    .set_body([](Context const* ctx) { return new MyAccelPredictor(ctx); });
```

3. 修改 `MapTreeMethodToUpdaters`：

```cpp
case kHist:
  return ctx->DispatchDevice(
      [] { return "grow_quantile_histmaker"; },
      [] { return "grow_gpu_hist"; },
      [] { return "grow_quantile_histmaker_sycl"; },
      [] { return "grow_myaccel_hist"; });  // 需要扩展 DispatchDevice
```

4. 修改 `GBTree::GetPredictor`，增加 `IsMyAccel()` 分支，创建/返回 `myaccel_predictor_`。

5. 修改 `GBTree::Configure`，在 `#if defined(XGBOOST_USE_MYACCEL)` 下创建 `myaccel_predictor_`。

6. 如果目标函数/指标/SHAP 有设备实现，增加对应分发。

### 9.12 Step 10：测试与验收

最低测试矩阵：

| 测试 | 目的 |
|---|---|
| CPU vs 新硬件 训练结果对比 | 同一数据、同一参数，树结构/叶子值在容差内一致 |
| 单目标/多分类/多目标 | 覆盖不同输出形状 |
| 缺失值/类别特征 | 覆盖默认方向、one-hot/partition |
| 单调约束/交互约束 | 覆盖约束逻辑 |
| 采样（uniform/gradient_based） | 覆盖行采样 |
| 外存（如支持） | 分页、预取、缓存 |
| 分布式（如支持） | allreduce 正确性、多 worker |
| 预测/SHAP | 与 CPU 预测一致 |
| 确定性 | 多次运行结果一致 |
| 性能 | 与 CPU/GPU 对比，确认加速比 |
| 内存 | 大数据不 OOM |

建议先在 `tests/cpp/tree/` 加单元测试，再在 `tests/python/` 加端到端测试，最后在 `tests/test_distributed/` 加分布式测试。

### 9.13 代码骨架：一个最小后端

下面是一个“只支持 hist 训练 + 预测”的最小骨架，帮助你理解需要哪些文件：

```
plugin/myaccel/
├── CMakeLists.txt
├── device_manager.{h,cc}       // 设备枚举、queue/stream
├── memory.h                    // 设备内存 RAII
├── data/
│   └── gradient_index.{h,cc}   // 设备版量化索引
├── common/
│   ├── hist_util.{h,cc}        // 直方图
│   ├── partition_builder.h     // 行分区
│   └── host_device_vector.cc   // 可选
├── tree/
│   ├── updater_hist.{h,cc}     // TreeUpdater
│   ├── hist_updater.{h,cc}     // 建树循环
│   └── split_evaluator.h       // 分裂评估
└── predictor/
    └── predictor.cc            // Predictor
```

伪代码：

```cpp
// updater_hist.cc
void MyAccelHistMaker::Update(...) {
  auto d_gpair = ToDevice(in_gpair->Grad()->HostView());
  MyAccelHistUpdater updater{ctx_, param_, d_gpair, p_fmat};

  updater.InitData();
  auto root = updater.InitRoot();
  Driver<MyExpandEntry> driver{*param};
  driver.Push(root);

  while (true) {
    auto nodes = driver.Pop();
    if (nodes.empty()) {
      break;
    }
    updater.ApplySplits(nodes, p_tree);
    updater.UpdatePosition(nodes, p_tree);
    updater.BuildHistograms(nodes, p_tree);
    updater.EvaluateSplits(nodes, p_tree);
    driver.Push(updater.BestSplits());
  }

  updater.WriteLeafPositions(out_position);
}
```

### 9.14 常见坑

1. **浮点确定性**：GPU 原子加顺序不固定，结果可能每次不同。用定点量化或固定归约树。
2. **fp64 支持**：很多加速器只支持 fp32；直方图累加用 fp32 会掉精度，需要 `single_precision_histogram` 或分段累加。
3. **缺失值语义**：CPU 用 NaN 表示缺失，设备端要显式处理 `null_value`。
4. **类别特征**：one-hot 和 partition 的边界条件容易写错，务必用 CPU 结果对齐。
5. **数据布局**：CSR 在 GPU 上随机访问多，ELLPACK 更合适；不要直接照搬 CPU 的 `GHistIndexMatrix` 访问模式。
6. **内存池**：频繁分配/释放会拖慢训练；使用内存池/异步分配。
7. **流同步**：异步拷贝和 kernel 之间要正确同步，避免读到未完成的数据。
8. **分布式 rank/设备映射**：多 GPU/多卡时，rank 与设备 ordinal 的映射要明确。
9. **模型兼容性**：模型文件是设备无关的；不要在新后端里改变树结构/叶子值的语义。
10. **构建隔离**：新后端的头文件不要污染 CPU 编译；用 PImpl 和 `#if` 隔离。

### 9.15 工作量评估（经验值）

| 目标 | 工作量 | 说明 |
|---|---|---|
| 只做推理（`PredictBatch`） | 2–4 人周 | 需要数据页、树遍历、base_score、缺失值 |
| hist 训练 + 推理 | 2–4 人月 | 需要直方图、行分区、分裂评估、约束、采样 |
| 完整训练（approx/exact/外存/分布式） | 6 人月以上 | 需要通信、外存、多目标、类别特征、SHAP |
| 复用 SYCL | 1–2 人周 | 主要是设备选择、编译、测试 |

---

## 10. 关键参数与调优逻辑

| 参数 | 默认 | 作用 | 调优建议 |
|---|---|---|---|
| `device` | `cpu` | 选择设备 | GPU 训练用 `cuda`；多卡用 `cuda:N` |
| `tree_method` | `auto`→`hist` | 建树方法 | 默认 `hist`；小数据可试 `exact` |
| `max_depth` | 6 | 树深 | 越大越复杂，易过拟合 |
| `max_leaves` | 0 | 最大叶子数 | `lossguide` 时常用 |
| `grow_policy` | `depthwise` | 生长策略 | `lossguide` 适合不平衡数据 |
| `max_bin` | 256 | 直方图桶数 | 越大越精确，越慢/越耗内存 |
| `eta`/`learning_rate` | 0.3 | 学习率 | 越小越稳，但需要更多轮 |
| `subsample` | 1.0 | 行采样 | 0.5–0.9 常用 |
| `colsample_bytree` | 1.0 | 列采样 | 高维数据常用 0.5–0.9 |
| `min_child_weight` | 1 | 叶子最小 Hessian | 越大越保守 |
| `gamma`/`min_split_loss` | 0 | 分裂最小增益 | 越大越保守 |
| `lambda`/`reg_lambda` | 1 | L2 正则 | 越大越平滑 |
| `alpha`/`reg_alpha` | 0 | L1 正则 | 稀疏特征可试 |
| `scale_pos_weight` | 1 | 正负样本权重 | 类别不平衡 |
| `max_cat_to_onehot` | 4 | 类别 one-hot 阈值 | 类别多时用 partition |
| `max_cat_threshold` | 64 | partition 最大类别数 | 控制类别分裂复杂度 |
| `monotone_constraints` | 空 | 单调约束 | 业务先验 |
| `interaction_constraints` | 空 | 交互约束 | 限制特征组合 |
| `sampling_method` | `uniform` | 采样方法 | 大数据可试 `gradient_based` |
| `nthread` | 自动 | CPU 线程数 | 避免超线程争抢 |
| `verbosity` | 1 | 日志级别 | 调试用 2/3 |

---

## 11. 工程质量保障

### 11.1 测试体系

```
tests/
├── cpp/                 # C++ 单元测试（GoogleTest）
│   ├── tree/            # 建树、分裂、约束
│   ├── data/            # DMatrix、页、适配器
│   ├── gbm/             # 模型、序列化
│   ├── predictor/       # 预测、SHAP
│   ├── objective/       # 目标函数
│   ├── metric/          # 指标
│   ├── collective/      # 通信
│   ├── c_api/           # C API
│   └── plugin/          # 插件
├── python/              # Python 端到端
├── python-gpu/          # GPU 测试
├── python-sycl/         # SYCL 测试
├── test_distributed/    # Dask/Spark/Federated
└── cross-platform/      # 跨平台
```

### 11.2 一致性保障

- CPU 与 GPU/SYCL 结果对比；
- 单机与分布式结果对比；
- 不同 `max_bin`、不同采样下的稳定性；
- 确定性测试（固定 seed）；
- 模型 IO 向后兼容测试。

### 11.3 性能工程

- `common::Monitor` 计时；
- NVTX 注解（`USE_NVTX`）；
- 直方图缓存（`BoundedHistCollection`）；
- 内存池（RMM/CUDA async pool）；
- 外存预取；
- 特征分组/shared memory；
- 量化/压缩。

### 11.4 代码规范

- `.clang-format`、`.clang-tidy`；
- `pre-commit`；
- C++17；
- 统一错误处理 `CHECK`/`LOG(FATAL)`；
- 接口用 `[[nodiscard]]`、`common::Span`、`linalg::TensorView`。

---

## 12. 总结

XGBoost 的成功可以归纳为三层：

1. **算法层**：二阶梯度 + 正则化 + 缺失值/类别/约束处理，让模型又强又稳。
2. **系统层**：直方图、减法技巧、行/列采样、并行、外存、分布式，让训练能扩展。
3. **架构层**：`Learner` 编排 + 注册工厂 + 多后端 + `HostDeviceVector` + `DMatrix` 批次抽象，让同一套代码能跑在 CPU/GPU/SYCL 上，并能通过插件扩展。

如果要适配新硬件，核心不是重写 XGBoost，而是：

- 在 `DeviceOrd`/`Context` 中登记新设备；
- 提供内存/数据页抽象；
- 实现 `TreeUpdater`（训练）和 `Predictor`（推理）；
- 注册到工厂，并在 `MapTreeMethodToUpdaters`/`GetPredictor` 中接线；
- 用 CPU 结果做正确性基准，再逐步补齐类别、约束、外存、分布式、SHAP。

SYCL 插件是现成的最佳参考：它展示了如何在不大改核心的情况下，接入一个完全不同的并行编程模型。

---

## 附录 A：源码阅读路线

建议按以下顺序阅读：

1. **先看文档**
   - `doc/tutorials/model.rst`：梯度提升数学推导
   - `doc/treemethod.rst`：三种建树方法
   - `doc/gpu/index.rst`：GPU 架构与内存
   - `doc/parameter.rst`：参数含义

2. **再看接口**
   - `include/xgboost/learner.h`
   - `include/xgboost/gbm.h`
   - `include/xgboost/tree_updater.h`
   - `include/xgboost/predictor.h`
   - `include/xgboost/data.h`
   - `include/xgboost/context.h`

3. **再看主流程**
   - `src/learner.cc`：`UpdateOneIter`、`EvalOneIter`、`Predict`
   - `src/gbm/gbtree.cc`：`Configure`、`DoBoost`、`PredictBatch`
   - `src/tree/updater_quantile_hist.cc`：`UpdateTree`
   - `src/tree/hist/evaluate_splits.h`：分裂增益
   - `src/data/gradient_index.h`：量化索引

4. **再看硬件后端**
   - `src/tree/updater_gpu_hist.cu`
   - `src/tree/gpu_hist/*`
   - `plugin/sycl/tree/*`
   - `plugin/sycl/predictor/*`

5. **最后看分布式/外存**
   - `src/collective/*`
   - `src/data/sparse_page_dmatrix.h`
   - `src/data/extmem_quantile_dmatrix.h`

---

## 附录 B：核心文件地图

| 文件 | 作用 |
|---|---|
| `include/xgboost/learner.h` | 训练器接口 |
| `src/learner.cc` | 训练主流程、配置、IO |
| `include/xgboost/gbm.h` | 梯度提升模型接口 |
| `src/gbm/gbtree.cc` | 树模型训练/预测编排 |
| `src/gbm/gbtree_model.h` | 树集合模型 |
| `include/xgboost/tree_updater.h` | 建树接口 |
| `src/tree/updater_quantile_hist.cc` | CPU hist 建树 |
| `src/tree/updater_colmaker.cc` | exact 建树 |
| `src/tree/updater_approx.cc` | approx 建树 |
| `src/tree/updater_gpu_hist.cu` | CUDA hist 建树 |
| `src/tree/driver.h` | 生长策略 |
| `src/tree/param.h` | 训练参数、叶子权重、增益 |
| `src/tree/split_evaluator.h` | 分裂评估、单调约束 |
| `include/xgboost/tree_model.h` | 树结构 |
| `include/xgboost/multi_target_tree_model.h` | 多目标树 |
| `include/xgboost/data.h` | DMatrix/MetaInfo/批次 |
| `src/data/gradient_index.h` | CPU 直方图索引 |
| `src/data/ellpack_page.cuh` | GPU ELLPACK |
| `src/data/adapter.h` | 输入适配器 |
| `include/xgboost/predictor.h` | 预测接口 |
| `src/predictor/cpu_predictor.cc` | CPU 预测 |
| `src/predictor/gpu_predictor.cu` | GPU 预测 |
| `src/predictor/interpretability/shap.*` | SHAP |
| `include/xgboost/objective.h` | 目标函数接口 |
| `include/xgboost/metric.h` | 指标接口 |
| `include/xgboost/context.h` | 设备/线程/种子 |
| `include/xgboost/host_device_vector.h` | 主机/设备内存 |
| `src/collective/` | 分布式通信 |
| `plugin/sycl/` | SYCL 后端 |
| `plugin/federated/` | 联邦学习 |
| `python-package/xgboost/core.py` | Python 绑定 |
| `python-package/xgboost/training.py` | 训练循环 |
| `python-package/xgboost/sklearn.py` | sklearn 接口 |
| `include/xgboost/c_api.h` | C API 声明 |
| `src/c_api/c_api.cc` | C API 实现 |

---

## 附录 C：术语表

| 术语 | 含义 |
|---|---|
| GBDT | Gradient Boosting Decision Tree，梯度提升决策树 |
| CART | Classification and Regression Tree，分类回归树 |
| margin | 未经过反变换的原始预测值 |
| base_score | 全局偏置/截距 |
| gradient / hessian | 一阶/二阶梯度 |
| split gain | 一次分裂带来的损失下降 |
| `max_bin` | 直方图分桶数 |
| quantile sketch | 分位数草图，用于找分裂候选 |
| hist | 直方图建树方法 |
| ELLPACK | 定长行稀疏格式，适合 GPU |
| CSR/CSC | 压缩稀疏行/列 |
| SHAP | Shapley Additive Explanations，特征贡献解释 |
| DART | Dropout for Multiple Additive Regression Trees |
| allreduce | 分布式归约，所有 worker 得到相同结果 |
| tracker | 分布式训练中的协调节点 |
| external memory | 外存训练，数据分页缓存 |
| UBJSON | Universal Binary JSON，模型二进制格式 |
| PImpl | Pointer to Implementation，隐藏实现细节 |
| USM | Unified Shared Memory，SYCL 统一共享内存 |
| NCCL | NVIDIA Collective Communications Library |

---

> 本文基于 XGBoost 3.4.2 源码整理。若后续版本调整了 `DeviceOrd`、`TreeUpdater` 或后端插件接口，请以对应版本的源码和文档为准。
