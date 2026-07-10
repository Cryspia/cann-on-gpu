# rocm/ —— CANN / AscendCL API 的 AMD ROCm/HIP 后端

> English: [README.md](README.md)

本目录把顶层 [`../include/`](../include/) 声明的 CANN/AscendCL/aclnn/HCCL API 契约，用 AMD ROCm/HIP 生态在 AMD GPU 上重新实现。
输出 `lib/libascendcl.so` + `lib/libhccl.so`；应用像链昇腾原库一样链它们，只见 API、不见 HIP。`../tests/` 与 `../tools/` 里的后端无关客户端无需改源码即可链接。

## 目录

- `src/` —— 实现。`runtime.cu`（`aclrt*` 设备/流/事件/内存）、`meta.cu`（aclTensor / aclOpExecutor / aclTensorList）、
  `aclop.cu`（旧式单算子接口路由到 aclnn）、`hccl.cu`（HCCL→RCCL）、`ops/*.cu`（各算子族）、`internal.h`（内部结构）、
  `hip_compat.h`（HIP 兼容 shim，被每个 TU 引入）、低精度编解码 `ops/{hif8.cuh,hif8_table.inc,subfp.cuh}`。
- `Makefile` —— `hipcc --offload-arch=$(GPU_ARCH)`，`-I../include`（共享契约）+ `$ACL_INCLUDE`（acl/aclnn 元契约头）+ hipBLASLt/MIOpen/rocSOLVER/hipFFT。经 `-fgpu-rdc` 做全程序设备链接。与 CUDA 后端（静态链 `cudart`）不同，HIP 运行时是动态链接，故目标机需装匹配的 ROCm。
- `lib/` —— 构建产物（`libascendcl.so`、`libhccl.so`）。

## 构建

```bash
source ../env.sh                   # 导出 ROCM_PATH / GPU_ARCH (gfx1151) / ACL_INCLUDE
make                               # → lib/libascendcl.so + lib/libhccl.so
make GPU_ARCH=gfx942               # 换 AMD 架构重编（如 CDNA gfx90a/gfx942）
make -C ../tests BACKEND=../rocm run
```

`deploy.sh` 按 OS 选后端（Linux→CUDA、Darwin→Metal）；**ROCm 通过 `BACKEND=rocm ./deploy.sh` 显式启用**，因为一台 Linux 机器可能同时装了 NVIDIA 卡和 AMD GPU。Qwen3 端到端脚本会自动选择它，也可显式运行 `BACKEND_DIR=../../rocm bash tools/qwen3/build_qwen3.sh`。

---

## 设计要点

### API 层拦截（不碰昇腾二进制）

应用调 `aclrtMalloc` / `aclnnXxx` / `HcclXxx` 时，链接边界落到本库的 HIP 实现，昇腾原厂算子二进制从不被加载。
只需复刻**每个算子的数学语义**，不需复刻昇腾**怎么算**。昇腾侧的唯一编译期依赖是 API **头**（契约）。

### 由 CUDA 后端经 `hipify-perl` 种子化

源码由 `../cuda/src` 经 `hipify-perl`（CUDA→HIP 1:1 翻译）种子化，再手工补全。后端**逐字**共享 `../include/` 契约与 `../tests/` 套件——无任何 ROCm 专有测试改动。因为 gfx1151（RDNA3.5）**波前宽度 32 = 一个 CUDA warp**，手写 kernel（逐元素 / 归约 / norm / 排序 / 索引 / 形变 / 量化 / 注意力）近乎逐字移植：warp-shuffle 归约、寄存器数组累加、一行一 block 布局都保持同样的 lane 算术。一个小的 [`hip_compat.h`](src/hip_compat.h) shim 弥合 hipify 无法处理的少数缺口（见下）；它保持最小、语义保持——每一项都是纯名称/API 桥接，绝非算法改动。

### aclnn 两段式执行器

aclnn 算子是两段式：`aclnnXxxGetWorkspaceSize(...)` 先在 host 构造一个 `aclOpExecutor`（记录张量、形状、轴、属性，**不分配 device 内存**），返回所需 workspace 大小；`aclnnXxx(workspace, ..., executor, stream)` 再用调用方预分配的 workspace 执行并销毁执行器。本后端与 CUDA 后端一致地实现该契约，故整条算子链可被 HIP Graph 捕获（GetWorkspaceSize 是 host-only、捕获安全；执行段复用预分配 workspace，捕获期不 `hipMalloc`）。

### 算子后端映射与选型理由

厂商库映射逐库对齐 CUDA 后端——每个 CUDA 厂商库都有一个 API 近乎 1:1 的 ROCm 对应：

| 算子族 | 实现 | CUDA 对应 | 选型理由 |
|---|---|---|---|
| 逐元素 / 激活 / 归约 / 形变 / 比较 / 排序 | 手写 **HIP** kernel | CUDA kernel | 近乎逐字移植（wave32 == warp）；广播 + 混合 dtype + 非连续视图（按真实 stride/offset）；block/warp 归约 |
| matmul / GEMM | **hipBLASLt** | cuBLASLt | 厂商调优矩阵核；fp32 用 fp32 累加，fp16/bf16 用 fp32 累加（与昇腾 Cube 一致） |
| 卷积 / 池化 / BatchNorm | **MIOpen** | cuDNN | 唯一真正重写——MIOpen 无 cuDNN 式启发式（见下"MIOpen 卷积"）；前向/反向/3D/转置/池化齐全 |
| 注意力 | 手写朴素 + 手写 flash（**rocWMMA**）+ hipBLASLt 批量 | cuBLASLt / `nvcuda::wmma` | 见下"注意力" |
| 稠密线性代数 | **hipSOLVER / rocSOLVER** | cuSOLVER | inverse/solve/det/cholesky/qr/svd/eigh/lu |
| FFT | **hipFFT** | cuFFT | RFFT/FFT |
| 通信 HCCL | **RCCL**（`rccl/rccl.h`） | NCCL | 集合通信语义 1:1；控制面（ranktable/uniqueId 翻译）不变 |
| 低精度 fp8/fp4/fp6/HiF8/MX* | 解码到 fp16 再算 | 同 | 见下"低精度保真" |

### `hip_compat.h` shim（为何存在）

hipify 把 CUDA 源码 1:1 翻译，但少数构造要么没有自动映射、要么映射到签名不同的 HIP API。与其手改每份源码，不如在一个早引入的头里统一解决：

- **`atomicAdd(__half*, __half)` / `atomicAdd(__hip_bfloat16*, …)`** —— ROCm 的 atomics 头只定义 32/64 位浮点重载，索引/scatter-add kernel 无法解析；shim 用标准的对齐字 compare-and-swap 循环补上（与 CUDA 内部回退同技术），在元素自身精度下做加法。
- **warp-shuffle mask 加宽** —— HIP 的 `__shfl_*_sync` 静态断言 64 位 mask；CUDA 源码传的是 `0xffffffffu` 这类 32 位字面量。shim 在每个调用点把 mask 加宽到 64 位。wave-32 设备上 `0xffffffff` 仍选中全部 32 个活跃 lane，行为一致。
- **`hipGraphInstantiate`** —— CUDA 的三参 `cudaGraphInstantiate(&exec, graph, flags)` 映射到的 HIP 符号第三参不同；取 flag 的重载是 `hipGraphInstantiateWithFlags`，与 CUDA 语义完全一致。
- **fp8 OCP 类型** —— hipify 生成 `__hip_fp8_e4m3_FNUZ` / `_e5m2_FNUZ`（AMD 的 CDNA `_fnuz` 格式，**指数偏置不同 / 无符号零**的编码），能编过但会**静默改变 fp8 数值**。手写 kernel 改用 OCP 类型 `__hip_fp8_e4m3` / `__hip_fp8_e5m2`（ROCm 7.2+），与本项目的 `ACL_FLOAT8_E4M3FN` / `ACL_FLOAT8_E5M2` 编码一致。

### MIOpen 卷积（唯一真正重写）

cuDNN 与 MIOpen 差异足够大，卷积族是真正的重写而非 hipify 翻译：

- **无启发式——Find 模式，带缓存。** cuDNN 的 `GetAlgorithm_v7` 启发式（在 `GetWorkspaceSize` 期选）在 MIOpen 无对应；MIOpen 只提供 **Find 模式**，用真实 I/O 缓冲实测候选 kernel 并按耗时排序返回。因此算法在**首次 Execute 时惰性选定并缓存**，按卷积配置为键，前向 / bwd-data / bwd-weights 各用一张静态 map——昂贵的 Find **每个唯一配置只跑一次**。`CANN_CONV_AUTOTUNE=1` 把 Find 切成穷举搜索。
- **无 filter 描述符。** cuDNN 有独立 `cudnnFilterDescriptor_t`；MIOpen 没有——权重用普通 `miopenTensorDescriptor_t`。
- **所有卷积变体（2D/3D、dgrad、wgrad、转置、池化、BatchNorm、自适应）均映射到 MIOpen——无朴素回退。** 每个唯一 shape 的首次卷积付一次性 Find + kernel 编译延迟（~5–9 s），此后由算法缓存摊销。

### 数值精度策略（与昇腾对齐，非 bit-exact）

- **累加恒用 fp32**：GEMM 走 `HIPBLAS_COMPUTE_32F`；手写归约（RMSNorm/softmax/LayerNorm）内部 `float`/`double` 累加、写回 cast——与昇腾（及 PyTorch）的 bf16/fp16 语义一致。
- **bf16 全算子覆盖**：matmul / 卷积全家 / LayerNorm / RmsNorm / RoPE / FlashAttention / PagedAttention 均支持 bf16，在矩阵单元上跑、fp32 累加。
- **fp16 乘法对拍**用 atol+rtol；**GEMM 对拍**用归一化误差 `max|err|/max|ref|`——与 CUDA 后端相同的容差约定。

### gfx1151（RDNA3.5）工程要点

本后端的"非平凡"之处，来自 gfx1151 在几处具体、有据可查的地方与数据中心 GPU 不同：

- **hipBLASLt 需要显式启发式选算法。** gfx1151 上 null/默认算法返回 `NOT_SUPPORTED`（cuBLASLt 接受 null）。`lt_matmul` 跑 `hipblasLtMatmulAlgoGetHeuristic`、守卫 `nres > 0`、派发 `heur[0].algo`。
- **`HIPBLASLT_ORDER_ROW` 在 gfx1151 上算错**，故所有 GEMM 走列主序操作数交换（即 CUDA 后端已用的行主序经列主序映射）。
- **RDNA3.5 无 TF32/XF32、也无 fp8/微缩放矩阵核。** `CANN_FAST_TF32` 按 **no-op** 处理（保留全精度 `COMPUTE_32F`，仍在 fast-tier 测试容差内）；fp8/MXFP8/MXFP4 GEMM 回退到 **fp16 反量化功能路径**。`mx_use_hw()` 在 `__HIP_PLATFORM_AMD__` 下被 gate 关闭（未来 CDNA 有微缩放核时置 `MXFP8_FORCE_HW=1` 覆盖）。

### 注意力

注意力路径在 wave32 上对齐 CUDA 后端：

- **Flash 注意力（默认）** —— 在线 softmax、warp-per-row，running max/sum/acc 在寄存器、`__shfl` 归约，故不物化 S/P。QKᵀ 用 **rocWMMA**（16×16×16，wave32）对齐 CUDA 的 `nvcuda::wmma` 路径（`FLASH_NO_WMMA` 回退标量 QKᵀ；`FLASH_FAST_PV=1` 启用快 PV 变体）。覆盖 GQA/MQA/causal/mask/fp16/bf16。
- **性能路径** —— QKᵀ/PV 矩阵乘走 hipBLASLt 批量 GEMM（S/P 物化放得下时标准 MHA 吞吐最高）。
- **PagedAttention 解码** —— warp-per-row + 寄存器 `acc[D/32]` 数组 + 合并 KV 访存（`PAGED_SCALAR` 回退标量旧路径做对照）。

### 低精度保真

fp8(e4m3/e5m2)、fp4(e2m1/e1m2)、fp6(e2m3/e3m2)、HiFloat8、MXFP8、MXFP4：走**软件解码到 fp16 再做 GEMM**，与 CUDA 后端功能路径完全一致。
这不是性能妥协，而是**对昇腾保真的必要做法**——昇腾这些格式的编码/舍入边界与任何原生低精度不同，必须先按昇腾边界表解码再在 fp16 里算，验证的才是正确对象。
gfx1151 上没有额外的原生微缩放档可"回退自"（RDNA3.5 无 fp8/微缩放矩阵核），故功能路径既是默认也是这里唯一的路径；codec 解码表与 CUDA/Metal 后端共享，用纯位运算复现。未来 CDNA 有微缩放核时，`MXFP8_FORCE_HW=1` 会点亮原生路径。

---

## 已实现

- **全部 42 个后端无关测试二进制通过**（`make -C ../tests BACKEND=../rocm run` → `RUN_EXIT=0`；末尾聚合二进制打印 "96 PASS, 0 FAIL"）——与 CUDA/Metal 后端跑同一份 `tests/`，无 ROCm 专有改动。
- **真实模型端到端**：Qwen3-0.6B（fp32）前向 + 贪心续写对齐 HuggingFace——prefill logits 归一化误差 **5.582e-6**（CUDA 参考 5.4e-6、Metal 3.82e-6），逐位置 top-1 5/5，贪心 **8/8 token 一致**。
- **性能**与裸 hipBLASLt 持平（shim 开销 ≤1–2%），matmul/conv/attention/elementwise 均确认跑在调优的厂商内核上——见 [`BENCHMARK.md`](BENCHMARK.zh-CN.md)。

## 边界（单 APU / RDNA3.5 上的范围外）

- **`test_quant_parity`** 现已 **在 gfx1151 上 60/0 通过并进入默认 `run`**。此前 `aclnnWeightQuantBatchMatmulNz` 的对齐缺口并非各后端专有的 deqScale / NZ 格式约定问题,而是一个共享的 cuda/rocm 算子 bug(7 个量化 / 分组矩阵乘算子),现已在 CUDA、ROCm、Metal 三后端修复并经硬件验证。**`test_dist_parity`** 现在是唯一不在默认单进程 `run` 中的对齐测试。
- **`test_dist_parity`** 是真正的 2 机 RoCE/RCCL 测试(需 2 rank)——单 APU 上 N/A,故留在 `run-parity-pending`。RCCL 集合通信在此仅单 rank 验证。
- **原生低精度矩阵核**（fp8/MXFP8/MXFP4、TF32/XF32）在 RDNA3.5 上不存在，故这些路径是有意的功能回退——见 [`TODO.md`](TODO.zh-CN.md)。

这与项目定位一致：在一台 AMD APU 上做**功能 / 容差级**验证与跨架构后端探索，不追求 bit-exact 昇腾保真，也不做跨厂商性能竞赛。

## 文档

- **[`TODO.md`](TODO.zh-CN.md)** —— 剩余 / 路线图工作（开放项;已完成的不在此追踪）。
- **[`BENCHMARK.md`](BENCHMARK.zh-CN.md)** —— 基准方法、gfx1151 结果、A/B 开关、以及 vs 原生 hipBLASLt 对比。
- **[`../include/README.md`](../include/README.zh-CN.md)** —— API 契约头的内容与"谁实现、谁使用"。
</content>
