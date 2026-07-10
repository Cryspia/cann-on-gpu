# 性能基准 —— ROCm 后端

> English: [BENCHMARK.md](BENCHMARK.md)

cann-on-gpu **AMD ROCm/HIP** 后端的性能测量方法与结果。

> 数据采集于 `gfx1151`（Strix Halo APU，RDNA3.5，波前宽度 32），ROCm 7.2.4，GPU 空闲。内存为**统一 LPDDR5X**（理论 ~256 GB/s，与 CPU 共享）。
> 这些是 **gfx1151 APU 的数字**——一个无低精度矩阵核的集成 RDNA3.5 部件，不是 CDNA 数据中心 GPU。数字不可跨硅片外推;换部件须重测,且绝不跨 GPU 搬运数字或比例。

## 价值主张

与 CUDA、Metal 后端一样，ROCm 后端的意义在于:**比官方 CPU 无卡仿真快几个数量级地拿到可对拍的昇腾算子结果**（指令级、~40–85 s/算子、O(work) 增长），并证明同一套 `include/` 契约能跑在第三家厂商的 GPU 上。在这台统一内存 APU 上，H2D/D2H 即 `memcpy`，故缓存分配器与流式路径不付 PCIe 传输成本。

## 测量方法

- 工具：`tools/bench.cpp`（纯 ACL 客户端，仅链 `libascendcl.so`，模拟昇腾应用的链接方式），对 `rocm/lib` 构建。
- 计时：`std::chrono` wall-clock 每次调用，**含 GetWorkspaceSize 执行器构建**（真实每次调用成本）;warmup 5–10 次后多迭代取平均;workspace 预分配复用。
- 派生指标：GEMM / attention 报 GFLOP/s（attention 按 QKᵀ+PV ≈ 4·B·N·S²·D）;访存型报有效带宽 GB/s。
- A/B 开关：每项优化保留与 CUDA 后端相同的环境变量开关（`FLASH_NO_WMMA` / `FLASH_FAST_PV` / `PAGED_SCALAR` / `ACL_NO_CACHE_ALLOC` / `ELTWISE_NO_VEC` / `CANN_FAST_TF32`），故下方每个「加速」都是**同设备**优化-vs-朴素测量。
- 复现：

```bash
source ../env.sh
cd ../tools && mkdir -p bin
g++ -std=c++17 -O2 -I"$ACL_INCLUDE" -I../include bench.cpp \
    -L../rocm/lib -lascendcl -Wl,-rpath,../rocm/lib -o bin/bench
./bin/bench
```

## 结果 —— gfx1151（ROCm）

### GEMM（hipBLASLt）

| GEMM | 512³ | 1024³ | 2048³ | 4096³ | 8192³ |
|---|---|---|---|---|---|
| fp16（TFLOP/s） | 12.0 | 20.3 | 33.6 | 29.4 | 27.6 |
| bf16（TFLOP/s） | — | 20.0 | — | 29.2 | — |
| fp32（GFLOP/s） | — | 1508 | 1348 | 539 | — |

fp16/bf16 在 RDNA3.5 矩阵单元上跑（fp32 累加）;fp32 无矩阵核路径（本部件也无 TF32 档），故走向量 FP32 数据通路。

### 注意力（B4 N8 D64）

| 注意力 | S=128 | S=512 | S=1024 | S=2048 |
|---|---|---|---|---|
| Flash（rocWMMA，默认）GFLOP/s | 778 | 1137 | 1174 | 1154 |
| 性能路径（hipBLASLt 批量）GFLOP/s | 1140 | 1988 | 2112 | 2225 |

flash 路径是省内存的在线 softmax 内核（不物化 S/P）;hipBLASLt 批量路径是 S/P 物化放得下时标准 MHA 的最高吞吐路径。

### PagedAttention 解码（warp-per-row，B64 N8 D64）

| 配置 | 时间 | GFLOP/s |
|---|---|---|
| L1024 | 1.20 ms | 112.0 |
| L4096 | 4.70 ms | 114.2 |

### 卷积（MIOpen，fp32，N32 C256 56² K256）

| 卷积 | 稳态（缓存算法） | 首次调用（Find + 编译） |
|---|---|---|
| 3×3 | 5.72 ms | 9253 ms |
| 1×1 | 3.49 ms | — |

MIOpen 经 Find 模式选算法，每个唯一卷积配置实测一次并缓存;某 shape 的首个卷积付一次性 Find + kernel 编译成本，此后每次调用摊销（见 [`README.md`](README.zh-CN.md) →"MIOpen 卷积"）。

### 访存型（fp32）与分配器

| 算子 | 结果 | 说明 |
|---|---|---|
| Add（3 数组，48 MB） | **227.8 GB/s** | ~89% 的 LPDDR5X 流式峰值（DRAM-bound） |
| ReduceSum | 312.4 GB/s † | 树形归约 |
| RMSNorm 4096×1024 | 613.7 GB/s † | 一行一 block、合并 + warp 归约 |
| Softmax 末维 4096×1024 | 462.3 GB/s † | 合并访存快路径 |
| 显存 malloc+free / 对（缓存） | **0.032 µs** | 缓存分配器分桶复用 |

† 这些小工作集**常驻缓存**，所报 GB/s 超过 ~256 GB/s 的统一 LPDDR5X DRAM 上限，反映的是缓存而非 DRAM。DRAM-bound 流式上限是 `Add` 那一行（227.8 GB/s ≈ 理论峰值的 89%）。

## cann-on-gpu vs 原生 ROCm（`aclnnMatmul` vs 裸 hipBLASLt）

ACL 抽象把 GEMM 分派到 hipBLASLt 矩阵核，所以与直接 hipBLASLt 调用的唯一差别就是每次调用的执行器构建 + 分派。同一二进制内实测 fp16 GEMM（cann/裸 比值）:

| GEMM fp16 | 512³ | 1024³ | 2048³ | 4096³ | 8192³ |
|---|---|---|---|---|---|
| cann / 裸 hipBLASLt | 0.87× | 1.02× | 0.99× | 1.00× | 1.00× |

**结论**:shim 与裸 hipBLASLt **持平**——除极小的 512³ 外每个尺寸开销 ≤1–2%;512³ 处每次调用的执行器构建（约 13%）没被足够算力摊开。"算力密集区差距"实际为零:后端跑的是同一套厂商矩阵核内核。

## 优化 A/B（同设备，开关对照）

| 优化 | 开关 | 配置 | 关 | 开 | 加速 |
|---|---|---|---|---|---|
| Flash rocWMMA QKᵀ | `FLASH_NO_WMMA`（关闭它） | fp16 attn S=2048 | 538 GFLOP/s | 1154 GFLOP/s | **2.14×** |
| Flash 快 PV | `FLASH_FAST_PV=1` | fp16 attn S=2048 | 1154（WMMA） | 1546 GFLOP/s | **1.34×**（对 no-WMMA 2.87×） |
| PagedAttention warp vs 标量 | `PAGED_SCALAR`（关闭它） | B64 N8 L4096 D64 | 12.7 GFLOP/s | 114.2 GFLOP/s | **9.0×** |
| 缓存分配器 | `ACL_NO_CACHE_ALLOC=1` | malloc+free / 对 | 632.6 µs | 0.032 µs | **≈19800×** |
| 128-bit 向量化 Add | `ELTWISE_NO_VEC=1` | Add 48 MB（DRAM-bound） | 223.6 GB/s | 227.8 GB/s | ≈1.0× |
| TF32 快路径 GEMM | `CANN_FAST_TF32=1` | fp32 GEMM | — | — | no-op（RDNA3.5 无 TF32） |

**结论**:
- **rocWMMA QKᵀ** 是最大收益——16×16×16 wave32 矩阵核路径是标量 QKᵀ 的 **2.14×**，再加快 PV 变体达 no-WMMA 基线的 **2.87×**。
- **PagedAttention warp-per-row**（寄存器 `acc[D/32]` + 合并 KV）是标量旧路径的 **9.0×**——解码带宽受限，warp 布局把 KV 读合并。
- **缓存分配器**是推理后端的地基:分桶复用把数百 µs 的 `hipMalloc/Free` 往返降到亚 µs。
- **128-bit 向量化 Add 在此无差别**（≈1.0×）——统一内存部件上逐元素算子是 DRAM 带宽受限，已把 LPDDR5X 打满，向量化没有可利用的 L2 常驻区间（CUDA 后端在 DRAM-bound 后也是同样无差别;那里的收益只在 L2 常驻区间）。它从不劣化,故默认开启。
- **TF32 是 no-op**:RDNA3.5 无 TF32/XF32 tensor core，故 `CANN_FAST_TF32` 保留全精度 `COMPUTE_32F`（仍在 fast-tier 容差内）。

## 低精度回退成本（fp8-e4m3 反量化路径 vs fp16）

fp8/MXFP8/MXFP4 走 fp16 反量化功能回退，因为 RDNA3.5 无低精度矩阵核。这是**仅省显存档——本部件上无算力收益**;额外解码使它比 fp16 慢:

| GEMM | fp8-e4m3（功能） | fp16 | fp8 / fp16 |
|---|---|---|---|
| 1024³ | 6562 GFLOP/s | 20090 GFLOP/s | 0.33× |
| 2048³ | 13271 GFLOP/s | 31961 GFLOP/s | 0.41× |
| 4096³ | 14083 GFLOP/s | 29270 GFLOP/s | 0.48× |

**结论**:gfx1151 上 fp8 比 fp16 **慢 2–3×**——fp16 反量化前处理是纯开销,没有 fp8 矩阵核把它赚回来。在有微缩放核的 CDNA 部件上,`MXFP8_FORCE_HW=1` 会改走原生路径（此处未测;见 [`TODO.md`](TODO.zh-CN.md)）。

## 性能路径审计结论

matmul / conv / attention / elementwise 均**确认跑在调优的厂商内核上**（hipBLASLt / MIOpen / rocWMMA）;低精度是**有意的功能回退**（无 RDNA3.5 矩阵核,非漏掉的优化）;shim 与裸 hipBLASLt **持平**。

> ROCm 后端的目标是与 CUDA、Metal 后端的**功能 / 容差级**对齐（已达到——全部 42 个测试二进制通过、Qwen3-0.6B 端到端 5.582e-6），非性能竞赛。此处数字量化的是本 APU 上收益所在,而非正确性缺陷。所有数字换部件须重测。
</content>
