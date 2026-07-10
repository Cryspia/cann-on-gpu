# ROCm 后端 —— 路线图

> English: [TODO.md](TODO.md)

AMD ROCm/HIP 后端实现与 CUDA、Metal 后端*相同*的 `acl*` 运行时 + `aclnn*` 算子 + `Hccl*` 契约，故 `../tests/` 与 `../tools/` 里的后端无关客户端无需改源码即可链接（`make -C ../tests BACKEND=../rocm`）。

**算子覆盖在本机已功能性完成** —— 全部 42 个后端无关测试二进制通过（`make -C ../tests BACKEND=../rocm run` → `RUN_EXIT=0`），且 Qwen3-0.6B 端到端对齐 HuggingFace（prefill logits 5.582e-6、贪心 8/8）。本文件追踪的是**剩下或绑定本机没有的硬件**的部分：RDNA3.5 没有的低精度矩阵核路径、多 rank 集合通信、位级 NZ/fractal 保真、以及构建/性能余量。

> 定位与项目整体一致：**功能 / 容差级**验证与跨架构后端探索——不追求 bit-exact 昇腾保真，不做跨厂商性能竞赛。

目标：`gfx1151`（Strix Halo APU，RDNA3.5，波前宽度 32），ROCm 7.2.4，统一 LPDDR5X（理论 ~256 GB/s，与 CPU 共享）。

---

## A. 绑定本机没有的硬件（RDNA3.5 / 单 APU）

- **原生低精度矩阵核。** fp8 / MXFP8 / MXFP4 GEMM 目前走 fp16 反量化**功能回退**，`CANN_FAST_TF32` 是 no-op，因为 RDNA3.5 没有 fp8 / 微缩放 / TF32 矩阵核。`mx_use_hw()` 在 `__HIP_PLATFORM_AMD__` 下被 gate 关闭;原生微缩放 GEMM 会在 **CDNA**（gfx942/gfx950）上经 `MXFP8_FORCE_HW=1` 点亮,但验证它需要一台 CDNA 机器。gfx1151 上功能路径既正确又是唯一有收益的路径（这里 fp8 比 fp16 *慢* 2–3×——仅省显存档;见 [`BENCHMARK.md`](BENCHMARK.zh-CN.md)）。
- **多 GPU / RCCL 扩展。** RCCL 集合通信在此**仅单 rank 验证**（一个 APU）。`test_dist_parity`（2 机 RoCE 测试）在此 N/A，`mc2` 融合集合通信 + 多 rank 路径在 ROCm 硬件上未测。要跑非退化的集合通信路径需一台真正的多 GPU / 多节点 ROCm 机器（RoCE 或 Infinity Fabric）。
- **位级 NZ / fractal 布局保真。** 昇腾专有的融合 / 量化 / 分布式 / NZ 格式算子靠结构不变量、退化等价、共享容差套件验证。确认 NZ fractal 布局与昇腾原生布局逐位一致需要真昇腾硬件——与 CUDA、Metal 后端相同的永久 out-of-scope 项。

## B. 性能 / 构建余量（非正确性）

- **本 build 上的 MIOpen 算法选择。** `miopenFindConvolutionForwardAlgorithm` 在本 ROCm/gfx1151 build 上返回 0 个候选（使用安全的 ImplicitGEMM 默认）;在更新的 MIOpen 上复查。每个 shape 首次卷积延迟 ~5–9 s（Find + kernel 编译），由算法缓存摊销——持久化的磁盘缓存可去掉跨进程的冷启动成本。
- **FlashAttention-3 级注意力内核。** rocWMMA flash 路径（16×16×16，wave32）对齐 CUDA WMMA 内核并带同样的占用率余量;S/P 物化放得下时 hipBLASLt 批量 perf 路径为默认。FA3 级重写（更小 shared tile、warp 特化）是 CUDA 后端追踪的同一开放项。
- **增量构建时间。** 构建用 `-fgpu-rdc` 全程序设备链接。探索 per-TU 编译 + 单独设备链接步可加速增量重编。
</content>
