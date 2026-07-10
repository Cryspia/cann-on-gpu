# rocm/ — AMD ROCm/HIP Backend for CANN / AscendCL APIs

> 中文版 / Chinese: [README.zh-CN.md](README.zh-CN.md)

This directory re-implements the CANN/AscendCL/aclnn/HCCL API contracts declared in [`../include/`](../include/) using the AMD ROCm/HIP ecosystem on AMD GPUs.
It produces `lib/libascendcl.so` + `lib/libhccl.so`; applications link against them exactly as they would against the genuine Ascend libraries — only the API surface is visible, not HIP. The backend-agnostic clients in `../tests/` and `../tools/` link it without source changes.

## Directory Layout

- `src/` — Implementations. `runtime.cu` (`aclrt*` device/stream/event/memory), `meta.cu` (aclTensor / aclOpExecutor / aclTensorList),
  `aclop.cu` (legacy single-operator interface routing to aclnn), `hccl.cu` (HCCL→RCCL), `ops/*.cu` (per-operator families), `internal.h` (internal structures),
  `hip_compat.h` (the HIP compatibility shim, pulled in by every TU), low-precision codecs `ops/{hif8.cuh,hif8_table.inc,subfp.cuh}`.
- `Makefile` — `hipcc --offload-arch=$(GPU_ARCH)`, `-I../include` (shared contract) + `$ACL_INCLUDE` (acl/aclnn meta-contract headers) + hipBLASLt/MIOpen/rocSOLVER/hipFFT. Whole-program device link via `-fgpu-rdc`. Unlike the CUDA backend (static `cudart`), the HIP runtime is linked dynamically, so the target machine needs a matching ROCm install.
- `lib/` — Build artifacts (`libascendcl.so`, `libhccl.so`).

## Build

```bash
source ../env.sh                   # exports ROCM_PATH / GPU_ARCH (gfx1151) / ACL_INCLUDE
make                               # → lib/libascendcl.so + lib/libhccl.so
make GPU_ARCH=gfx942               # recompile for a different AMD architecture (e.g. CDNA gfx90a/gfx942)
make -C ../tests BACKEND=../rocm run
```

`deploy.sh` selects the backend by OS (Linux→CUDA, Darwin→Metal); **ROCm is opt-in via `BACKEND=rocm ./deploy.sh`**, because a Linux box may have both an NVIDIA card and an AMD GPU. The Qwen3 end-to-end harness auto-selects it, or run it explicitly with `BACKEND_DIR=../../rocm bash tools/qwen3/build_qwen3.sh`.

---

## Design Highlights

### API-Layer Interception (Ascend Binaries Never Touched)

When an application calls `aclrtMalloc` / `aclnnXxx` / `HcclXxx`, the link boundary resolves to this library's HIP implementation; Ascend vendor operator binaries are never loaded.
Only the **mathematical semantics of each operator** are replicated — not how Ascend computes them internally. The only compile-time dependency on the Ascend side is the API **headers** (the contract).

### Seeded from the CUDA backend via `hipify-perl`

The sources were seeded from `../cuda/src` with `hipify-perl` (CUDA→HIP 1:1 translation), then hand-completed. The backend shares the `../include/` contract and the `../tests/` suite **verbatim** — there are no ROCm-specific test changes. Because gfx1151 (RDNA3.5) has **wavefront size 32 = a CUDA warp**, the hand-written kernels (elementwise / reduce / norm / sort / index / shape / quant / attention) port near-verbatim: warp-shuffle reductions, register-array accumulators and one-block-per-row layouts all keep the same lane arithmetic. A small [`hip_compat.h`](src/hip_compat.h) shim bridges the few gaps hipify cannot (see below); it is kept minimal and semantics-preserving — every entry is a pure name/API bridge, never an algorithm change.

### aclnn Two-Stage Executor

aclnn operators follow a two-stage protocol: `aclnnXxxGetWorkspaceSize(...)` first constructs an `aclOpExecutor` on the host (recording tensors, shapes, axes, attributes, **without allocating device memory**) and returns the required workspace size; `aclnnXxx(workspace, ..., executor, stream)` then executes using caller-preallocated workspace and destroys the executor. This backend implements the contract identically to the CUDA backend, so the whole operator chain is capturable into a HIP Graph (GetWorkspaceSize is host-only and capture-safe; the execution stage reuses preallocated workspace and does not call `hipMalloc` during capture).

### Operator Backend Mapping and Rationale

The vendor-library mapping mirrors the CUDA backend one library at a time — each CUDA vendor library has a ROCm counterpart with a nearly 1:1 API:

| Operator Family | Implementation | CUDA analog | Rationale |
|---|---|---|---|
| Elementwise / activation / reduction / reshape / comparison / sort | Hand-written **HIP** kernels | CUDA kernels | Port near-verbatim (wave32 == warp); broadcast + mixed dtype + non-contiguous views via real stride/offset; block/warp reductions |
| matmul / GEMM | **hipBLASLt** | cuBLASLt | Vendor-tuned matrix cores; fp32 with fp32 accumulation, fp16/bf16 with fp32 accumulation (consistent with Ascend Cube) |
| Convolution / pooling / BatchNorm | **MIOpen** | cuDNN | The one real rewrite — MIOpen has no cuDNN-style heuristic (see "MIOpen conv" below); forward/backward/3D/transposed/pooling all covered |
| Attention | Hand-written naive + hand-written flash (**rocWMMA**) + hipBLASLt batched | cuBLASLt / `nvcuda::wmma` | See "Attention" below |
| Dense linear algebra | **hipSOLVER / rocSOLVER** | cuSOLVER | inverse/solve/det/cholesky/qr/svd/eigh/lu |
| FFT | **hipFFT** | cuFFT | RFFT/FFT |
| Communication HCCL | **RCCL** (`rccl/rccl.h`) | NCCL | Collective semantics 1:1; the control plane (ranktable/uniqueId translation) is unchanged |
| Low-precision fp8/fp4/fp6/HiF8/MX* | Decode to fp16 then compute | same | See "Low-Precision Fidelity" below |

### The `hip_compat.h` shim (why it exists)

hipify translates the CUDA sources 1:1, but a handful of constructs either have no automatic mapping or map to a HIP API whose signature differs. Rather than hand-edit every source, these are resolved in one header included early:

- **`atomicAdd(__half*, __half)` / `atomicAdd(__hip_bfloat16*, …)`** — ROCm's atomics header defines only the 32/64-bit float overloads, so index/scatter-add kernels fail to resolve; the shim supplies them via the standard aligned-word compare-and-swap loop (the same fallback CUDA uses internally), computing the add in the element's own precision.
- **Warp-shuffle mask widening** — HIP's `__shfl_*_sync` `static_assert`s a 64-bit mask; the CUDA sources pass 32-bit literals like `0xffffffffu`. The shim widens the mask to 64-bit at every call site. On a wave-32 device `0xffffffff` still selects all 32 active lanes, so behavior is identical.
- **`hipGraphInstantiate`** — CUDA's 3-arg `cudaGraphInstantiate(&exec, graph, flags)` maps to a HIP symbol whose 3rd parameter differs; the flag-taking overload is `hipGraphInstantiateWithFlags`, which matches the CUDA semantics exactly.
- **fp8 OCP types** — hipify emits `__hip_fp8_e4m3_FNUZ` / `_e5m2_FNUZ` (AMD's CDNA `_fnuz` format, a **different exponent bias / no-signed-zero** encoding), which compiles but silently changes fp8 numerics. The hand-written kernels use the OCP types `__hip_fp8_e4m3` / `__hip_fp8_e5m2` (ROCm 7.2+), which match the project's `ACL_FLOAT8_E4M3FN` / `ACL_FLOAT8_E5M2` encodings.

### MIOpen conv (the one real rewrite)

cuDNN and MIOpen diverge enough that the convolution family is a genuine re-implementation rather than a hipify translation:

- **No heuristic — Find mode, cached.** cuDNN's `GetAlgorithm_v7` heuristic (used during `GetWorkspaceSize`) has no MIOpen equivalent; MIOpen only offers **Find mode**, which benchmarks candidate kernels with real I/O buffers and returns them sorted by time. So the algo is chosen lazily on the **first Execute and cached**, keyed on the conv configuration, in separate static maps for forward / bwd-data / bwd-weights — the expensive Find runs **once per unique config**. `CANN_CONV_AUTOTUNE=1` switches Find to exhaustive search.
- **No filter descriptor.** cuDNN has a distinct `cudnnFilterDescriptor_t`; MIOpen has none — weights use an ordinary `miopenTensorDescriptor_t`.
- **All conv variants (2D/3D, dgrad, wgrad, transposed, pooling, BatchNorm, adaptive) map onto MIOpen — no naive fallback.** The first conv per unique shape pays a one-time Find + kernel-compile latency (~5–9 s), amortized thereafter by the algo cache.

### Numerical Precision Strategy (Aligned with Ascend, Not Bit-Exact)

- **Always accumulate in fp32**: GEMM uses `HIPBLAS_COMPUTE_32F`; hand-written reductions (RMSNorm/softmax/LayerNorm) accumulate internally in `float`/`double` and cast on write-back — consistent with Ascend's (and PyTorch's) bf16/fp16 semantics.
- **bf16 full operator coverage**: matmul / convolution family / LayerNorm / RmsNorm / RoPE / FlashAttention / PagedAttention all support bf16, running on the matrix units with fp32 accumulation.
- **fp16 multiplication verification** uses atol+rtol; **GEMM verification** uses normalized error `max|err|/max|ref|` — the same tolerance conventions as the CUDA backend.

### gfx1151 (RDNA3.5) engineering notes

The non-trivial parts of this backend come from gfx1151 differing from a data-center GPU in specific, documented ways:

- **hipBLASLt requires an explicit heuristic-selected algo.** A null/default algo returns `NOT_SUPPORTED` on gfx1151 (cuBLASLt accepted null). `lt_matmul` runs `hipblasLtMatmulAlgoGetHeuristic`, guards `nres > 0`, and dispatches `heur[0].algo`.
- **`HIPBLASLT_ORDER_ROW` miscomputes** on gfx1151, so all GEMMs use a column-major operand-swap (the row-major-via-column-major mapping the CUDA backend already uses).
- **No TF32/XF32 and no fp8/microscale matrix cores** on RDNA3.5. `CANN_FAST_TF32` is honored as a **no-op** (full `COMPUTE_32F`, still within the fast-tier test tolerance); fp8/MXFP8/MXFP4 GEMM fall back to an **fp16-dequant functional path**. `mx_use_hw()` is gated off under `__HIP_PLATFORM_AMD__` (set `MXFP8_FORCE_HW=1` to override on a future CDNA part with microscale cores).

### Attention

The attention path mirrors the CUDA backend on wave32:

- **Flash attention (default)** — online-softmax, warp-per-row, running max/sum/acc in registers with `__shfl` reductions, so S/P is never materialized. QKᵀ uses **rocWMMA** (16×16×16, wave32) mirroring the CUDA `nvcuda::wmma` path (`FLASH_NO_WMMA` reverts to the scalar QKᵀ; `FLASH_FAST_PV=1` enables the fast PV variant). Covers GQA/MQA/causal/mask/fp16/bf16.
- **Performance path** — hipBLASLt batched GEMM for the QKᵀ/PV matmuls (highest standard-MHA throughput when S/P materialization fits).
- **PagedAttention decode** — warp-per-row with a register `acc[D/32]` array + coalesced KV access (`PAGED_SCALAR` reverts to the scalar legacy for comparison).

### Low-Precision Fidelity

fp8 (e4m3/e5m2), fp4 (e2m1/e1m2), fp6 (e2m3/e3m2), HiFloat8, MXFP8, MXFP4: the path is **software decode to fp16 followed by GEMM**, exactly as on the CUDA backend's functional path.
This is not a performance compromise — it is the **necessary approach for Ascend fidelity**: Ascend's encoding/rounding boundaries for these formats differ from any native low-precision format, so decoding by Ascend's boundary tables first and then computing in fp16 validates the correct numerical target.
On gfx1151 there is no additional native-microscale tier to fall back *from* (RDNA3.5 has no fp8/microscale matrix cores), so the functional path is both the default and the only path here; the codec-table decode is shared with the CUDA/Metal backends and reproduced with pure bitwise operations. On a future CDNA part with microscale cores, `MXFP8_FORCE_HW=1` would light up a native path.

---

## What's Implemented

- **All 42 backend-agnostic test binaries pass** against `libascendcl.so` (`make -C ../tests BACKEND=../rocm run` → `RUN_EXIT=0`; the harness prints "96 PASS, 0 FAIL" on its final aggregated binary) — the same `tests/` the CUDA and Metal backends run, with no ROCm-specific changes.
- **Real model end-to-end**: Qwen3-0.6B (fp32) forward + greedy decode matches HuggingFace — prefill logits normalized error **5.582e-6** (CUDA reference 5.4e-6, Metal 3.82e-6), per-position top-1 5/5, greedy **8/8 identical tokens**.
- **Performance** is at parity with raw hipBLASLt (shim overhead ≤1–2%) and confirmed on tuned vendor kernels for matmul/conv/attention/elementwise — see [`BENCHMARK.md`](BENCHMARK.md).

## Boundaries (Out of Scope on a Single APU / RDNA3.5 Part)

- **`test_quant_parity`** now **passes 60/0 on gfx1151 and is part of the default `run`**. The earlier `aclnnWeightQuantBatchMatmulNz` parity gap turned out not to be a per-backend deqScale / NZ-format convention issue but a shared cuda/rocm operator bug (7 quant / grouped-matmul ops), now fixed across the CUDA, ROCm and Metal backends and verified on hardware. **`test_dist_parity`** is now the only parity test outside the default single-process `run`.
- **`test_dist_parity`** is a genuine 2-node RoCE/RCCL test (needs 2 ranks) — N/A on a single APU, so it stays in `run-parity-pending`. RCCL collectives are single-rank-validated only here.
- **Native low-precision matrix cores** (fp8/MXFP8/MXFP4, TF32/XF32) do not exist on RDNA3.5, so those paths are an intentional functional fallback — see [`TODO.md`](TODO.md).

This mirrors the project scope: **functional / tolerance-level** validation and cross-architecture backend exploration on one AMD APU, not bit-exact Ascend fidelity or a cross-vendor performance contest.

## Documentation

- **[`TODO.md`](TODO.md)** — Remaining / roadmap work (the open items; completed work is not tracked here).
- **[`BENCHMARK.md`](BENCHMARK.md)** — Benchmark methodology, gfx1151 results, A/B toggles, and a vs-native-hipBLASLt comparison.
- **[`../include/README.md`](../include/README.md)** — The API contract headers and the "who implements / who consumes" split.
</content>
</invoke>
