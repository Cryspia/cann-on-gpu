# Performance Benchmarks — ROCm Backend

> 中文版 / Chinese: [BENCHMARK.zh-CN.md](BENCHMARK.zh-CN.md)

Measurement methodology and results for the cann-on-gpu **AMD ROCm/HIP** backend.

> Data collected on `gfx1151` (Strix Halo APU, RDNA3.5, wavefront size 32), ROCm 7.2.4, with the GPU idle. Memory is **unified LPDDR5X** (~256 GB/s theoretical, shared with the CPU).
> These are **gfx1151 APU numbers** — an integrated RDNA3.5 part with no low-precision matrix cores, not a CDNA data-center GPU. They do not extrapolate across silicon; re-benchmark when switching parts, and never carry a number or a ratio across GPUs.

## Value Proposition

Like the CUDA and Metal backends, the ROCm backend's purpose is to obtain cross-checkable Ascend-operator results **orders of magnitude faster than the official CPU no-card simulator** (instruction-level, ~40–85 s/operator, O(work) growth), and to prove the same `include/` contract runs on a third vendor's GPU. On this unified-memory APU, H2D/D2H is a `memcpy`, so the caching-allocator and streaming paths pay no PCIe transfer cost.

## Measurement Methodology

- Tool: `tools/bench.cpp` (pure ACL client, links only `libascendcl.so`, mirroring how an Ascend application links), built against `rocm/lib`.
- Timing: `std::chrono` wall-clock per call, **including the GetWorkspaceSize executor build** (the true per-call cost); average over many iterations after 5–10 warmup runs; workspace pre-allocated and reused.
- Derived metrics: GEMM / attention in GFLOP/s (attention as QKᵀ+PV ≈ 4·B·N·S²·D); memory-bound operators in effective GB/s.
- A/B toggles: every optimization retains the same environment-variable switch as the CUDA backend (`FLASH_NO_WMMA` / `FLASH_FAST_PV` / `PAGED_SCALAR` / `ACL_NO_CACHE_ALLOC` / `ELTWISE_NO_VEC` / `CANN_FAST_TF32`), so each "speedup" below is a **same-device** optimized-vs-naive measurement.
- Reproduction:

```bash
source ../env.sh
cd ../tools && mkdir -p bin
g++ -std=c++17 -O2 -I"$ACL_INCLUDE" -I../include bench.cpp \
    -L../rocm/lib -lascendcl -Wl,-rpath,../rocm/lib -o bin/bench
./bin/bench
```

## Results — gfx1151 (ROCm)

### GEMM (hipBLASLt)

| GEMM | 512³ | 1024³ | 2048³ | 4096³ | 8192³ |
|---|---|---|---|---|---|
| fp16 (TFLOP/s) | 12.0 | 20.3 | 33.6 | 29.4 | 27.6 |
| bf16 (TFLOP/s) | — | 20.0 | — | 29.2 | — |
| fp32 (GFLOP/s) | — | 1508 | 1348 | 539 | — |

fp16/bf16 run on the RDNA3.5 matrix units (fp32 accumulation); fp32 has no matrix-core path (and no TF32 tier on this part), so it runs the vector FP32 datapath.

### Attention (B4 N8 D64)

| Attention | S=128 | S=512 | S=1024 | S=2048 |
|---|---|---|---|---|
| Flash (rocWMMA, default) GFLOP/s | 778 | 1137 | 1174 | 1154 |
| Performance path (hipBLASLt batched) GFLOP/s | 1140 | 1988 | 2112 | 2225 |

The flash path is the memory-frugal online-softmax kernel (no S/P materialization); the hipBLASLt batched path is the highest-throughput standard-MHA route when S/P materialization fits.

### PagedAttention decode (warp-per-row, B64 N8 D64)

| Config | Time | GFLOP/s |
|---|---|---|
| L1024 | 1.20 ms | 112.0 |
| L4096 | 4.70 ms | 114.2 |

### Convolution (MIOpen, fp32, N32 C256 56² K256)

| Conv | Steady state (cached algo) | First call (Find + compile) |
|---|---|---|
| 3×3 | 5.72 ms | 9253 ms |
| 1×1 | 3.49 ms | — |

MIOpen picks the algorithm via Find mode, benchmarked once per unique conv config and cached; the first conv of a given shape pays the one-time Find + kernel-compile cost, amortized on every subsequent call (see [`README.md`](README.md) → "MIOpen conv").

### Memory-bound (fp32) and allocator

| Operator | Result | Notes |
|---|---|---|
| Add (3 arrays, 48 MB) | **227.8 GB/s** | ~89% of the LPDDR5X streaming peak (DRAM-bound) |
| ReduceSum | 312.4 GB/s † | tree reduction |
| RMSNorm 4096×1024 | 613.7 GB/s † | one block per row, coalesced + warp reduction |
| Softmax last-dim 4096×1024 | 462.3 GB/s † | coalesced fast path |
| Device malloc+free / pair (cached) | **0.032 µs** | caching allocator over bucketed reuse |

† These small working sets are **cache-resident**, so the reported GB/s exceeds the ~256 GB/s unified-LPDDR5X DRAM ceiling and reflects cache, not DRAM. The DRAM-bound streaming ceiling is the `Add` row (227.8 GB/s ≈ 89% of theoretical peak).

## cann-on-gpu vs native ROCm (`aclnnMatmul` vs raw hipBLASLt)

The ACL abstraction dispatches GEMM to hipBLASLt matrix cores, so the only difference from a direct hipBLASLt call is the per-call executor build + dispatch. Measured fp16 GEMM, both in one binary (cann/raw ratio):

| GEMM fp16 | 512³ | 1024³ | 2048³ | 4096³ | 8192³ |
|---|---|---|---|---|---|
| cann / raw hipBLASLt | 0.87× | 1.02× | 0.99× | 1.00× | 1.00× |

**Finding:** the shim is **at parity with raw hipBLASLt** — overhead ≤1–2% at every size except tiny 512³, where the per-call executor build (≈13%) is not amortized over enough compute. The "compute-intensive gap" is effectively zero: the backend runs the same vendor matrix-core kernels.

## Optimization A/B (same-device, via toggles)

| Optimization | Toggle | Config | Off | On | Speedup |
|---|---|---|---|---|---|
| Flash-attn rocWMMA QKᵀ | `FLASH_NO_WMMA` (off) | fp16 attn S=2048 | 538 GFLOP/s | 1154 GFLOP/s | **2.14×** |
| Flash-attn fast PV | `FLASH_FAST_PV=1` | fp16 attn S=2048 | 1154 (WMMA) | 1546 GFLOP/s | **1.34×** (2.87× vs no-WMMA) |
| PagedAttention warp vs scalar | `PAGED_SCALAR` (off) | B64 N8 L4096 D64 | 12.7 GFLOP/s | 114.2 GFLOP/s | **9.0×** |
| Caching allocator | `ACL_NO_CACHE_ALLOC=1` | malloc+free / pair | 632.6 µs | 0.032 µs | **≈19800×** |
| 128-bit vectorized Add | `ELTWISE_NO_VEC=1` | Add 48 MB (DRAM-bound) | 223.6 GB/s | 227.8 GB/s | ≈1.0× |
| TF32 fast-path GEMM | `CANN_FAST_TF32=1` | fp32 GEMM | — | — | no-op (no TF32 on RDNA3.5) |

**Findings:**
- **rocWMMA QKᵀ** is the biggest win — the 16×16×16 wave32 matrix-core path is **2.14×** the scalar QKᵀ, and adding the fast-PV variant reaches **2.87×** the no-WMMA baseline.
- **PagedAttention warp-per-row** (register `acc[D/32]` + coalesced KV) is **9.0×** the scalar legacy — decode is bandwidth-bound and the warp layout coalesces the KV reads.
- **The caching allocator** is the foundation of the inference backend: bucketed reuse turns a hundreds-of-µs `hipMalloc/Free` round-trip into a sub-µs one.
- **128-bit vectorized Add is a wash** (≈1.0×) here — on a unified-memory part the elementwise op is DRAM-bandwidth-bound, so it already saturates LPDDR5X and vectorization has no L2-resident regime to exploit (the CUDA backend shows the same wash once DRAM-bound; the win there is L2-resident-only). It never regresses, so it stays on by default.
- **TF32 is a no-op**: RDNA3.5 has no TF32/XF32 tensor core, so `CANN_FAST_TF32` keeps full `COMPUTE_32F` (still within the fast-tier tolerance).

## Low-precision fallback cost (fp8-e4m3 dequant path vs fp16)

fp8/MXFP8/MXFP4 run the fp16-dequant functional fallback because RDNA3.5 has no low-precision matrix cores. This is a **memory-footprint tier only — there is no compute payoff on this part**; the extra decode makes it slower than fp16:

| GEMM | fp8-e4m3 (functional) | fp16 | fp8 / fp16 |
|---|---|---|---|
| 1024³ | 6562 GFLOP/s | 20090 GFLOP/s | 0.33× |
| 2048³ | 13271 GFLOP/s | 31961 GFLOP/s | 0.41× |
| 4096³ | 14083 GFLOP/s | 29270 GFLOP/s | 0.48× |

**Finding:** fp8 is **2–3× slower** than fp16 on gfx1151 — the fp16-dequant preamble is pure overhead with no fp8 matrix core to pay it back. On a CDNA part with microscale cores, `MXFP8_FORCE_HW=1` would take a native path instead (untested here; see [`TODO.md`](TODO.md)).

## Perf-path audit verdict

matmul / conv / attention / elementwise are all **confirmed on tuned vendor kernels** (hipBLASLt / MIOpen / rocWMMA); low-precision is an **intentional functional fallback** (no RDNA3.5 matrix cores, not a missed optimization); the shim is **at parity with raw hipBLASLt**.

> The ROCm backend's goal is **functional / tolerance-level** parity with the CUDA and Metal backends (which it meets — all 42 test binaries pass, Qwen3-0.6B end-to-end at 5.582e-6), not a performance contest. The figures here quantify where the wins are on this APU, not a deficiency in correctness. All numbers must be re-benchmarked when switching parts.
</content>
