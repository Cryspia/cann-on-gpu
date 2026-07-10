// hip_compat.h — HIP/ROCm compatibility shim for the CANN-on-GPU AMD backend.
//
// hipify-perl translates the CUDA sources 1:1, but a handful of CUDA constructs either
// (a) have no automatic hipify mapping, or (b) map to a HIP API whose signature/overload
// set differs from CUDA's. Rather than hand-edit every source, we resolve those mismatches
// here and include this header early (from internal.h, which every TU pulls in).
//
// Keep this MINIMAL and semantics-preserving: every entry is a pure name/API bridge,
// never an algorithm change. Each block documents WHY it exists.
#ifndef CANN_ON_GPU_HIP_COMPAT_H
#define CANN_ON_GPU_HIP_COMPAT_H

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

// ---------------------------------------------------------------------------
// 1) cudaGraphInstantiate(exec, graph, flags)  →  hipGraphInstantiateWithFlags
//
// CUDA's 3-arg cudaGraphInstantiate(&exec, graph, flags) is what the source uses
// (flags == 0). hipify renames it to hipGraphInstantiate, but HIP's 3-arg
// hipGraphInstantiate has a *different* 3rd parameter (hipGraphNode_t* pErrorNode),
// so passing 0 fails to type-check. The flag-taking overload in HIP is a separate
// symbol, hipGraphInstantiateWithFlags(&exec, graph, unsigned long long flags),
// which matches the CUDA semantics exactly. The macro is self-referential-safe:
// the preprocessor "paints" the inner token so it is not re-expanded.
#define hipGraphInstantiate(pExec, graph, flags) \
    hipGraphInstantiateWithFlags(pExec, graph, flags)

// ---------------------------------------------------------------------------
// 2) Warp-shuffle mask width: 32-bit CUDA mask literal  →  64-bit HIP mask
//
// gfx1151 has wavefront size 32 (== a CUDA warp), so the shuffle *semantics* port
// 1:1. However HIP's __shfl_*_sync are templated on the mask type and static_assert
// that sizeof(mask) == 8 (64-bit), to prevent silently truncating a wave64 mask.
// The CUDA sources pass 32-bit literals like 0xffffffffu. We widen the mask argument
// to 64-bit at every call site via a token-safe function-like macro (the inner name
// is not re-expanded). Value 0xffffffff widened to 64-bit still selects all 32 active
// lanes on a warp-32 device, so behavior is identical.
#define __shfl_down_sync(mask, ...) \
    __shfl_down_sync(static_cast<unsigned long long>(mask), __VA_ARGS__)
#define __shfl_sync(mask, ...) \
    __shfl_sync(static_cast<unsigned long long>(mask), __VA_ARGS__)

// ---------------------------------------------------------------------------
// 3) atomicAdd for __half / __hip_bfloat16
//
// CUDA provides native atomicAdd(__half*, __half) (sm_70+) and
// atomicAdd(__nv_bfloat16*, __nv_bfloat16) (sm_80+). ROCm's amd_hip_atomic.h only
// defines atomicAdd for int/uint/ulong/ull/float/double — the 16-bit float overloads
// are absent, so index/scatter add kernels fail to resolve. We supply them here using
// the standard aligned-32-bit-word compare-and-swap loop (the same technique CUDA uses
// internally as a fallback). The add is computed in the element's own precision, so the
// accumulation semantics match the CUDA path.
__device__ inline __half atomicAdd(__half* address, __half val) {
    unsigned int* base = reinterpret_cast<unsigned int*>(
        reinterpret_cast<char*>(address) - (reinterpret_cast<size_t>(address) & 2));
    const bool hi = (reinterpret_cast<size_t>(address) & 2) != 0;
    unsigned int old = *base, assumed;
    do {
        assumed = old;
        unsigned short cur_bits = hi ? static_cast<unsigned short>(old >> 16)
                                     : static_cast<unsigned short>(old & 0xffff);
        __half sum = __ushort_as_half(cur_bits) + val;
        unsigned short new_bits = __half_as_ushort(sum);
        unsigned int packed = hi ? ((old & 0x0000ffffu) | (static_cast<unsigned int>(new_bits) << 16))
                                 : ((old & 0xffff0000u) | new_bits);
        old = atomicCAS(base, assumed, packed);
    } while (assumed != old);
    unsigned short res = hi ? static_cast<unsigned short>(old >> 16)
                            : static_cast<unsigned short>(old & 0xffff);
    return __ushort_as_half(res);
}

__device__ inline __hip_bfloat16 atomicAdd(__hip_bfloat16* address, __hip_bfloat16 val) {
    unsigned int* base = reinterpret_cast<unsigned int*>(
        reinterpret_cast<char*>(address) - (reinterpret_cast<size_t>(address) & 2));
    const bool hi = (reinterpret_cast<size_t>(address) & 2) != 0;
    unsigned int old = *base, assumed;
    do {
        assumed = old;
        unsigned short cur_bits = hi ? static_cast<unsigned short>(old >> 16)
                                     : static_cast<unsigned short>(old & 0xffff);
        __hip_bfloat16 sum = __ushort_as_bfloat16(cur_bits) + val;
        unsigned short new_bits = __bfloat16_as_ushort(sum);
        unsigned int packed = hi ? ((old & 0x0000ffffu) | (static_cast<unsigned int>(new_bits) << 16))
                                 : ((old & 0xffff0000u) | new_bits);
        old = atomicCAS(base, assumed, packed);
    } while (assumed != old);
    unsigned short res = hi ? static_cast<unsigned short>(old >> 16)
                            : static_cast<unsigned short>(old & 0xffff);
    return __ushort_as_bfloat16(res);
}

// ---------------------------------------------------------------------------
// 4) fp8 encoding policy (documentation; the fix lives at the type-name token sites)
//
// hipify maps CUDA's __nv_fp8_e4m3 / __nv_fp8_e5m2 → __hip_fp8_e4m3_FNUZ / _e5m2_FNUZ.
// The _fnuz encodings are AMD's CDNA format with a DIFFERENT exponent bias / no-signed-zero
// semantics than the OCP formats the project's dtypes use (ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E5M2).
// Leaving the _fnuz mapping compiles but SILENTLY changes fp8 numerics.
//
// ROCm 7.2 ships the OCP (non-_fnuz) types __hip_fp8_e4m3 / __hip_fp8_e5m2, which match the
// project's encodings. The hand-written kernels (cast.cu, elementwise.cu, attention.cu) have
// been switched to those OCP type names — the semantically correct translation of __nv_fp8_*.
// A blanket `#define __hip_fp8_e4m3_fnuz __hip_fp8_e4m3` is deliberately NOT done here because
// it would also rewrite _fnuz references inside vendor headers (e.g. hipblaslt) that are pulled
// in after this shim. TODO(fp8-fnuz): the vendor GEMM files (matmul.cu, blas_ext.cu) still carry
// the _fnuz mapping from hipify and must get the same OCP fix in the fp8-correctness phase.

#endif  // CANN_ON_GPU_HIP_COMPAT_H
