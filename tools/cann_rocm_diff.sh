#!/usr/bin/env bash
# 对拍 (differential test): run the SAME backend-agnostic ACL test binaries on the local ROCm/HIP backend
# and on a peer's CUDA backend, and show their self-verification summaries side by side.
#
# The tests embed CPU/torch-style oracles and pass/fail internally, so "both PASS" means both backends
# satisfy the identical tolerance contract — cross-architecture agreement (AMD RDNA vs NVIDIA) without
# needing Ascend hardware. Companion to cann_metal_diff.sh (which pairs Metal against the CUDA reference).
#
# Usage:  tools/cann_rocm_diff.sh [test_name ...]      (default: a broad backend-agnostic set)
#   Set PEER=<host> and PEER_DIR=<path to this repo on that host> to also run the CUDA reference side,
#   e.g.  PEER=<cuda-host> PEER_DIR=<path to this repo on that host> tools/cann_rocm_diff.sh
set -uo pipefail
cd "$(dirname "$0")/.."
PEER="${PEER:-}"          # CUDA reference host (e.g. via ssh config); unset → local ROCm results only
PEER_DIR="${PEER_DIR:-}"  # path to this repo on $PEER
# Default set: a broad cross-section of op families that pass on both backends. (test_quant_parity is
# excluded by default — it exercises fixes that a peer checkout may not yet carry; add it explicitly once
# the peer is in sync. test_dist_parity needs 2 nodes.)
TESTS="${*:-test_add test_ops test_matmul_conv test_nn test_norm test_attn_variants test_moe test_ssm test_rnn test_fft test_linalg test_pool test_sort test_shape test_quant_ext test_llm test_decode test_graph test_blas_parity test_elementwise_parity test_backward_parity test_misc_parity}"

echo "===================== local (ROCm / gfx1151) ====================="
if [ -f env.sh ]; then source env.sh; fi
make -C rocm >/dev/null 2>&1 || { echo "[FATAL] rocm backend build failed"; exit 1; }
for t in $TESTS; do
    make -C tests BACKEND=../rocm "bin/$t" >/dev/null 2>&1 \
        && printf "%-24s %s\n" "$t" "$(./tests/bin/$t 2>/dev/null | tail -1)" \
        || printf "%-24s %s\n" "$t" "[build/run failed — op(s) not implemented yet on ROCm]"
done

if [ -z "$PEER" ] || [ -z "$PEER_DIR" ]; then
    echo "[info] set PEER=<host> and PEER_DIR=<repo path on peer> to also run the CUDA reference side"
    exit 0
fi
echo "===================== peer (CUDA @ $PEER) ====================="
ssh -o BatchMode=yes -o ConnectTimeout=15 "$PEER" "bash -lc '
    cd ${PEER_DIR} || exit 1
    source env.sh 2>/dev/null
    make -C tests >/dev/null 2>&1
    for t in ${TESTS}; do
        printf \"%-24s %s\n\" \"\$t\" \"\$(./tests/bin/\$t 2>/dev/null | tail -1)\"
    done
'" || echo "[WARN] peer unreachable — local ROCm results stand on their own oracle"
