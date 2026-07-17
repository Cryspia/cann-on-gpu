#!/usr/bin/env bash
# Build + run the REAL pretrained Qwen3.5-0.8B (text LM, model_type=qwen3_5_text) end-to-end cross-check on the
# cann-on-gpu shim:
#   1) export the real Qwen3.5-0.8B text weights + per-stage HF references (fp32) from HuggingFace
#   2) compile the shim-backed C++ forward
#   3) run it: per-layer hidden-state / final-norm / logits comparison + greedy next token vs the HF reference
# Requires: cann-gpu conda env with torch + transformers>=5.13 (has qwen3_5). CPU-only is sufficient for the export.
# Backend-selectable via BACKEND_DIR (default ../../cuda; Darwin -> ../../metal; BACKEND=rocm -> ../../rocm).
set -uo pipefail
cd "$(dirname "$0")"
source ../../env.sh 2>/dev/null || true
PY="${PY:-$HOME/miniforge3/envs/cann-gpu/bin/python}"

# Backend-aware selection. Override with BACKEND_DIR / CXX.
if [ "$(uname -s)" = "Darwin" ]; then BACKEND_DIR="${BACKEND_DIR:-../../metal}"; CXX="${CXX:-clang++}";
elif [ "${BACKEND:-}" = "rocm" ]; then BACKEND_DIR="${BACKEND_DIR:-../../rocm}"; CXX="${CXX:-g++}";
else BACKEND_DIR="${BACKEND_DIR:-../../cuda}"; CXX="${CXX:-g++}"; fi

echo "[lib] building backend (if needed): $BACKEND_DIR"
make -C "$BACKEND_DIR" >/dev/null || { echo "[FATAL] backend lib build failed"; exit 1; }

if [ ! -f data/meta.txt ]; then
    echo "[export] downloading + exporting Qwen3.5-0.8B text LM from HuggingFace (slow on first run)"
    HF_HUB_DISABLE_PROGRESS_BARS=1 "$PY" export_qwen3_5.py || { echo "[FATAL] export_qwen3_5 failed"; exit 1; }
else
    echo "[export] data/ already exists, skipping (delete data/ to force re-export)"
fi

CXXFLAGS="-std=c++17 -O2 -I$ACL_INCLUDE -I../../include -I../../tests"
LDFLAGS="-L$BACKEND_DIR/lib -lascendcl -Wl,-rpath,$(cd "$BACKEND_DIR/lib" && pwd)"
echo "[build] run_qwen3_5 (backend: $BACKEND_DIR)"
$CXX $CXXFLAGS run_qwen3_5.cpp $LDFLAGS -o run_qwen3_5 || exit 1

echo "================ REAL Qwen3.5-0.8B text-LM forward ================"
./run_qwen3_5 data
