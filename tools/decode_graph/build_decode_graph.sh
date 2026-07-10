#!/usr/bin/env bash
# Decode-loop full-loop CUDA Graph capture + replay + per-token latency measurement.
# Usage: bash build_decode_graph.sh [n_gen]
set -uo pipefail
cd "$(dirname "$0")"
source ../../env.sh 2>/dev/null || true
# Backend-selectable: default ../../cuda; override with BACKEND_DIR=../../rocm (or ../../metal). Links only -lascendcl.
BACKEND_DIR="${BACKEND_DIR:-../../cuda}"
g++ -std=c++17 -O2 -I"$ACL_INCLUDE" -I../../include decode_graph.cpp \
    -L"$BACKEND_DIR/lib" -lascendcl -Wl,-rpath,"$(cd "$BACKEND_DIR/lib" && pwd)" -o decode_graph || exit 1
./decode_graph "${1:-32}"
