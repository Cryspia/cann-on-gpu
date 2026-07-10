#!/usr/bin/env bash
# Build equivalent model container demo: cann_graph.h IR + serialization + executor, compared against direct op-by-op.
# Links only shim's libascendcl.so (same linking style as Ascend applications). Source ../env.sh first.
set -euo pipefail
cd "$(dirname "$0")"
: "${ACL_INCLUDE:?Run 'source ../env.sh' first}"
# Backend-selectable: default ../cuda; override with BACKEND_DIR=../rocm (or ../metal). Links only -lascendcl.
BACKEND_DIR="${BACKEND_DIR:-../cuda}"
INC=../include; LIB="$BACKEND_DIR/lib"
mkdir -p bin
g++ -std=c++17 -O2 -I"$ACL_INCLUDE" -I"$INC" -I. graph_demo.cpp \
    -L"$LIB" -lascendcl -Wl,-rpath,"$(cd "$LIB" && pwd)" -o bin/graph_demo
echo "built ./bin/graph_demo"
./bin/graph_demo
