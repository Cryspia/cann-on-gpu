# libascendcl.so + libhccl.so — AMD ROCm/HIP backend for the CANN/AscendCL API (hipBLASLt/MIOpen/rocSOLVER/RCCL/hand-written HIP kernels).
# API contract headers live in the top-level ../include/ (backend-agnostic, shared across GPU backends); this directory is the AMD ROCm implementation. Run `source ../env.sh` first.
# Unlike the CUDA backend (static cudart), the HIP runtime is linked dynamically → the target machine needs a matching ROCm install.
GPU_ARCH    ?= gfx1151
ACL_INCLUDE ?= $(error Run `source env.sh` first: ACL_INCLUDE is not set)
ROCM_PATH   ?= /opt/rocm

# All backend sources are compiled into libascendcl.so. hccl.cu is excluded here — it is built
# separately into libhccl.so (see the libhccl rule below). New op files are picked up automatically.
SRCS := $(filter-out src/hccl.cu,$(wildcard src/*.cu)) $(wildcard src/ops/*.cu)

# Top-level shared API contract headers (aclnnop/, hccl/). Use INCDIR to avoid conflicts with the INCLUDE environment variable.
INCDIR := ../include
HIPCC  := $(ROCM_PATH)/bin/hipcc
HIPFLAGS := -std=c++17 --offload-arch=$(GPU_ARCH) -O3 -fPIC -fgpu-rdc \
            -I$(ACL_INCLUDE) -I$(INCDIR) -Isrc -I$(ROCM_PATH)/include

all: lib/libascendcl.so lib/libhccl.so

# libascendcl links libhccl so its mc2 ops (HcclAllReduce, …) resolve via a recorded DT_NEEDED dependency
# (clean DAG: hccl is RCCL-backed and never references ascendcl). rpath $ORIGIN finds the sibling .so.
lib/libascendcl.so: $(SRCS) src/internal.h $(INCDIR)/aclnnop/aclnn_add.h $(INCDIR)/aclnnop/aclnn_ops.h lib/libhccl.so
	@mkdir -p lib
	$(HIPCC) $(HIPFLAGS) -shared $(SRCS) \
	    -L$(ROCM_PATH)/lib -lhipblaslt -lhipblas -lrocblas -lhipsolver -lrocsolver -lhipfft -lMIOpen \
	    -Llib -lhccl \
	    -Wl,-rpath,$(ROCM_PATH)/lib -Wl,-rpath,'$$ORIGIN' -o $@

lib/libhccl.so: src/hccl.cu $(INCDIR)/hccl/hccl.h
	@mkdir -p lib
	$(HIPCC) $(HIPFLAGS) -shared src/hccl.cu -L$(ROCM_PATH)/lib -lrccl -o $@

clean:
	rm -rf lib

.PHONY: all clean
