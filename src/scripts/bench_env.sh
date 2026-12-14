#!/bin/bash
# Shared setup for the benchmark job scripts (slurm_bench_*.sh): finds the
# toolkit, builds our three versions and the reference. Source it as
# scripts/bench_env.sh from a job running in src/ (sbatch from src/); it moves
# the job into its own work directory.
#
# Uses from the environment:
#   ARCH        GPU architecture for nvcc   (default: native, i.e. the job's GPU)
# The toolkit, CCCL, NCCL and cuBLAS come from scripts/cuda_env.sh, which
# finds them on the node or installs them into ../deps (run `make deps` on the
# login node first if compute nodes cannot download).

set -euo pipefail

ARCH=${ARCH:-native}

# Before moving into the work directory: cuda_env.sh finds ../deps from here.
# cuBLAS is for the reference build.
export WITH_CUBLAS=1
source scripts/cuda_env.sh

# Each job builds in its own copy of src/: jobs on different nodes need
# different -arch, and a job must never rebuild binaries another job is
# running. Results go to $ROOT/results-raw.
ROOT=$(cd .. && pwd)
WORK=$ROOT/work/${SLURM_JOB_ID:-local-$$}
REF_BIN=$WORK/reference_build
mkdir -p "$WORK"
cp ./*.cu Makefile "$WORK/"
cp -r scripts "$WORK/"
cd "$WORK"
export ROOT WORK REF_BIN

export CUDA_HOME NVCC ARCH CCCL_HOME NCCL_HOME

echo "host:      $(hostname)"
echo "nvcc:      $NVCC ($("$NVCC" --version | tail -1))"
echo "arch:      $ARCH"
echo "gcc:       $(gcc --version | head -1)"
echo "cpu:       $(lscpu | sed -n 's/^Model name: *//p')"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader 2>/dev/null || true

build_ours(){
    make -s CUDA_HOME="$CUDA_HOME" ARCH="$ARCH" CCCL_HOME="$CCCL_HOME" NCCL_HOME="$NCCL_HOME" "$@"
}

build_reference(){
    NVCC="$NVCC" ARCH="$ARCH" ./scripts/build_reference.sh "$ROOT/reference_src/code" "$REF_BIN"
}
