#!/bin/bash
#SBATCH --job-name=bicgstab-nccl
#SBATCH --output=bicgstab-nccl-%j.out
#SBATCH --error=bicgstab-nccl-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1               # one process drives every GPU on the node
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --gres=gpu:4             # CHANGE: GPUs per node on your cluster
#SBATCH --partition=A100          # CHANGE if your cluster's GPU partition differs
##SBATCH --account=your_account  # CHANGE + uncomment if your cluster needs one

# Submit from src/ (the job runs in the submit directory):  sbatch slurm/slurm_nccl.sh

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

# CUDA toolkit, CCCL and NCCL: found on this node (module, /usr/local/cuda,
# /usr) or installed into ../deps. Compute nodes may have no internet, so run
# `make deps` on the login node once before submitting.
source scripts/cuda_env.sh

# Problem size and seed; override at submit time with:
#   sbatch --export=ALL,N=1000000,SEED=42 slurm/slurm_nccl.sh
N=${N:-100}
# Use every GPU slurm gave us.
NGPUS=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}

# WARN prints only real problems; set INFO to see which transport (NVLink,
# PCIe P2P, shared memory) NCCL picked between the GPUs.
export NCCL_DEBUG=WARN

echo "node:  $(hostname)"
echo "start: $(date)"
echo "gpus:  $NGPUS   N: $N"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
nvidia-smi topo -m

# Built on the allocated node so -arch=native matches the GPU we actually got.
# If your compute nodes cannot compile, build on the login node with an
# explicit arch instead and delete this line. CUDA_HOME, CCCL_HOME and
# NCCL_HOME come from cuda_env.sh.
make main_nccl

srun ./main_nccl "$N" "$NGPUS" ${SEED:-}

echo "end:   $(date)"
