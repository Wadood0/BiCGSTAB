#!/bin/bash
#SBATCH --job-name=bicgstab-thrust
#SBATCH --output=bicgstab-thrust-%j.out
#SBATCH --error=bicgstab-thrust-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --gres=gpu:1
#SBATCH --partition=RTX3090       # CHANGE if your cluster's GPU partition differs
##SBATCH --account=your_account  # CHANGE + uncomment if your cluster needs one

# Submit from src/ (the job runs in the submit directory):  sbatch slurm/slurm_thrust.sh

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

# CUDA toolkit and CCCL: found on this node (module, /usr/local/cuda, /usr) or
# installed into ../deps. Compute nodes may have no internet, so run
# `make deps` on the login node once before submitting.
export WITH_NCCL=0
source scripts/cuda_env.sh

# Problem size and seed; override at submit time with:
#   sbatch --export=ALL,N=1000000,SEED=42 slurm/slurm_thrust.sh
N=${N:-100}

echo "node:  $(hostname)"
echo "start: $(date)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

# Built on the allocated node so -arch=native matches the GPU we actually got.
# If your compute nodes cannot compile, build on the login node with an
# explicit arch instead and delete this line.
make main_thrust

srun ./main_thrust "$N" ${SEED:-}

echo "end:   $(date)"
