# Source this from src/ (". scripts/cuda_env.sh") to get a working CUDA
# toolkit, CCCL and NCCL into the environment: exports CUDA_HOME, NVCC,
# CCCL_HOME, NCCL_HOME, PATH and LD_LIBRARY_PATH. Every Slurm job does this.
#
# It reads ../deps/env.sh, written by scripts/setup_deps.sh. If that file is
# missing, out of date for this node (its nvcc is gone, or newer than this
# node's driver) or lacks something asked for, it runs setup_deps.sh first,
# which finds the toolkit on this node or installs one. Compute nodes often
# cannot download, so run 'make deps' on the login node before submitting.
#
# Settings from the environment (passed on to setup_deps.sh):
#   WITH_CUBLAS=1   cuBLAS is needed too (the reference build)
#   WITH_NCCL=0     NCCL is not needed
#   DEPS            where the dependencies live (default: <repo>/deps)
#   FORCE_SETUP=1   run setup_deps.sh even if env.sh looks fine

_ce_src=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DEPS=${DEPS:-$(dirname "$_ce_src")/deps}
export DEPS

_ce_ok(){
    [ -f "$DEPS/env.sh" ] || return 1
    (
        set +u
        . "$DEPS/env.sh"
        [ -x "$CUDA_HOME/bin/nvcc" ] || exit 1
        if [ -n "$CCCL_HOME" ] && [ ! -d "$CCCL_HOME/cub" ]; then exit 1; fi
        if [ -n "$NCCL_HOME" ] && [ ! -d "$NCCL_HOME/lib" ]; then exit 1; fi
        if [ "${WITH_CUBLAS:-0}" = 1 ] && [ "$BICGSTAB_DEPS_CUBLAS" != 1 ]; then exit 1; fi
        if [ "${WITH_NCCL:-1}" = 1 ] && [ "$BICGSTAB_DEPS_NCCL" != 1 ]; then exit 1; fi
        # a toolkit newer than this node's driver builds binaries that fail
        # with "CUDA driver version is insufficient"
        drv=$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA \(UMD \)\{0,1\}Version: *\([0-9][0-9]*\.[0-9][0-9]*\).*/\2/p' | head -1)
        if [ -n "$drv" ]; then
            tk=$("$CUDA_HOME/bin/nvcc" --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\),.*/\1/p')
            [ "$(printf '%s\n%s\n' "$tk" "$drv" | sort -V | head -1)" = "$tk" ] || exit 1
        fi
    )
}

if [ "${FORCE_SETUP:-0}" = 1 ] || ! _ce_ok; then
    if ! "$_ce_src/scripts/setup_deps.sh"; then
        echo "cuda_env.sh: no usable CUDA toolkit/NCCL here and installing them failed." >&2
        echo "cuda_env.sh: run 'make deps' in src/ on the login node, then resubmit." >&2
        unset -f _ce_ok; unset _ce_src
        return 1 2>/dev/null || exit 1
    fi
fi

# env.sh expands possibly unset variables (LD_LIBRARY_PATH); keep the caller's -u
case $- in *u*) _ce_u=1 ;; *) _ce_u=0 ;; esac
set +u
. "$DEPS/env.sh"
if [ "$_ce_u" = 1 ]; then set -u; fi
unset _ce_u
NVCC=$CUDA_HOME/bin/nvcc
export NVCC

echo "cuda:      $CUDA_HOME ($("$NVCC" --version | sed -n 's/.*release \([0-9.]*\),.*/\1/p'))"
echo "cccl:      ${CCCL_HOME:-toolkit}"
echo "nccl:      ${NCCL_HOME:-system paths}"

unset -f _ce_ok
unset _ce_src
