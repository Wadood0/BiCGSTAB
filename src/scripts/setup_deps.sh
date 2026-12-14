#!/bin/bash
# Make sure everything the build needs is there, installing what is missing
# into DEPS without root:
#   - a CUDA toolkit (nvcc, cudart, Thrust/CUB, NVTX) the GPU driver can run
#   - a CUB with cub::DeviceTransform (main_cub, main_nccl); toolkits before
#     CUDA 13 need a newer header-only CCCL next to them
#   - NCCL (main_nccl)
#   - cuBLAS, only with WITH_CUBLAS=1 (the reference build)
# The result goes into DEPS/env.sh (sourced by scripts/cuda_env.sh and so by
# every Slurm job) and DEPS/env.mk (read by the Makefile).
#
# usage: scripts/setup_deps.sh       (or: make deps)
#
# RUN IT ONCE ON THE LOGIN NODE before submitting jobs: compute nodes often
# have no internet access. A job that finds nothing usable runs it too, which
# works where the node can download.
#
# A toolkit that is already there (an environment module, $CUDA_HOME, nvcc on
# PATH, /usr/local/cuda, /usr) is used when it compiles the test programs and
# is not newer than the driver. Otherwise the toolkit is installed from
# NVIDIA's redistributable archives (only the parts needed: ~150 MB, or
# ~1 GB with cuBLAS), NCCL from NVIDIA's PyPI wheel and CCCL from its GitHub
# release. Downloads are checked against their published sha256. Re-running is
# cheap: anything already installed is reused.
#
# Settings from the environment:
#   DEPS           install prefix                          (default: <repo>/deps)
#   CUDA_VERSION   toolkit to install, X.Y or X.Y.Z        (default: the newest
#                  release the driver supports; 12.8 when no GPU is visible, as
#                  on a login node - the JRCAI nodes' 570 driver runs 12.8)
#   FORCE_INSTALL  1 = install a toolkit into DEPS even if one is found
#   WITH_CUBLAS    1 = cuBLAS too                          (default: 0)
#   WITH_NCCL      0 = skip NCCL                           (default: 1)
#   CUDA_MODULE    environment module to try for CUDA      (default: cuda)
#   NCCL_MODULE    environment module to try for NCCL      (default: nccl)
#   NCCL_VERSION   NCCL wheel to install                   (default: 2.26.5 for
#                  CUDA 12, the version on the JRCAI nodes; newest for CUDA 13+)
#   CCCL_TAG       CCCL release to install                 (default: v2.8.5)

set -euo pipefail

SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ROOT=$(dirname "$SRC")
DEPS=${DEPS:-$ROOT/deps}
WITH_CUBLAS=${WITH_CUBLAS:-0}
WITH_NCCL=${WITH_NCCL:-1}
FORCE_INSTALL=${FORCE_INSTALL:-0}
CCCL_TAG=${CCCL_TAG:-v2.8.5}
REDIST=https://developer.download.nvidia.com/compute/cuda/redist

log(){ echo "[setup_deps] $*"; }
die(){ echo "[setup_deps] ERROR: $*" >&2; exit 1; }

for tool in curl tar xz python3; do
    command -v "$tool" > /dev/null || die "$tool is needed and not on PATH"
done

mkdir -p "$DEPS/downloads"
DEPS=$(cd "$DEPS" && pwd)

# Two jobs starting at once must not install into the same place together.
if command -v flock > /dev/null; then
    exec 9> "$DEPS/.lock"
    flock 9
fi

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

case $(uname -m) in
    x86_64)  REDIST_ARCH=linux-x86_64; WHEEL_ARCH=x86_64 ;;
    aarch64) REDIST_ARCH=linux-sbsa;   WHEEL_ARCH=aarch64 ;;
    *) die "unsupported CPU architecture $(uname -m)" ;;
esac

# ---- helpers ----

ver_le(){   # ver_le A B: A <= B as versions
    [ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | head -1)" = "$1" ]
}

major_minor(){ echo "$1" | cut -d. -f1-2; }

# Highest CUDA version the driver supports ("12.8"), empty with no GPU. Newer
# nvidia-smi prints "CUDA UMD Version", older "CUDA Version".
driver_cuda(){
    command -v nvidia-smi > /dev/null || return 0
    nvidia-smi 2>/dev/null | sed -n 's/.*CUDA \(UMD \)\{0,1\}Version: *\([0-9][0-9]*\.[0-9][0-9]*\).*/\2/p' | head -1
}

nvcc_version(){ "$1/bin/nvcc" --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9.]*\),.*/\1/p'; }

# download URL FILE SHA256: into DEPS/downloads, resumed and retried, checked
download(){
    local url=$1 out=$DEPS/downloads/$2 sha=${3:-}
    if [ -f "$out" ] && [ -n "$sha" ] && echo "$sha  $out" | sha256sum -c --status; then
        return 0
    fi
    log "downloading $url"
    curl -fsSL --retry 8 --retry-all-errors --retry-delay 3 -C - -o "$out.part" "$url" \
        || die "download failed: $url"
    if [ -n "$sha" ] && ! echo "$sha  $out.part" | sha256sum -c --status; then
        rm -f "$out.part"
        die "checksum mismatch for $url"
    fi
    mv "$out.part" "$out"
}

# Environment modules are only defined in login shells; load their init if
# needed. Failures are fine: most clusters here have no modules at all.
try_module(){
    local name=$1
    if ! type module > /dev/null 2>&1; then
        for init in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do
            if [ -f "$init" ]; then set +u; . "$init" > /dev/null 2>&1 || true; set -u; break; fi
        done
    fi
    type module > /dev/null 2>&1 || return 1
    set +u
    module load "$name" > /dev/null 2>&1
    local rc=$?
    set -u
    return $rc
}

# ---- test programs: compiled, never run, so no GPU is needed ----

cat > "$TMP/hello.cu" <<'EOF'
__global__ void k(int* p){ *p = 1; }
int main(){ k<<<1, 1>>>(nullptr); return cudaDeviceSynchronize() != cudaSuccess; }
EOF

cat > "$TMP/cub_test.cu" <<'EOF'
#include <thrust/device_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <cub/cub.cuh>
#include <cuda/std/functional>
#include <nvtx3/nvToolsExt.h>
struct twice { __host__ __device__ double operator()(int i) const { return 2.0 * i; } };
int main(){
    thrust::device_vector<double> out(4);
    thrust::counting_iterator<int> first(0);
    nvtxRangePushA("test");
    cudaError_t e = cub::DeviceTransform::Transform(first, out.begin(), out.size(), twice{});
    nvtxRangePop();
    return e != cudaSuccess;
}
EOF

cat > "$TMP/nccl_test.cu" <<'EOF'
#include <nccl.h>
int main(){ int v = 0; return ncclGetVersion(&v) != ncclSuccess; }
EOF

cat > "$TMP/cublas_test.cu" <<'EOF'
#include <cublas_v2.h>
int main(){ cublasHandle_t h; return cublasCreate(&h) != CUBLAS_STATUS_SUCCESS; }
EOF

# Any arch the toolkit supports will do for a compile test.
TEST_ARCH=sm_80

cccl_flags(){
    [ -n "$1" ] && echo "-I$1/thrust -I$1/cub -I$1/libcudacxx/include"
    return 0
}

nccl_flags(){
    [ -n "$1" ] && echo "-I$1/include -L$1/lib -Xlinker -rpath=$1/lib"
    return 0
}

# compiles CUDA_HOME CCCL_HOME: does the CUB test build with this toolkit?
cub_compiles(){
    # shellcheck disable=SC2046
    "$1/bin/nvcc" -std=c++17 --extended-lambda -arch=$TEST_ARCH $(cccl_flags "$2") \
        -c "$TMP/cub_test.cu" -o "$TMP/cub_test.o" > "$TMP/cub_test.log" 2>&1
}

nccl_links(){   # CUDA_HOME NCCL_HOME
    # shellcheck disable=SC2046
    "$1/bin/nvcc" -arch=$TEST_ARCH $(nccl_flags "$2") "$TMP/nccl_test.cu" \
        -o "$TMP/nccl_test" -lnccl > "$TMP/nccl_test.log" 2>&1
}

cublas_links(){   # CUDA_HOME
    "$1/bin/nvcc" -arch=$TEST_ARCH "$TMP/cublas_test.cu" -o "$TMP/cublas_test" -lcublas \
        > "$TMP/cublas_test.log" 2>&1
}

# ---- 1. CUDA toolkit ----

DRIVER_CUDA=$(driver_cuda)
log "GPU driver supports CUDA: ${DRIVER_CUDA:-unknown (no GPU visible here)}"

usable_toolkit(){   # CUDA_HOME
    local home=$1 v
    [ -x "$home/bin/nvcc" ] || return 1
    v=$(nvcc_version "$home")
    [ -n "$v" ] || return 1
    if [ -n "$DRIVER_CUDA" ] && ! ver_le "$(major_minor "$v")" "$DRIVER_CUDA"; then
        log "  $home: CUDA $v is newer than the driver ($DRIVER_CUDA), skipped"
        return 1
    fi
    # catches a host gcc this nvcc does not support, or a broken install
    if ! "$home/bin/nvcc" -std=c++17 -arch=$TEST_ARCH -c "$TMP/hello.cu" -o "$TMP/hello.o" > "$TMP/hello.log" 2>&1; then
        log "  $home: CUDA $v cannot compile here, skipped:"
        head -5 "$TMP/hello.log" | sed 's/^/      /'
        return 1
    fi
    if [ "$WITH_CUBLAS" = 1 ] && ! cublas_links "$home"; then
        log "  $home: CUDA $v has no cuBLAS, skipped"
        return 1
    fi
    log "  $home: CUDA $v"
    return 0
}

install_toolkit(){
    local want=${CUDA_VERSION:-${DRIVER_CUDA:-12.8}} releases rel manifest prefix
    releases=$(curl -fsSL --retry 5 "$REDIST/" | grep -o 'redistrib_[0-9][0-9.]*\.json' \
               | sed 's/^redistrib_//; s/\.json$//' | sort -uV) \
        || die "cannot reach $REDIST (no internet here? run 'make deps' on the login node)"
    if echo "$releases" | grep -qx "$want"; then
        rel=$want
    else
        # newest release whose X.Y is at most the wanted X.Y
        rel=""
        for r in $releases; do
            if ver_le "$(major_minor "$r")" "$(major_minor "$want")"; then rel=$r; fi
        done
    fi
    [ -n "$rel" ] || die "no CUDA release <= $want in $REDIST"

    prefix=$DEPS/cuda-$rel
    if [ -f "$prefix/.complete" ] && usable_toolkit "$prefix"; then
        CUDA_HOME=$prefix
        return 0
    fi

    log "installing CUDA $rel into $prefix"
    manifest=redistrib_$rel.json
    download "$REDIST/$manifest" "$manifest"

    # The parts this project needs; each exists only in some releases
    # (cuda_cccl became cccl, CUDA 13 split out cuda_crt and libnvvm, ...).
    local comps="cuda_nvcc cuda_cudart cuda_cccl cccl cuda_nvtx cuda_crt libnvvm libnvptxcompiler cuda_culibos cuda_sanitizer_api"
    if [ "$WITH_CUBLAS" = 1 ]; then comps="$comps libcublas"; fi
    python3 -I - "$DEPS/downloads/$manifest" "$REDIST_ARCH" $comps > "$TMP/parts" <<'EOF'
import json, sys
manifest, arch, comps = sys.argv[1], sys.argv[2], sys.argv[3:]
data = json.load(open(manifest))
for c in comps:
    entry = data.get(c, {}).get(arch)
    if entry:
        print(entry["relative_path"], entry["sha256"])
EOF
    grep -q cuda_nvcc "$TMP/parts" || die "CUDA $rel has no nvcc for $REDIST_ARCH"

    rm -rf "$prefix"
    mkdir -p "$prefix"
    while read -r path sha; do
        download "$REDIST/$path" "$(basename "$path")" "$sha"
        tar -xJf "$DEPS/downloads/$(basename "$path")" -C "$prefix" --strip-components=1
    done < "$TMP/parts"

    # The archives put libraries in lib/; installers and some tools expect
    # lib64/ and targets/<arch>/ as well.
    [ -e "$prefix/lib64" ] || ln -s lib "$prefix/lib64"
    local tdir
    tdir=targets/$(uname -m)-linux
    [ "$REDIST_ARCH" = linux-sbsa ] && tdir=targets/sbsa-linux
    mkdir -p "$prefix/$tdir"
    [ -e "$prefix/$tdir/include" ] || ln -s ../../include "$prefix/$tdir/include"
    [ -e "$prefix/$tdir/lib" ]     || ln -s ../../lib "$prefix/$tdir/lib"

    usable_toolkit "$prefix" || die "the installed CUDA $rel does not work (see above)"
    touch "$prefix/.complete"
    ln -sfn "cuda-$rel" "$DEPS/cuda"
    CUDA_HOME=$prefix
}

CUDA_HOME_IN=${CUDA_HOME:-}
CUDA_HOME=""
if [ "$FORCE_INSTALL" != 1 ]; then
    log "looking for a CUDA toolkit"
    candidates=()
    [ -n "$CUDA_HOME_IN" ] && candidates+=("$CUDA_HOME_IN")
    if command -v nvcc > /dev/null; then candidates+=("$(dirname "$(dirname "$(command -v nvcc)")")"); fi
    if try_module "${CUDA_MODULE:-cuda}"; then
        [ -n "${CUDA_HOME:-}" ] && candidates+=("$CUDA_HOME")
        if command -v nvcc > /dev/null; then candidates+=("$(dirname "$(dirname "$(command -v nvcc)")")"); fi
        CUDA_HOME=""
    fi
    candidates+=(/usr/local/cuda /usr "$DEPS/cuda")
    for c in "${candidates[@]}"; do
        if usable_toolkit "$c"; then CUDA_HOME=$c; break; fi
    done
fi
if [ -z "$CUDA_HOME" ]; then
    install_toolkit
fi
CUDA_VER=$(nvcc_version "$CUDA_HOME")
CUDA_MAJOR=${CUDA_VER%%.*}
log "CUDA toolkit: $CUDA_HOME (CUDA $CUDA_VER)"

# ---- 2. CUB with cub::DeviceTransform ----

CCCL_HOME_IN=${CCCL_HOME:-}
CCCL_HOME=""
if cub_compiles "$CUDA_HOME" ""; then
    log "CUB: the toolkit's own"
else
    found=0
    for c in "$CCCL_HOME_IN" "$DEPS/cccl"; do
        if [ -n "$c" ] && [ -d "$c/cub" ] && cub_compiles "$CUDA_HOME" "$c"; then
            CCCL_HOME=$c; found=1; break
        fi
    done
    if [ $found = 0 ]; then
        prefix=$DEPS/cccl-$CCCL_TAG
        if [ ! -f "$prefix/.complete" ]; then
            log "the toolkit's CUB has no DeviceTransform; installing CCCL $CCCL_TAG"
            download "https://github.com/NVIDIA/cccl/archive/refs/tags/$CCCL_TAG.tar.gz" "cccl-$CCCL_TAG.tar.gz"
            rm -rf "$prefix"
            mkdir -p "$prefix"
            tar -xzf "$DEPS/downloads/cccl-$CCCL_TAG.tar.gz" -C "$prefix" --strip-components=1
            touch "$prefix/.complete"
        fi
        if ! cub_compiles "$CUDA_HOME" "$prefix"; then
            cat "$TMP/cub_test.log" >&2
            die "CUB test still fails with CCCL $CCCL_TAG (output above); try another CCCL_TAG"
        fi
        ln -sfn "cccl-$CCCL_TAG" "$DEPS/cccl"
        CCCL_HOME=$DEPS/cccl
    fi
    log "CUB: CCCL at $CCCL_HOME"
fi

# ---- 3. NCCL ----

NCCL_HOME_IN=${NCCL_HOME:-}
NCCL_HOME=""
install_nccl(){
    local pkg=nvidia-nccl-cu$CUDA_MAJOR ver=${NCCL_VERSION:-} url sha file
    if [ -z "$ver" ]; then
        if [ "$CUDA_MAJOR" = 12 ]; then ver=2.26.5; else ver=latest; fi
    fi
    local api=https://pypi.org/pypi/$pkg/json
    [ "$ver" != latest ] && api=https://pypi.org/pypi/$pkg/$ver/json
    curl -fsSL --retry 5 "$api" -o "$TMP/nccl.json" \
        || die "cannot fetch $api (no internet here? run 'make deps' on the login node)"
    read -r ver url sha file < <(python3 -I - "$TMP/nccl.json" "$WHEEL_ARCH" <<'EOF'
import json, sys
data, arch = json.load(open(sys.argv[1])), sys.argv[2]
for u in data["urls"]:
    if u["filename"].endswith(".whl") and arch in u["filename"]:
        print(data["info"]["version"], u["url"], u["digests"]["sha256"], u["filename"])
        break
EOF
    ) || true
    [ -n "${url:-}" ] || die "no $pkg wheel for $WHEEL_ARCH"

    local prefix=$DEPS/nccl-$ver
    if [ ! -f "$prefix/.complete" ]; then
        log "installing NCCL $ver ($pkg) into $prefix"
        download "$url" "$file" "$sha"
        rm -rf "$prefix" "$TMP/wheel"
        python3 -I -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' \
            "$DEPS/downloads/$file" "$TMP/wheel"
        mkdir -p "$prefix"
        cp -r "$TMP/wheel/nvidia/nccl/include" "$TMP/wheel/nvidia/nccl/lib" "$prefix/"
        # the wheel ships only the runtime name; -lnccl needs libnccl.so
        [ -e "$prefix/lib/libnccl.so" ] || ln -s libnccl.so.2 "$prefix/lib/libnccl.so"
        touch "$prefix/.complete"
    fi
    ln -sfn "nccl-$ver" "$DEPS/nccl"
    NCCL_HOME=$DEPS/nccl
}

if [ "$WITH_NCCL" = 1 ]; then
    if nccl_links "$CUDA_HOME" "$NCCL_HOME_IN"; then
        NCCL_HOME=$NCCL_HOME_IN
    elif try_module "${NCCL_MODULE:-nccl}" && [ -n "${NCCL_HOME:-}" ] && nccl_links "$CUDA_HOME" "$NCCL_HOME"; then
        :
    elif [ -d "$DEPS/nccl" ] && nccl_links "$CUDA_HOME" "$DEPS/nccl"; then
        NCCL_HOME=$DEPS/nccl
    else
        NCCL_HOME=""
        install_nccl
        if ! nccl_links "$CUDA_HOME" "$NCCL_HOME"; then
            cat "$TMP/nccl_test.log" >&2
            die "NCCL test does not link with $NCCL_HOME (output above)"
        fi
    fi
    log "NCCL: ${NCCL_HOME:-system paths}"
fi

if [ "$WITH_CUBLAS" = 1 ]; then
    log "cuBLAS: in the toolkit"
fi

# ---- 4. record the result ----

{
    echo "# Written by scripts/setup_deps.sh on $(hostname) at $(date). Do not edit:"
    echo "# re-run 'make deps' (or delete this file) to detect again."
    echo "export CUDA_HOME=\"$CUDA_HOME\""
    echo "export CCCL_HOME=\"$CCCL_HOME\""
    echo "export NCCL_HOME=\"$NCCL_HOME\""
    echo "export BICGSTAB_DEPS_CUBLAS=\"$WITH_CUBLAS\""
    echo "export BICGSTAB_DEPS_NCCL=\"$WITH_NCCL\""
    if [ "$CUDA_HOME" != /usr ]; then
        echo "case \":\$PATH:\" in *\":$CUDA_HOME/bin:\"*) ;; *) export PATH=\"$CUDA_HOME/bin:\$PATH\" ;; esac"
        echo "export LD_LIBRARY_PATH=\"$CUDA_HOME/lib64\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}\""
    fi
    if [ -n "$NCCL_HOME" ]; then
        echo "export LD_LIBRARY_PATH=\"$NCCL_HOME/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}\""
    fi
} > "$DEPS/env.sh.tmp"
mv "$DEPS/env.sh.tmp" "$DEPS/env.sh"

{
    echo "# Written by scripts/setup_deps.sh; read by src/Makefile. Variables given"
    echo "# on the command line or in the environment still win."
    echo "CUDA_HOME ?= $CUDA_HOME"
    echo "CCCL_HOME ?= $CCCL_HOME"
    echo "NCCL_HOME ?= $NCCL_HOME"
} > "$DEPS/env.mk.tmp"
mv "$DEPS/env.mk.tmp" "$DEPS/env.mk"

log "done; settings in $DEPS/env.sh"
