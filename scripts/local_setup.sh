#!/bin/bash
# Build everything a workstation needs inside this repository:
#   external/            pinned Vortex and Triton sources (environment.lock)
#   .venv/triton         Python 3.10 with triton==3.3.1 and numpy==2.2.6
#   build/local/         timed SimX runtime, kernel library and native baselines
# Requires the Vortex v3.0.1 prebuilt toolchain (LLVM 20.1.8, RV32 GNU toolchain,
# libc32, libcrt32) at $TRITON_VORTEX_TOOLS (default ~/tools/vortex).
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
tools=${TRITON_VORTEX_TOOLS:-$HOME/tools/vortex}
work=$project/build/local
jobs=${JOBS:-$(nproc)}
test -x "$tools/llvm-vortex/bin/clang++" || { echo "Vortex toolchain not found at $tools"; exit 1; }
cd "$project"
python3 scripts/bootstrap_sources.py

# Python environment. triton 3.3.1 has no wheel for very new interpreters, so
# uv provides CPython 3.10 without touching the system Python.
if [ ! -x .venv/triton/bin/python ]; then
  python3 -m venv .venv/boot
  .venv/boot/bin/pip install -q uv
  export UV_PYTHON_INSTALL_DIR=$project/.venv/pythons UV_CACHE_DIR=$project/.cache/uv
  .venv/boot/bin/uv venv -q --python 3.10 .venv/triton
  .venv/boot/bin/uv pip install -q --python .venv/triton/bin/python 'triton==3.3.1' 'numpy==2.2.6' setuptools
fi
site=$(.venv/triton/bin/python -c 'import site; print(site.getsitepackages()[0])')
ln -sfn "$project/backend/vortex/backend" "$site/triton/backends/vortex"

# Vortex. The source is copied because third_party builds beside its sources.
mkdir -p "$work/vortex" "$work/build" "$work/tmp"
rsync -a --exclude=.git external/vortex/ "$work/vortex/"
export TMPDIR=$work/tmp MAKEFLAGS=-j$jobs
export CMAKE_POLICY_VERSION_MINIMUM=3.5      # yaml-cpp 0.7 predates CMake 4
# Two host-only adjustments to the build copy, neither of which touches the model:
# accept Ubuntu releases newer than the configure script knows, and do not turn
# newer-GCC warnings in third-party headers into errors.
sed -i 's|noble) osversion="ubuntu/focal";;|noble\|*) osversion="ubuntu/focal";;|' "$work/vortex/configure"
for file in sim/simx/Makefile sw/runtime/simx/Makefile sw/runtime/stub/Makefile; do
  sed -i 's/ -Wfatal-errors -Werror//' "$work/vortex/$file"
done
make -C "$work/vortex/third_party"
cd "$work/build"
"$work/vortex/configure" --xlen=32 --tooldir="$tools"
configs='-DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_NUM_WARPS=16 -DVX_CFG_ISSUE_WIDTH=4'
make -C sw/kernel "CONFIGS=$configs"
make -C sw/runtime/stub
# Builds the timed SimX runtime and checks it: the upstream kernel must report
# cycles=86043 for 64x64x64, the value archived from the cluster build.
env "CONFIGS=$configs" ./ci/blackbox.sh --driver=simx --app=sgemm_tcu_wg_dxa_mcast '--args=-m64 -n64 -k64' | tee "$work/smoke.log"
grep -q 'cycles=86043' "$work/smoke.log" || { echo 'timed SimX does not reproduce the archived smoke cycles'; exit 1; }

cd "$project"
source scripts/local_env.sh
mkdir -p experiments/local
stamp=$(date -u +%Y%m%dT%H%M%SZ)
"$python" scripts/build_native.py --build "$TRITON_VORTEX_BUILD" --logs "experiments/local/native_build_$stamp" \
    --suffix "local_$stamp" --registry "$TRITON_VORTEX_NATIVE_REGISTRY"
echo 'Local environment ready: source scripts/local_env.sh'
