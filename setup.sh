#!/bin/bash
# One-time setup on a Linux workstation. Everything is created inside this
# repository and ignored by Git:
#   external/        pinned Vortex and Triton sources (environment.lock)
#   build/local/     timed SimX, the kernel library and the hand-written baselines
#   .venv/triton     Python 3.10 with Triton 3.3.1, for the compiler and its tests
#   .venv/torch      the same plus CPU-only PyTorch 2.7.1, for the TorchInductor runs
# Requires the Vortex v3.0.1 prebuilt toolchain at $TRITON_VORTEX_TOOLS (default
# ~/tools/vortex). `./setup.sh --compiler-only` skips the PyTorch environment.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$here"
if [ ! -f build/local/build/sw/runtime/libvortex.so ] || [ ! -f experiments/local/native_artifacts.json ]; then
  scripts/local_setup.sh
fi
if [ "${1:-}" = --compiler-only ]; then
  echo 'ready: source scripts/local_env.sh'
  exit 0
fi
uv=$here/.venv/boot/bin/uv
export UV_PYTHON_INSTALL_DIR=$here/.venv/pythons UV_CACHE_DIR=$here/.cache/uv
if [ ! -x .venv/torch/bin/python ]; then
  "$uv" venv -q --python 3.10 .venv/torch
  "$uv" pip install -q --python .venv/torch/bin/python 'torch==2.7.1' --index-url https://download.pytorch.org/whl/cpu
  "$uv" pip install -q --python .venv/torch/bin/python 'triton==3.3.1' 'numpy==2.2.6' setuptools
fi
site=$(.venv/torch/bin/python -c 'import site; print(site.getsitepackages()[0])')
ln -sfn "$here/backend/vortex/backend" "$site/triton/backends/vortex"
echo 'ready: source scripts/local_env.sh (compiler) or source env.sh (TorchInductor)'
