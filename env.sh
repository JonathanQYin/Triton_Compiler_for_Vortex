# Source this for the TorchInductor runs (run.py, inductor/generate.py). It is the
# compiler environment of scripts/local_env.sh with the Python that has PyTorch,
# and with inductor/results/ and build/ as output directories.
# For the compiler, its tests and its benchmarks, source scripts/local_env.sh.
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$repo/scripts/local_env.sh"
export TRITON_VORTEX_EVIDENCE=$repo/inductor/results
export TMPDIR=$repo/build/tmp
export TORCHINDUCTOR_CACHE_DIR=$repo/build/inductor_cache
export TRITON_CACHE_DIR=$repo/build/triton_cache
export TRITON_VORTEX_WORK=$repo/build/compile
mkdir -p "$TMPDIR" "$TRITON_VORTEX_WORK" "$TRITON_VORTEX_EVIDENCE"
python=$repo/.venv/torch/bin/python
