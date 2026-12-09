# Source on a workstation after scripts/local_setup.sh. Mirrors compute_env.sh
# without the cluster's node table: one timed SimX build inside the project.
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export TRITON_VORTEX_LOCAL=1
export TRITON_VORTEX_TOOLS=${TRITON_VORTEX_TOOLS:-$HOME/tools/vortex}
export TRITON_VORTEX_BUILD=$project/build/local/build
export TRITON_VORTEX_EVIDENCE=$project/experiments/local
export TRITON_VORTEX_NATIVE_REGISTRY=$project/experiments/local/native_artifacts.json
export TRITON_VORTEX=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$project${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$TRITON_VORTEX_BUILD/sw/runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TMPDIR=$project/build/local/tmp
python=$project/.venv/triton/bin/python
