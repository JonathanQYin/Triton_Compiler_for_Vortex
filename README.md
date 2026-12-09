# Triton Compiler for Vortex

Jiahao Zhang and Jonathan Yin · UCLA CS254A course project, 2026

A compiler backend that runs [Triton](https://github.com/triton-lang/triton)
kernels on [Vortex](https://github.com/vortexgpgpu/vortex), the open-source
RISC-V GPU.

## What it does

- **Compiles Triton to Vortex.** The backend lowers Triton's tensor IR to C++
  for the threads of a Vortex block and builds an RV32 binary with the Vortex
  LLVM toolchain.
- **Uses the Vortex accelerators.** `tl.dot` becomes the WGMMA instruction of
  the tensor unit. Tile loads that are rectangles of a matrix become transfers
  of the DXA tile loader.
- **Runs and checks the result.** Kernels run on timed SimX, the cycle-level
  Vortex simulator, and every output is compared with a CPU reference.
- **Runs PyTorch functions.** TorchInductor generates Triton kernels for
  ordinary PyTorch functions, and those kernels run on Vortex.

On timed SimX the generated GEMM reaches 74% to 100% of the speed of the
fastest hand-written Vortex kernel (N = 64 to 1024), and the generated fused
attention reaches 65% to 113% of a hand-written pipeline. Of 27 small PyTorch
functions, 25 run entirely on Vortex and match PyTorch.

## Setup

You need Linux with GCC, CMake, make, rsync, git and Python 3, and the Vortex
v3.0.1 prebuilt toolchain in `~/tools/vortex` (or in `$TRITON_VORTEX_TOOLS`).
No GPU is needed.

```bash
./setup.sh                    # about 6 minutes and 2.5 GB
./setup.sh --compiler-only    # without PyTorch
```

The script fetches Vortex and Triton at the commits in `environment.lock`,
builds the simulator and the hand-written baselines, and creates the Python
environments. Everything it creates stays inside this folder.

## Use the compiler

```bash
source scripts/local_env.sh

# compile the GEMM kernel and print the time of each stage
$python scripts/compile_time/measure.py gemm build/cache/gemm

# run the tests (239 tests, about 5 minutes)
$python scripts/local_tests.py
$python scripts/local_tests.py --match test_wgmma

# run benchmarks on the simulator
$python scripts/local_matrix.py --manifest benchmarks/manifests/smoke.json
$python scripts/local_matrix.py --manifest benchmarks/manifests/final_45.json --case gemm_256
```

A manifest lists benchmark cells: a case from `benchmarks/cases/`, an
implementation and the compiler options. Results go to `experiments/local/`.

| Implementation | Meaning |
| --- | --- |
| `triton_t0` | Generated code, plain thread loops |
| `triton_t1` | Generated code with WGMMA |
| `triton_t2` | Generated code with WGMMA and DXA (the reported results) |
| `triton_t3` | T2 that also fetches the next tile while multiplying |
| `native_*` | Hand-written Vortex kernels for comparison |

Shapes up to 256 finish within minutes. N = 1024 takes one to three hours.

## Run PyTorch functions

```bash
source env.sh
$python run.py                     # all 27 functions
$python run.py --only gelu_8x16    # one function
```

To add a function, add a `Case` to `functions.py`. Details and per-function
results are in [`inductor/README.md`](inductor/README.md).

## Layout

```text
backend/vortex/   the compiler: lowering, tile analysis, Triton backend, device helpers
kernels/          Triton kernels: GEMM, attention, vector add, copy
baselines/        CPU references and hand-written Vortex kernels
benchmarks/       benchmark cases, runner and manifests
tests/            unit and device tests
scripts/          setup, environment, test and benchmark runners
run.py            runs PyTorch functions on Vortex
functions.py      the PyTorch functions
inductor/         the parts behind run.py, generated kernels and recorded results
```

## Limits

- Simulation only, with one hardware configuration (`experiments/configs/vortex.json`).
- A tested subset of Triton 3.3.1. Unsupported code stops with a compile error.
- `torch.compile(f)(x)` does not yet run on Vortex in one step, and matrix
  products from PyTorch still run on the host.
