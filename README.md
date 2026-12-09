# Triton Compiler for Vortex

Jiahao Zhang and Jonathan Yin · UCLA CS254A course project, 2026

A Triton backend for the open-source RISC-V GPU [Vortex](https://github.com/vortexgpgpu/vortex).
It takes Triton's tensor IR (TTIR), lowers a tested subset of it to C++ for the
threads of one Vortex block (CTA), and compiles that with the Vortex LLVM
toolchain to an RV32 binary. Tile loads that the compiler can prove to be
rectangles of a matrix become transfers of the DXA tile loader, and `tl.dot`
becomes the WGMMA instruction of the tensor unit. A second part runs Triton
kernels that PyTorch's TorchInductor generates.

This repository is the self-contained continuation of the course project. It
holds the compiler, its kernels, baselines, tests and benchmark runner, and the
TorchInductor experiment. The measurement archive, the reports and the cluster
scripts of the course project are not copied here.

## What it does today

Measured in the course project on timed SimX (cycle-level simulation; one RV32
core, 16 warps of 4 threads, issue width 4, 16 KiB of local memory, tensor unit
and DXA enabled). Speed is reference cycles / kernel cycles, so a higher number
is faster. Every output was compared with a float64 CPU reference.

| Kernel | Result of the generated code |
| --- | --- |
| GEMM, N = 64 to 1024 | 74% to 100% of the speed of the fastest hand-written kernel (tile depth 64, no DXA multicast) |
| Fused causal attention, S = 64 to 1024 | 65% to 113% of the speed of a hand-written four-stage pipeline with the same exp and FP16 rounding |
| GEMM 256, against plain thread loops | 65x faster with the tensor unit and DXA (tier T2 against T0) |
| TorchInductor kernels | 25 of 27 small PyTorch functions run entirely on Vortex and match PyTorch |

The generated GEMM is behind at small sizes because it pays a larger fixed cost
per block, and behind at tile depth 8 because it reloads its accumulator from
local memory for every K tile. These numbers come from the course project's
runs; this repository carries the code that produced them, not the run records.

## Layout

```text
backend/vortex/       the compiler: lowering.py (TTIR to C++), affine.py (tile proof),
                      backend/ (Triton backend: compiler stages and SimX launcher), runtime/ (device helpers)
kernels/              Triton kernels: gemm.py, attention.py, vector_add.py, copy.py
baselines/            CPU references and hand-written Vortex kernels (GEMM, attention pipeline)
benchmarks/           cases, the runner (one process per run) and manifests of benchmark cells
tests/                unit and device tests of the compiler, the baselines and the attention kernel
scripts/              setup, environment, test runner, manifest runner, compile-time measurement
experiments/configs/  vortex.json, the hardware configuration every build and run uses
environment.lock      pinned commits of Vortex, Triton and the Vortex submodules

run.py                runs PyTorch functions on Vortex through TorchInductor (second half of this page)
functions.py          the PyTorch functions it runs; add a case here
inductor/             the parts behind run.py: generator, launcher, additions to the lowering,
                      Inductor's generated modules and the recorded results
setup.sh, env.sh      one-time setup; environment for the TorchInductor runs
```

## Requirements

- Linux with GCC, CMake, make, rsync, git and Python 3 with `venv`.
- The Vortex v3.0.1 prebuilt toolchain (LLVM 20.1.8 for Vortex, the RV32 GNU
  toolchain, libc32, libcrt32) in `~/tools/vortex`, or in the directory named by
  `TRITON_VORTEX_TOOLS`. Vortex's build instructions describe how to install it
  (its `ci/toolchain_install.sh`, which `configure` generates).
- Network access during setup, and about 2.5 GB of disk. No GPU.

## Setup

```bash
./setup.sh                  # or: ./setup.sh --compiler-only  (no PyTorch, about 1.3 GB less)
```

The script fetches Vortex and Triton at the commits in `environment.lock`,
builds timed SimX with the tensor and DXA configuration, builds the hand-written
baselines, and creates two Python 3.10 environments: `.venv/triton` (Triton
3.3.1, NumPy 2.2.6) and `.venv/torch` (the same plus CPU-only PyTorch 2.7.1).
It stops unless Vortex's own `sgemm_tcu_wg_dxa_mcast` kernel reports 86,043
cycles for 64×64×64, the value of the course project's build. Everything it
creates (`external/`, `build/`, `.venv/`, `.cache/`) is ignored by Git.

Two host-only changes are applied to the build copy under `build/local/vortex`,
never to `external/`: the configure script accepts Ubuntu releases newer than it
lists, and `-Werror` is removed from the simulator Makefiles because newer GCC
versions warn inside third-party headers. Neither changes the simulated model.

## Use the compiler

```bash
source scripts/local_env.sh          # sets $python (.venv/triton) and the Vortex paths

# compile one kernel and print the time of each stage (no simulation)
mkdir -p build/cache
$python scripts/compile_time/measure.py gemm build/cache/gemm

# every unit and device test, one process per test
$python scripts/local_tests.py --jobs 6
$python scripts/local_tests.py --match test_wgmma      # a subset

# benchmark cells: generated and hand-written kernels on timed SimX
$python scripts/local_matrix.py --manifest benchmarks/manifests/smoke.json --jobs 4
$python scripts/local_matrix.py --manifest benchmarks/manifests/final_45.json --jobs 6 --case gemm_256
```

Records, logs and build artifacts of these runs go to `experiments/local/`,
which is not in Git. A manifest row names a case from `benchmarks/cases/`, an
implementation (`triton_t0` to `triton_t3`, or a hand-written `native_*`
kernel) and the compiler options. The three manifests:

| Manifest | Content |
| --- | --- |
| `smoke.json` | Five small cells: four hand-written kernels and one generated GEMM |
| `final_45.json` | The selected options of the course project for tiers T1, T2 and T3: GEMM 64 to 1024 and attention S = 64 to 1024 at D = 64 and 128 |
| `matched_baselines.json` | Hand-written kernels at equal tile depth and with matched math, the same-flag ablation of T1 and T3, and tile sweeps |

One simulation uses one host thread and advances roughly 60 to 120 thousand
device cycles per second. Shapes up to 256 finish within minutes, 512 takes 5
to 25 minutes, and 1024 takes one to three hours.

The compiler tiers: T0 is plain thread loops, T1 adds WGMMA for `tl.dot`, T2
adds DXA for tile loads (the tier of all reported results), and T3 also fetches
the next tile while the current one is multiplied.

## Scope and limits

- Simulated only: timed SimX, one hardware configuration. No FPGA run.
- A tested subset of Triton 3.3.1: masked loads and stores, pointwise
  expressions, loops, reductions, and dots with FP16 inputs and an FP32
  accumulator. Unsupported forms stop compilation with an error.
- Kernels are launched through the benchmark runner and the tests, not through
  Triton's `kernel[grid](...)` call.
- `backend/vortex` and `benchmarks/run.py` keep a rule from the course cluster:
  without `TRITON_VORTEX_LOCAL=1` they only run on the cluster's nodes and under
  the directory named by `TRITON_VORTEX_SCRATCH`. `scripts/local_env.sh` sets
  `TRITON_VORTEX_LOCAL=1`.

## Where the code comes from

The compiler, kernels, baselines, benchmarks and tests are copied from the
course project at its final state (December 2026). Changes made for this
repository:

- The cluster scratch directory and the default toolchain directory were fixed
  paths; they are now `TRITON_VORTEX_SCRATCH` and `~/tools/vortex`.
- `environment.lock` keeps the pinned commits, the target and the tool versions;
  the records of the cluster environment were removed.
- Not copied: the experiment archive and reports, the Slurm job scripts and
  report generators, the RTL (Verilator) cross-check scripts, and
  `benchmarks/summarize_dxa.py`, which reads that archive.

Vortex is licensed under Apache-2.0 and Triton under MIT; both are fetched by
`setup.sh` and are not part of this repository. The hand-written GEMM baseline
and the GEMM stage of the attention pipeline compile Vortex's
`sgemm_tcu_wg_dxa_mcast` regression kernel from `external/` unchanged;
`baselines/vortex_native/gemm_deep/kernel.cpp` is a modified copy of it.

## TorchInductor kernels on Vortex

A first step toward `torch.compile` on Vortex. PyTorch's compiler
(TorchInductor) generates the Triton code for common PyTorch functions; that
code is compiled by the Vortex backend of this repository and run on timed
SimX. Nothing in this part is hand-written Triton.

Status (measured 2026-12-06): of 27 small cases, 25 run entirely on Vortex and
match PyTorch, 1 runs partly on Vortex, and 1 produces no Triton kernel at all.
This is a small-size verification, not a tested feature. `backend/vortex` is
not modified for it; the additions are a subclass in
`inductor/vortex_extension.py`.

### What runs

```
a PyTorch function                                                    functions.py
  └─ torch.compile ─▶ TorchInductor writes a module: Triton kernels + call()   inductor/generate.py
        └─ call() runs unchanged; each kernel is compiled for Vortex            inductor/inductor_on_vortex.py
              └─ backend/vortex + four small additions                          inductor/vortex_extension.py
                    └─ timed SimX, output compared with PyTorch                 run.py
```

Inductor's module does two things: it holds the kernel sources, and its
`call()` allocates the intermediate buffers and launches the kernels in order.
Both are used exactly as generated. The only substitution is the object
Inductor uses to compile and launch a kernel, which here compiles for Vortex
and launches on the simulator.

### Results

Reference is the same PyTorch function in float64; pass bound
`1e-4 + 1e-4·|reference|`, the bound of the small compiler tests.
Inputs are 8×16 float32 unless the name says otherwise. "Compiler alone" is
the result without `inductor/vortex_extension.py`.

| Function | Kernels on Vortex | Device cycles | Max error | Result | Compiler alone |
| --- | ---: | ---: | ---: | --- | --- |
| softmax | 1 | 293,385 | 3.3e-08 | PASS | rejected |
| softmax, XBLOCK=1 | 1 | 137,088 | 3.3e-08 | PASS | rejected |
| softmax 5×7 | 4 | 96,343 | 2.1e-08 | PASS | rejected |
| softmax 3×100 | 1 | 879,525 | 1.0e-08 | PASS | rejected |
| softmax 32×64 | 1 | 2,207,593 | 3.9e-08 | PASS | rejected |
| softmax, inputs ×10 | 1 | 293,427 | 1.5e-07 | PASS | rejected |
| log_softmax | 1 | 327,868 | 4.0e-07 | PASS | rejected |
| relu | 1 | 4,682 | 0 | PASS | PASS |
| leaky_relu | 1 | 4,573 | 8.2e-10 | PASS | PASS |
| sigmoid | 1 | 140,743 | 6.6e-08 | PASS | PASS |
| tanh | 1 | 23,558 | 6.2e-08 | PASS | rejected |
| gelu | 1 | 196,404 | 9.6e-08 | PASS | rejected |
| silu | 1 | 142,304 | 2.7e-07 | PASS | PASS |
| x + 0.5·y | 1 | 5,803 | 1.2e-07 | PASS | PASS |
| clamp | 1 | 5,280 | 0 | PASS | rejected |
| abs | 1 | 4,846 | 0 | PASS | rejected |
| exp | 1 | 141,316 | 6.8e-07 | PASS | PASS |
| log | 1 | 150,500 | 8.7e-08 | PASS | rejected |
| sqrt | 1 | 5,755 | 5.7e-08 | PASS | rejected |
| rsqrt | 1 | 5,930 | 1.6e-07 | PASS | rejected |
| sum over rows | 1 | 4,596 | 2.9e-07 | PASS | PASS |
| mean over rows | 1 | 4,691 | 1.8e-08 | PASS | rejected |
| max over rows | 1 | 6,644 | 0 | PASS | rejected |
| mean squared error (scalar) | 1 | 14,220 | 7.0e-08 | PASS | rejected |
| layer_norm | 1 | 11,120 | 2.3e-07 | PASS | rejected |
| attention (softmax(QKᵀ/√d)·V) | 1 | 157,484 | 1.1e-07 | partly on Vortex | rejected |
| linear (x·Wᵀ + b) | 0 | – | 5.5e-07 | not on Vortex | not on Vortex |

Three things to read from this:

- **Matrix products are not Triton kernels in Inductor by default.** `linear`
  becomes one library call (`addmm`), and attention becomes two library
  matmuls around one Triton softmax kernel. Those library calls ran in PyTorch
  on the host, so `linear` did not touch Vortex and attention only ran its
  softmax there. Reaching the tensor-unit path of the compiler from PyTorch needs
  Inductor's Triton matmul template (its `max-autotune` mode), which was not
  tried.
- **Inductor chooses the kernel structure by shape.** Softmax is one fused
  kernel for most shapes, and four chained elementwise kernels for 5×7; `call()`
  passes the buffers between them.
- **Cycle counts are not tuned.** The kernels use plain SIMT code (no tensor
  unit, no DXA) and library math; the functions that call `exp` or `log` are
  the slow ones. Do not compare these with the GEMM or attention numbers
  above.

### What the compiler needed

Alone, the compiler runs 7 of the 26 cases that produce Triton kernels and
rejects the rest with an error (`inductor/results/without_extension.json`).
Four additions in `inductor/vortex_extension.py` (154 lines with comments, a
subclass of the lowering) make all 26 compile:

1. Reductions whose combine step has several operations. The compiler lowers
   sum and max with one operation; Inductor's NaN-propagating max is compare,
   compare, or, select.
2. The float comparison `une` (true when unordered or not equal), used by the
   same NaN-propagating max and min (`relu` does not need it, `clamp` does).
3. More elementwise math: `log` and `abs`, and the functions Triton reaches
   through its `libdevice` module (`tanh`, `erf`, `sqrt`, `rsqrt`), lowered to
   the device C library.
4. `tl.debug_barrier()`, which Inductor places before a store into a buffer
   the kernel also reads; on Vortex it is the CTA barrier.

The launcher also had to handle a kernel parameter that is a compile-time
constant (the element count of a scalar output).

Everything else in the generated kernels (masked loads and stores, index
arithmetic with division and remainder, broadcast, select, exp, sum) was
already supported.

### How the pieces were connected without a GPU

- Inductor emits Triton only for GPU tensors. Its experimental setting
  `cpu_backend = "triton"` makes it emit Triton for CPU tensors instead.
- While generating code Inductor asks Triton for its active driver. `env.sh`
  makes the Vortex driver of this repository that driver.
- PyTorch then tries to compile the kernels itself for a "cpu" Triton target
  and fails, because no such backend is installed. That failure is expected and
  comes after the module has been written; `inductor/generate.py` reports it
  and keeps the module.

### Not done

- `torch.compile(f)(x)` does not run on Vortex by itself. Generation and
  execution are two steps, and PyTorch's own launch fails as described above.
- Matrix products on Vortex from PyTorch (see above), FP16, and anything larger
  than 32×64.
- XBLOCK (x elements per program) is fixed per case. Inductor's autotuner,
  which would choose it, is bypassed.
- Kernels with 2-D grids or with a loop over the reduction dimension (what
  Inductor emits for large reductions) are refused by the launcher here.
- One input set per case. NaN and infinity inputs were not tried, although the
  additions are about NaN handling.
- Every kernel launch starts a new process and a new simulated device, because
  this SimX revision allows one device lifetime per process.

### Run it

```bash
source env.sh                        # after ./setup.sh
$python run.py                       # all cases, several minutes; rewrites inductor/results/*.json
$python run.py --only gelu_8x16      # one case
$python run.py --without-extension   # what the compiler alone accepts
```

To add a function, add a `Case` to `functions.py`. If the compiler rejects a
kernel, the message names the operation to add in
`inductor/vortex_extension.py`.

### Files

| Path | Content |
| --- | --- |
| `run.py` | Runs the cases and compares with PyTorch |
| `functions.py` | The PyTorch functions and their small input shapes |
| `inductor/generate.py` | Makes Inductor write its module for one case into `inductor/generated/` |
| `inductor/generated/` | Inductor's output plus the order of the graph inputs. One comment per kernel (the path of Inductor's cache file) is made relative; nothing else is edited |
| `inductor/inductor_on_vortex.py` | Runs a generated module with its kernels on Vortex |
| `inductor/vortex_extension.py` | The additions to the lowering |
| `inductor/results/with_extension.json`, `without_extension.json` | Per-case results, with per-kernel cycles |
| `inductor/results/runs/` | Per launch: TTIR, generated C++, LLVM IR, assembly, binary, buffers, log (written by `run.py`, not in Git) |
| `env.sh` | Environment for these runs |
