# sb-maxcut: simulated bifurcation on GPU for Max-Cut

Max-Cut asks for the partition of the nodes of a weighted graph that maximises the total weight of
the edges between the two parts. Written with one spin s_i in {-1, +1} per node, it becomes
the minimisation of an Ising energy, E(s) = sum_{i<j} w_ij s_i s_j, since the cut is
(W - E(s)) / 2, with W the total weight.
The project solves it with simulated bifurcation (SB) in its ballistic (bSB) and discrete (dSB)
forms: every spin is a particle that oscillates and then bifurcates towards -1 or +1, and all spins
are updated at once. Many independent replicas run together, so the dominant cost of a step is
the product J·S between the coupling matrix and the signs of all the replicas.

## What is implemented and compared

- a sequential reference of SB in C++ and an independent reference in Python (NumPy);
- SB with OpenMP on the CPU, and simulated annealing, sequential and with OpenMP, as the baseline;
- GPU variants of SB: the product with cuBLAS in FP32 and with cuBLASLt in INT8, a fused kernel
  in CUDA Tile, a fused kernel in classic CUDA, a bitwise variant and a sparse variant;
- a multi-GPU extension on two Tesla T4, with MPI and NCCL.

Correctness: the exact optimum by brute force on small graphs, dSB trajectories identical bit for
bit between the implementations, the comparison with the Python reference, and the best-known
values of the G-set. Performance is compared with the time to solution TTS99, the expected time
to reach the target cut with 99% probability, together with the quality of the cuts at equal
time.

## Platforms

- a laptop with an NVIDIA RTX 4050 Laptop GPU and an Intel i7-13620H, in WSL2 (Ubuntu);
- the same laptop on Windows native, for the OpenMP scaling over its performance and efficiency
  cores;
- Kaggle notebooks with two NVIDIA Tesla T4.

## Status

Work in progress: the CPU implementations and the baselines are complete and measured; the GPU
implementations are under development.

## Layout

```
include/sbmc/   public headers (no CUDA types)         src/core/   core library
src/cpu/        CPU solvers (OpenMP)                    src/gpu/    GPU code
apps/           command-line programs                   tests/      unit, integration, smoke
python/         Python reference and analysis tools     bench/      campaign configurations
data/           G-set instances and best-known values   scripts/    setup and procedures
docs/           development notes                       third_party/ doctest, CLI11
```

## Quick start

Requirements: Linux or WSL2, GCC 13, CMake 3.28 or newer, Ninja, Python 3 with venv.

```bash
scripts/setup_python.sh          # virtual environment of the Python tests
scripts/fetch_data.sh            # data that is not in git
cmake --preset cpu-strict && cmake --build --preset cpu-strict && ctest --preset cpu-strict
```

For the GPU, `scripts/setup_cuda_pypi.sh` installs a pinned CUDA toolkit from PyPI, without
sudo, and writes the `cuda` and `cuda-strict` presets; then the same three commands with
`--preset cuda`.

## Kaggle validation (two Tesla T4)

`scripts/kaggle/f20k.sh` is the one session of phase 20 on Kaggle: what has never run on sm_75
or on two GPUs (M3, G3b to G9 and O1), with no measurement campaign. Publish the branch first.
In the notebook choose the accelerator GPU T4 x2 and turn Internet on, then run this cell:

```bash
%%bash
set -euo pipefail
REF=fase-20
cd "$(mktemp -d)"
git clone -q https://github.com/simonews/sb-maxcut && cd sb-maxcut
git checkout -q "$REF"
scripts/kaggle/f20k.sh --ref "$REF" --notes "Kaggle GPU T4 x2 F20-R6 validation"
```

It takes 70 to 110 minutes (`--budget-min`, default 150, skips the stages that would start
after the budget is gone). The cell prints `summary.txt`: one line per step and, last,
`F20K_VERDICT: PASS`, `FAIL` or `PARTIAL` (exit 0 for PASS, 1 otherwise, 2 for wrong
arguments, 130 when interrupted). Download
`sbmc_f20k_*.tar.gz` from `/kaggle/working` and, on the laptop, unpack it with

```bash
mkdir -p results/f20/kaggle; tar -xzf ARCHIVE -C results/f20/kaggle
```

A session consumes GPU quota while it is open: stop it once the archive is downloaded. On the
laptop, with a clean tree, the `cuda` build and one GPU,
`scripts/kaggle/f20k.sh --smoke --ref smoke --notes "F20-R6 smoke"` runs the same script
without the steps that need two GPUs (`SKIP (smoke)`) and ends with `F20K_VERDICT: SMOKE_PASS`;
outside Kaggle the outputs go to `~/sbmc_logs/f20k` unless `--out` says otherwise.

## Documentation

`docs/dev-notes.md` holds the development notes: they are not maintained, and the documentation
is rewritten when the project is complete.

## Course and license

Project of the course High Performance Computing, Università della Calabria. MIT License (see
`LICENSE`). Third-party code: doctest and CLI11 in `third_party/` (see `third_party/README.md`);
the G-set files in `data/gset/` are third-party data (see `data/README.md`).
