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

`scripts/kaggle/f21k.sh` is the last session of the project on Kaggle (phase 21): E11 again
with the groups of phase 16 and one replica file per configuration, M3 (72 configurations),
long runs of about 5 s per repetition, P2P (INFO), the equalities M3 = M2 = G2, the analysis
of E11 against phase 16 and E4 on the T4 (144 points), with the frozen solver code of
`fase-20`. Publish the branch first. In the notebook choose the accelerator GPU T4 x2 and turn
Internet on, then run this cell with the full SHA of `fase-21` in `COMMIT`:

```bash
%%bash
set -euo pipefail
REF=fase-21
COMMIT=<sha completo>
cd "$(mktemp -d)"
git clone -q https://github.com/simonews/sb-maxcut && cd sb-maxcut
git checkout -q "$REF"
test "$(git rev-parse HEAD)" = "$COMMIT"
scripts/kaggle/f21k.sh --ref "$REF" --commit "$COMMIT" --notes "Kaggle GPU T4 x2 F21 E11" ||
  echo "f21k.sh exit $?"
```

and then this Python cell, which shows the link of the newest archive:

```python
from pathlib import Path
from IPython.display import FileLink
FileLink(str(max(Path("/kaggle/working").glob("sbmc_f21k_*.tar.gz"),
                 key=lambda p: p.stat().st_mtime).relative_to(Path.cwd())))
```

By the timings of phase 16 the whole session takes about 5 h 20 min (the calculation is in the
header of the script). `--budget-min` (default 360, the estimate with a margin) skips the groups
that would start after the budget is gone (PARTIAL); P2P and E4 on the T4 are INFO for the
budget. A session of this length runs best without the browser: Save Version, then Save & Run
All (Commit), with GPU T4 x2 and Internet on in the settings of the notebook; the files of
`/kaggle/working` are then kept as the output of the version. The cell prints `summary.txt`:
one line per step and configuration, the key lines of the analyses and, last, `F21K_VERDICT:
PASS`, `FAIL` or `PARTIAL` (exit 0 for PASS, 1 otherwise, 2 for wrong arguments, 130 when
interrupted) followed by the path of the archive. In an interactive session download
`sbmc_f21k_*.tar.gz` at once: Kaggle deletes `/kaggle/working` at the end of an interactive
session unless a version is saved. On the laptop, unpack it with

```bash
mkdir -p results/f21/kaggle; tar -xzf ARCHIVE -C results/f21/kaggle
```

and commit the folder (its `e11/raw/`, the replica files, is ignored by git). A session
consumes GPU quota while it is open: stop it once the archive is downloaded. On the laptop,
with a clean tree, the `cuda` preset built with MPI and NCCL in `build/cuda-mpi` and one GPU,
`scripts/kaggle/f21k.sh --smoke --ref smoke --notes "F21-R4 smoke"` runs the same script with
small sizes, MPI with two processes on the same GPU, M3 with MPI only and E4 on 12 points, and
ends with `F21K_VERDICT: SMOKE_PASS`; outside Kaggle the outputs go to `~/sbmc_logs/f21k`
unless `--out` says otherwise. The scripts of the earlier sessions, `f16k.sh` (E11 of phase 16)
and `f20k.sh` (the validation of phase 20 on sm_75), stay in `scripts/kaggle/`.

## Documentation

`docs/dev-notes.md` holds the development notes: they are not maintained, and the documentation
is rewritten when the project is complete.

## Course and license

Project of the course High Performance Computing, Università della Calabria. MIT License (see
`LICENSE`). Third-party code: doctest and CLI11 in `third_party/` (see `third_party/README.md`);
the G-set files in `data/gset/` are third-party data (see `data/README.md`).
