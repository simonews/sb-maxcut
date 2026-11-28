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

## Documentation

`docs/dev-notes.md` holds the development notes: they are not maintained, and the documentation
is rewritten when the project is complete.

## Course and license

Project of the course High Performance Computing, Università della Calabria. MIT License (see
`LICENSE`). Third-party code: doctest and CLI11 in `third_party/` (see `third_party/README.md`);
the G-set files in `data/gset/` are third-party data (see `data/README.md`).
