# sb-maxcut: simulated bifurcation on GPU for Max-Cut

Max-Cut asks for the partition of the nodes of a weighted graph that maximises the total weight of
the edges between the two parts. With one spin s_i in {-1, +1} per node it becomes the search for
the lowest energy of an Ising model: the cut is (W - E(s)) / 2, with W the total weight.

This project solves it with **simulated bifurcation** (SB): every spin is a particle that
oscillates around zero and then moves towards -1 or +1, and all spins are updated at once. Many
independent replicas run together, so almost all the time of a step goes into one matrix product,
F = J S. The project implements that product in many ways, on the CPU, on one GPU and on two GPUs,
checks that they give the same results bit for bit, and compares them with an optimised simulated
annealing (SA).

![Positions of the 2000 spins of G22 during a run: they stay near zero, then split towards -1 and +1](results/f21/v1/plots/hist_bsb_G22.png)

*The bifurcation: positions of the 2000 spins of the graph G22, step by step.*

## Main results

Measured on a laptop with an NVIDIA RTX 4050 Laptop GPU (95 W) and an Intel i7-13620H, except where
two Tesla T4 are mentioned.

- **Dense graphs.** On K2000 (complete graph, 2000 nodes) discrete SB on the GPU reaches 99.5% of
  the best-known cut in 0.55 s: 4.1 times faster than the best SA and 22 times faster than the same
  algorithm on the CPU. In the final campaign the CPU was about 1.3 times slower than in earlier
  runs, for a cause not found; with that correction the ratios are about 3.2 and 17.
- **G-set.** The winner depends on the graph: SB on G14, G43 and G48 (2.6 to 5.7 times), a tie on
  G55 and G63, SA on G1 at the best-known cut and on the large sparse graphs G70 and G81. G11 and
  G22 are inconclusive at the best-known cut.
- **Fastest product.** One-bit arithmetic on the Tensor Cores: with 20,000 nodes and 2048 replicas
  a step takes 10.0 ms, against 26.2 ms for INT8 with cuBLASLt and 231 ms for FP32 with cuBLAS.
- **CUDA Tile.** The kernel written in CUDA Tile C++ reaches 83% of the speed of cuBLASLt with few
  replicas and 28% with 2048.
- **Reduced precision.** In ballistic SB, FP16 and BF16 give the same success probability as FP32
  in one half to one third of the time.
- **Two GPUs.** Splitting the rows of J on two T4 is 1.83 to 2.07 times faster and solves complete
  graphs with 150,000 nodes, which do not fit in one of them.

The SA tuning grid has only two values for the final temperature, so the advantages of SB are upper
bounds.

![Time per step against the number of replicas for every implementation, complete graph with 20,000 nodes](results/f21/e4/plots/steps_vs_r_dense_n20000_s1.png)

*Time per step on a complete graph with 20,000 nodes. The labels are the short names below.*

## Implementations and short names

The programs, the result files and the plots use these short names (`--variant` of `sbmc_run`).

| Name | Implementation |
|------|----------------|
| `c0` | sequential reference in C++ (SB, or SA with `--algo sa`) |
| `c1` | SB on the CPU with OpenMP and AVX2 |
| `c2` | SA on the CPU with OpenMP and AVX2 |
| `c4` | discrete SB on the CPU with AVX-VNNI, dense graphs |
| `g1` | GPU, FP32 product with cuBLAS |
| `g2` | GPU, INT8 product with cuBLASLt (the reference of the GPU comparisons) |
| `g3`, `g3c` | GPU, INT8 with CUDA Tile: product and update fused, product only |
| `g3b`, `g3bc` | GPU, INT8 in classic CUDA with WMMA: fused, product only |
| `g4` | GPU, one-bit product with XOR and popcount; `g4b1`, `g4b2` in the plots: 1 or 2 bits per coupling |
| `g5` | GPU, sparse product with cuSPARSE |
| `g6-fp32`, `g6-tf32`, `g6-fp16`, `g6-bf16` | GPU, ballistic SB in four precisions |
| `g8` | SA on the GPU |
| `g9` | GPU, one-bit product on the Tensor Cores, complete graphs with weights ±1 |
| `o1` | GPU, INT8 with J in host memory, for matrices larger than the GPU memory |
| `m1`, `m2`, `m3` | multi-GPU (`--mode` of `sbmc_multi`): replicas split; rows of J split; rows split with computation and communication overlapped |

`dsb` and `bsb` are discrete and ballistic SB. Two more parts have no variant name: the exact solver
by enumeration (`sbmc_bruteforce`) and the independent reference in Python (`python/sbmc_ref`).

## Quick start

Requirements: Linux or WSL2, GCC 13, CMake 3.28 or newer, Ninja, Python 3 with venv.

```bash
scripts/setup_python.sh          # virtual environment of the Python tests
scripts/fetch_data.sh            # data that is not in git
cmake --preset cpu-strict && cmake --build --preset cpu-strict && ctest --preset cpu-strict
```

For the GPU, `scripts/setup_cuda_pypi.sh` installs a pinned CUDA toolkit from PyPI, without sudo,
and writes the `cuda` and `cuda-strict` presets:

```bash
scripts/setup_cuda_pypi.sh
cmake --preset cuda && cmake --build --preset cuda && ctest --preset cuda
```

The `strict` presets forbid fused multiply-add, so that CPU and GPU give the same bits.

An example, discrete SB on G22 with 1024 replicas:

```bash
build/cuda/apps/sbmc_run --instance data/gset/G22 --algo dsb --variant g2 \
  --replicas 1024 --steps 4000 --dt auto --c0 lambda --reps 1
```

With `--variant g5` the cuts are the same and only the time changes.

## Correctness

- The exact optimum, by enumeration, on small graphs.
- Discrete SB computes the field in exact integers: every implementation must give the same
  trajectory as the sequential reference, bit for bit.
- An independent implementation in Python checks the equations.
- Every reported cut is recomputed from the edges or from a new product, in exact integers.
- 53 tests without a GPU, 76 with the GPU of the laptop, 81 on two T4 with MPI and NCCL.

## Reproducing the measurements

The final measurements are in `results/f21/`, with the scripts in `scripts/laptop/` and
`scripts/kaggle/` and the configurations in `bench/configs/`. The scripts check that the solver code
is exactly the measured one, so run them from the tag `fase-21`:

```bash
git checkout fase-21
bash scripts/laptop/f21all.sh "notes"   # about 13 hours on the laptop
```

`scripts/kaggle/f21k.sh` is the session with two T4 (about 5 hours); its header explains how to run
it in a Kaggle notebook.

## Layout

```
include/sbmc/   public headers, no CUDA types     tests/       unit, integration and smoke tests
src/core/       graphs, energy, random numbers    python/      Python reference, campaigns, analysis
src/cpu/        CPU solvers                       bench/       configurations of the campaigns
src/gpu/        GPU engine, products and kernels  scripts/     setup and measurement scripts
src/multi/      two GPUs with MPI and NCCL        data/        G-set graphs and best-known values
apps/           command-line programs             results/     CSV files and plots
cmake/          build options                     third_party/ doctest, CLI11
```

`docs/dev-notes.md` and `CHANGELOG.md` are the notes of the development, delivery by delivery.

## References

- H. Goto, K. Tatsumura, A. R. Dixon, *Combinatorial optimization by simulating adiabatic
  bifurcations in nonlinear Hamiltonian systems*, Science Advances 5(4), eaav2372, 2019.
- H. Goto et al., *High-performance combinatorial optimization based on classical mechanics*,
  Science Advances 7(6), eabe7953, 2021.

The sources of the best-known cuts are in `data/best_known.csv`.

## Course and license

Project of the course High Performance Computing, Università della Calabria, by Vito Simone
Goffredo. MIT License (see `LICENSE`). Third-party code: doctest and CLI11 in `third_party/` (see
`third_party/README.md`); the G-set files in `data/gset/` are third-party data (see
`data/README.md`).
