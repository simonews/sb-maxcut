#!/usr/bin/env python3
"""sbmc_e4: E4 of phase 21 (reference document, sections 14.2, 14.3 and 14.5, plots 3 and 4): the
time per step of every variant as a function of R, its place on the measured roofline, the
crossings between variants and the anomaly of G9 at n 32000 (E4b), from the campaign of
scripts/laptop/f21e4.sh in results/f21/e4.

Usage (from the repository root, or with --root):
  python3 python/sbmc_e4.py analyze [--root R] [--plan laptop|t4] [--dir DIR]

Plan (shared with f21e4.sh through plan_main): the instances dense_n8000_s1, dense_n20000_s1
(--dense N --instance-seed 1, --dt 1.25), dense_n32000_s1 and G81 (--instance data/gset/G81,
--dt 0.5), all with --c0 auto, --seed 1, --target none, --warmup 1, --reps 5 and the telemetry of
sbmc_run; the series of SERIES on the R of R_GPU (GPU) or R_CPU (CPU), 408 points in the order
instance, series, R. Every point is runs/<instance>/<series>_R<R>.csv with the stderr of sbmc_run
in the .log next to it; one probe per instance and series (<series>_probe.csv, R 1, --steps 20,
--warmup 0, --reps 1). Steps of a point, for repetitions of about T = 2000 ms: t(R) is the median
over the 5 repetitions of t_run_ms / steps of the point; guess(1) = t of the probe, guess(2) =
t(1), guess(R) = t(R/2) clip(t(R/2) / t(R/4), 1, 2) for R >= 4; M(R) = clamp(ceil(T / guess(R)),
20, 200000). A point is complete when its file has 5 rows of results schema 2 with steps = M(R)
computed from the files present (the same files give the same M). E4b: dense_n32000_s1, R 1024,
A = g9 automatic and B = g9 --bmma-config k256_128x64, in the order A1 B1 A2 B2 A3 B3, each with
M = clamp(ceil(10000 / t), 20, 200000) from t of the point g9 R 1024 at 32000, in e4b/<A|B><k>.csv
and .log. Roofs: micro_start.csv (sbmc_bench bandwidth and compute, round 1) and micro_end.csv
(round 2) of sbmc_bench; gpu_log.csv, the log of nvidia-smi (fields of src/gpu/gpu_sampler.hpp).

Operations: nnz counts every edge once (dense: n(n - 1) / 2), so the work of a step is
4 nnz R = 2 n (n - 1) R operations (the 2 N^2 R of section 8.6), also on G81, for every series;
gops = 4 nnz R / t. The bit variants count equivalent operations: the roof popc of sbmc_bench
counts 64 per 32-bit word and bmma two per bit product (as sbmc_g4.py and sbmc_g9.py).

Traffic model per step (bytes_model), with P = n rounded up to a multiple of 128 (the N_pad of the
engine, kSbFp32PadMultiple) and Q = P R; the energy reductions and the copies of the best signs
are neglected, as in the existing models:
  g1          = 4 P^2 + 36 Q: the model of sbmc_g2.py (summarize_steps: FP32 J and signs, F, x, y);
  g2          = P^2 + 27 Q: sbmc_g2.py, sbmc_g3.bytes_model("g2");
  g3, g3c     = sbmc_g3.bytes_model (P^2 + 22 Q, P^2 + 27 Q);
  g3b, g3bc   = sbmc_g3b.bytes_model (the models of g3 and g3c);
  g4b1, g4b2  = sbmc_g4.bytes_model (P^2 / 8 + 27.25 Q, P^2 / 4 + 4 P + 27.25 Q);
  g6-fp32, g6-tf32 = 4 P^2 + 28 Q and g6-fp16, g6-bf16 = 2 P^2 + 28 Q (src/gpu/sb_ballistic*,
              sb_fp32_host.cpp with eval_every 0): per step LtRealField::run reads J (b P^2, b = 4
              for FP32 and TF32, kept in float, 2 for FP16 and BF16) and s[0] (b Q) and writes F
              (FP32, 4 Q); bsb_step reads F, x and y (12 Q) and writes x and y (8 Q) and, for FP16
              and BF16, s[0] = encode(x) (2 Q; for FP32 and TF32 s[0] aliases x): 4 + 4 + 12 + 8 =
              2 + 4 + 12 + 8 + 2 = 28 bytes per element;
  g9          = P^2 / 8 + 27.25 Q (src/gpu/sb_bmma*): BmmaProduct::run packs the INT8 signs (reads
              Q, writes Q / 8 words) and bmma_field reads J with one bit per coupling (P^2 / 8,
              the BitsMatrix of G4) and the words (Q / 8) and writes F (INT32, 4 Q); then the update
              of the engine (launch_sb_fp32_step) as in G2 (22 Q): the model of g4b1;
  g5          = 4 (P + 1) + 10 m + 27 Q, m = edges (src/gpu/sb_sparse_host.cpp, sb_rows.hpp): the
              CSR of P rows has int32 offsets (4 (P + 1)), int32 columns and INT8 values of 2 m
              nonzeros (5 bytes each); cusparseSpMM reads the row-major INT8 signs (Q, once in this
              minimum model: the rows gathered by every nonzero are taken from the cache) and
              writes F (INT32, 4 Q); sb_rows_step_element reads F, x, y and s[cur] (13 Q) and
              writes x, y and s[1 - cur] (9 Q).
intensity = 4 nnz R / bytes_model (operations per byte); the CPU series (c1, c4) have no model.

Compute roof of a series (the median of the two rounds, read with roofs_of of sbmc_micro.py and,
for bmma and bmma256, from the micro rows as sbmc_g9.py): g1 and g6-fp32 ffma; g6-fp16 and g6-bf16
hmma; g6-tf32 none (sbmc_bench has no TF32 kernel: memory roof only, a NOTE line); g2, g3, g3c,
g3b, g3bc imma; g4b1, g4b2 popc; g9 the larger of bmma and bmma256 (when PASS); g5 none (cuSPARSE
SpMM INT8, no roof of its own in sbmc_bench); c1, c4 no roofline. attainable_gops = min(compute
roof, intensity x dram_read), roof_fraction = gops / attainable_gops, above_dram = 1 when gops
exceeds the DRAM roof at the intensity of the point, gops > intensity x dram_read (J probably
served by L2; a point above a compute roof alone is not counted).

tuning_ms (the median over the 5 recorded calls of the lines "sbmc_run: <variant> call=..." of the
.log) is spent in product.prepare, before the instant t1 of the engine (src/gpu/sb_fp32_host.cpp):
it is inside t_prep_ms, not inside t_run_ms, so tuning_fraction = tuning_ms / t_run_ms (median) is a
ratio, not a share of t_run_ms. algorithm is the configuration chosen in the 6 calls of the point
(warm-up and repetitions), "mixed" when it changes.

Outputs in results/f21/e4:
  e4_steps.csv   one row per complete point: instance, n, nnz, series, variant, algo, platform, R,
                 steps, reps, ms_per_step (median), q1_ms, q3_ms, run_s (median of t_run_ms / 1000),
                 gops, bytes_model, intensity, roof_compute, roof_compute_gops, roof_dram_gbs,
                 attainable_gops, roof_fraction, above_dram, algorithm, tuning_ms,
                 tuning_fraction, clock_mhz (median of sm_clock_avg_mhz), temp_max_c, power_w
                 (median of power_avg_w);
  e4_cross.csv   instance, a, b, common_r, d_first, d_last, crossing: R* of every change of sign of
                 d(R) = ln t_a - ln t_b on the common R, interpolated linearly in ln R and joined by
                 ";" (an R with d = 0 between opposite signs is R*), else always_a (a faster
                 everywhere) or always_b; n/a without common R;
  e4_winners.csv instance, R, gpu_first, gpu_first_ms, gpu_second, gpu_second_ms,
                 ratio_second_first, cpu_best, cpu_best_ms, ratio_cpu_gpu (R <= 256 on the dense
                 instances with CPU points);
  e4_roofs.csv   name, unit, start, end, median, ratio (end / start);
  e4b.csv        one row per launch (form, k, steps, ms_per_step median, iqr_ms, clock_mhz,
                 power_w, temp_max_c, run_s, tiles of its calls) and a last row "all" with
                 ratio_forced_over_auto (median of the 15 repetitions of B over that of A),
                 clock_ratio (median clock of B over A) and normalized = ratio x clock_B / clock_A;
  plots/         steps_vs_r_<instance>, roofline_<instance>, e4b, telemetry (PNG and PDF);
  analysis.txt   the lines below, also on stdout.
Lines: "ROOF <name> start=<x> end=<x> ratio=<x>"; "NOTE ..."; "WINNER <instance> R=<a>-<b>
<series>" (bands of consecutive R with the same fastest GPU series); "CPU <instance>
R=<1|16|256> best=<c1|c4> ratio_to_gpu=<x>"; "CROSS <instance> <a> <b> R*=<...>"; "FRACTION
<instance> <series> R=1 <f> R=<max> <f> roof=<name>"; "CLOCK median=<MHz> p5=<MHz>
low_points=<n> temp_max=<C> power_median=<W>" (over the GPU points; low: the median clock of the
point below 0.9 times the median of the campaign); "E4B ratio=<x> clock_ratio=<x> normalized=<x>
chosen=<tile>"; "E4_DONE". Numbers with 4 significant digits; "none" when undefined.

Plan t4 (E4 on the Tesla T4 of the Kaggle session, scripts/kaggle/f21k.sh; --plan t4 --dir DIR,
also as the first arguments of plan_main): dense_n8000_s1 and dense_n20000_s1, the series g1, g2,
g3b, g4b1, g9 (dsb) and g6-fp16 (bsb) with the options of the laptop plan on R 1 .. 2048: 144
points and 12 probes in DIR/runs (DIR relative to the root, or absolute), the same rule of the
steps, roofs from DIR/micro_start.csv and DIR/micro_end.csv; no CPU series and no E4b (the session
adds --device 0). Outputs in DIR: e4t4_steps.csv, e4t4_cross.csv (g4b1-g2, g9-g2, g9-g4b1, g3b-g2,
g2-g1), e4t4_winners.csv, e4t4_roofs.csv, the plots steps_vs_r and roofline of the two instances
and analysis.txt with the lines ROOF, WINNER, CROSS, FRACTION, CLOCK and "E4T4_DONE"; counts has
e4b=0 and 720 expected report lines. The laptop plan is the default and does not change.

Incomplete points are left out of the analysis (the campaign script reports them). Exit status:
0 success; 1 error in the data (a file with another header, a row of another series, no
micro_start.csv, NumPy or matplotlib missing); 2 error of the command line. Messages on stderr
start with "sbmc_e4: ". Standard library, NumPy and matplotlib (Agg backend).
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sbmc_g3  # noqa: E402
import sbmc_g3b  # noqa: E402
import sbmc_g4  # noqa: E402
import sbmc_micro  # noqa: E402
from sbmc_tts import RESULTS_COLUMNS_2  # noqa: E402

PROG = "sbmc_e4"
EXIT_OK, EXIT_DATA, EXIT_USAGE = 0, 1, 2
E4_DIR = Path("results/f21/e4")
T_MS = 2000.0
T_E4B_MS = 10000.0
M_MIN, M_MAX = 20, 200000
REPS = 5  # recorded repetitions, after one warm-up
CALLS = REPS + 1
PROBE_STEPS = 20
R_GPU = tuple(2 ** k for k in range(12))  # 1 .. 2048
R_CPU = tuple(2 ** k for k in range(9))  # 1 .. 256
PAD = sbmc_g4.PAD  # 128, kSbFp32PadMultiple
E4B_TILE = "k256_128x64"
E4B_ORDER = (("A", 1), ("B", 1), ("A", 2), ("B", 2), ("A", 3), ("B", 3))
GPU_LOG_FIELDS = ("timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,"
                  "utilization.gpu,clocks_event_reasons.active")
FIGURE_SIZE = (8.0, 5.6)
PNG_DPI = 150


class UsageError(Exception):
    pass


class DataError(Exception):
    pass


@dataclass(frozen=True)
class Instance:
    name: str
    n: int
    nnz: int
    args: tuple[str, ...]
    dt: str


@dataclass(frozen=True)
class Series:
    name: str
    algo: str
    variant: str
    extra: tuple[str, ...]
    platform: str
    roof: str  # name of the compute roof, "" for none, "bmma*" for the larger of the two BMMA


def dense(n: int, dt: str = "1.25") -> Instance:
    return Instance(f"dense_n{n}_s1", n, n * (n - 1) // 2,
                    ("--dense", str(n), "--instance-seed", "1"), dt)


INSTANCES = (dense(8000), dense(20000), dense(32000),
             Instance("G81", 20000, 40000, ("--instance", "data/gset/G81"), "0.5"))
SERIES = {s.name: s for s in (
    Series("g1", "dsb", "g1", (), "gpu", "ffma"),
    Series("g2", "dsb", "g2", (), "gpu", "imma"),
    Series("g3", "dsb", "g3", (), "gpu", "imma"),
    Series("g3c", "dsb", "g3c", (), "gpu", "imma"),
    Series("g3b", "dsb", "g3b", (), "gpu", "imma"),
    Series("g3bc", "dsb", "g3bc", (), "gpu", "imma"),
    Series("g4b1", "dsb", "g4", (), "gpu", "popc"),
    Series("g4b2", "dsb", "g4", ("--bit-encoding", "2"), "gpu", "popc"),
    Series("g9", "dsb", "g9", (), "gpu", "bmma*"),
    Series("g6-fp32", "bsb", "g6-fp32", ("--eval-every", "0"), "gpu", "ffma"),
    Series("g6-tf32", "bsb", "g6-tf32", ("--eval-every", "0"), "gpu", ""),
    Series("g6-fp16", "bsb", "g6-fp16", ("--eval-every", "0"), "gpu", "hmma"),
    Series("g6-bf16", "bsb", "g6-bf16", ("--eval-every", "0"), "gpu", "hmma"),
    Series("c1", "dsb", "c1", ("--threads", "16"), "cpu", ""),
    Series("c4", "dsb", "c4", ("--threads", "16"), "cpu", ""),
    Series("g5", "dsb", "g5", (), "gpu", ""),
)}
DENSE_GPU = ("g1", "g2", "g3", "g3c", "g3b", "g3bc", "g4b1", "g4b2", "g9", "g6-fp32", "g6-tf32",
             "g6-fp16", "g6-bf16")
DENSE_CPU = ("c1", "c4")
BLOCKS = {
    "dense_n8000_s1": DENSE_GPU + DENSE_CPU,
    "dense_n20000_s1": DENSE_GPU + DENSE_CPU,
    "dense_n32000_s1": ("g2", "g4b1", "g9"),
    "G81": ("g5", "g2"),
}
PAIRS_DENSE = (("g4b1", "g2"), ("g9", "g2"), ("g9", "g4b1"), ("g3", "g2"), ("g3b", "g2"),
               ("g2", "g1"), ("g6-fp16", "g6-fp32"), ("c4", "c1"))
PAIRS = {"dense_n8000_s1": PAIRS_DENSE, "dense_n20000_s1": PAIRS_DENSE,
         "dense_n32000_s1": (("g9", "g2"), ("g9", "g4b1"), ("g4b1", "g2")),
         "G81": (("g5", "g2"),)}
CPU_REPORT_R = (1, 16, 256)
T4_SERIES = ("g1", "g2", "g3b", "g4b1", "g9", "g6-fp16")
T4_PAIRS = (("g4b1", "g2"), ("g9", "g2"), ("g9", "g4b1"), ("g3b", "g2"), ("g2", "g1"))
LAPTOP_PLAN = (INSTANCES, BLOCKS, PAIRS, E4_DIR, E4B_ORDER)
PLAN = "laptop"
PREFIX = "e4"
REPORT = re.compile(r"sbmc_run: (\S+) call=(\d+) replicas=(\d+) (?:product=(\S+) )?"
                    r"candidates=(\d+) chosen=(-?\d+) tuning_ms=(\S+) algorithm=(.*)")

STEP_COLUMNS = ["instance", "n", "nnz", "series", "variant", "algo", "platform", "R", "steps",
                "reps", "ms_per_step", "q1_ms", "q3_ms", "run_s", "gops", "bytes_model",
                "intensity", "roof_compute", "roof_compute_gops", "roof_dram_gbs",
                "attainable_gops", "roof_fraction", "above_dram", "algorithm", "tuning_ms",
                "tuning_fraction", "clock_mhz", "temp_max_c", "power_w"]
CROSS_COLUMNS = ["instance", "a", "b", "common_r", "d_first", "d_last", "crossing"]
WINNER_COLUMNS = ["instance", "R", "gpu_first", "gpu_first_ms", "gpu_second", "gpu_second_ms",
                  "ratio_second_first", "cpu_best", "cpu_best_ms", "ratio_cpu_gpu"]
ROOF_TABLE_COLUMNS = ["name", "unit", "start", "end", "median", "ratio"]
E4B_COLUMNS = ["form", "k", "steps", "ms_per_step", "iqr_ms", "clock_mhz", "power_w",
               "temp_max_c", "run_s", "tiles", "ratio_forced_over_auto", "clock_ratio",
               "normalized"]
ROOF_NAMES = ("dram_read", "l2_read", "ffma", "imma", "hmma", "popc")
ROOF_UNITS = {"dram_read": "GB/s", "l2_read": "GB/s"}


# --- The plan ------------------------------------------------------------------------------


def use_plan(name: str, directory: str | None = None) -> None:
    """Select the plan read by the functions of this module: laptop (the default, results/f21/e4)
    or t4 (the directory DIR of --dir)."""
    global PLAN, PREFIX, INSTANCES, BLOCKS, PAIRS, E4_DIR, E4B_ORDER
    if name == "laptop" and directory is None:
        INSTANCES, BLOCKS, PAIRS, E4_DIR, E4B_ORDER = LAPTOP_PLAN
        PLAN, PREFIX = "laptop", "e4"
    elif name == "t4" and directory:
        INSTANCES = (dense(8000), dense(20000))
        BLOCKS = {inst.name: T4_SERIES for inst in INSTANCES}
        PAIRS = {inst.name: T4_PAIRS for inst in INSTANCES}
        E4_DIR, E4B_ORDER = Path(directory), ()
        PLAN, PREFIX = "t4", "e4t4"
    elif name == "t4":
        raise UsageError("--plan t4 requires --dir DIR")
    elif name == "laptop":
        raise UsageError("--dir applies to --plan t4 only")
    else:
        raise UsageError(f"unknown plan {name!r} (laptop or t4)")


def plan_options(argv: Sequence[str]) -> list[str]:
    """Remove the leading --plan NAME and --dir DIR of plan_main and select the plan."""
    args, options = list(argv), {}
    while args and args[0] in ("--plan", "--dir"):
        if len(args) < 2 or args[0] in options:
            raise UsageError(f"invalid option {args[0]}")
        options[args[0]] = args[1]
        del args[:2]
    use_plan(options.get("--plan", "laptop"), options.get("--dir"))
    return args


def instance_of(name: str) -> Instance:
    for inst in INSTANCES:
        if inst.name == name:
            return inst
    raise UsageError(f"unknown instance {name!r}")


def grid_of(series: str) -> tuple[int, ...]:
    return R_CPU if SERIES[series].platform == "cpu" else R_GPU


def plan() -> list[tuple[str, str, int]]:
    """The 408 points (144 with the plan t4) in the order of the campaign: instance, series, R."""
    return [(inst.name, s, r) for inst in INSTANCES for s in BLOCKS[inst.name]
            for r in grid_of(s)]


def run_args(inst: Instance, series: str) -> list[str]:
    """The options of sbmc_run of a series on an instance, without --replicas, --steps, --warmup,
    --reps, --notes, --tag, --out (f21e4.sh adds them)."""
    s = SERIES[series]
    return [*inst.args, "--algo", s.algo, "--variant", s.variant, *s.extra, "--dt", inst.dt,
            "--c0", "auto", "--seed", "1", "--target", "none"]


def steps_for(guess_ms: float, target_ms: float = T_MS) -> int:
    """M = clamp(ceil(target / guess), 20, 200000)."""
    if not (math.isfinite(guess_ms) and guess_ms > 0):
        raise DataError(f"invalid time per step {guess_ms!r}")
    return min(max(math.ceil(target_ms / guess_ms), M_MIN), M_MAX)


def guess_next(t_half: float, t_quarter: float) -> float:
    """guess(R) = t(R/2) clip(t(R/2) / t(R/4), 1, 2), R >= 4."""
    return t_half * min(max(t_half / t_quarter, 1.0), 2.0)


def runs_dir(root: Path) -> Path:
    return root / E4_DIR / "runs"


def point_path(root: Path, instance: str, series: str, r: int) -> Path:
    return runs_dir(root) / instance / f"{series}_R{r}.csv"


def probe_path(root: Path, instance: str, series: str) -> Path:
    return runs_dir(root) / instance / f"{series}_probe.csv"


def e4b_path(root: Path, form: str, k: int) -> Path:
    return root / E4_DIR / "e4b" / f"{form}{k}.csv"


def read_results(path: Path) -> list[dict[str, str]] | None:
    """The rows of a results schema 2 file; None when the file is missing or empty (a point that
    was not run); DataError for another header or a row with another number of fields."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as error:
        raise DataError(f"cannot read {path}: {error.strerror or error}") from None
    if not text:
        return None
    lines = list(csv.reader(text.splitlines()))
    if lines[0] != RESULTS_COLUMNS_2:
        raise DataError(f"{path}: not a results schema 2 file")
    rows = []
    for number, values in enumerate(lines[1:], start=2):
        if len(values) != len(RESULTS_COLUMNS_2):
            raise DataError(f"{path}:{number}: {len(values)} fields instead of "
                            f"{len(RESULTS_COLUMNS_2)}")
        rows.append(dict(zip(RESULTS_COLUMNS_2, values)))
    return rows


def number(row: dict[str, str], column: str, where: str) -> float:
    try:
        value = float(row[column])
    except ValueError:
        raise DataError(f"{where}: {column} = {row[column]!r} is not a number") from None
    if not math.isfinite(value):
        raise DataError(f"{where}: {column} = {row[column]!r} is not finite")
    return value


def per_step(rows: list[dict[str, str]], where: str) -> list[float]:
    values = []
    for row in rows:
        steps = number(row, "steps", where)
        run = number(row, "t_run_ms", where)
        if steps <= 0 or run <= 0:
            raise DataError(f"{where}: steps and t_run_ms must be > 0")
        values.append(run / steps)
    return values


def complete(rows: list[dict[str, str]] | None, steps: int, reps: int) -> bool:
    return (rows is not None and len(rows) == reps
            and all(r["steps"] == str(steps) for r in rows))


@dataclass
class PointState:
    r: int
    steps: int | None  # None: the files before it are missing
    complete: bool
    ms: float | None  # median time per step of a complete point


def probe_time(root: Path, instance: str, series: str) -> float | None:
    path = probe_path(root, instance, series)
    rows = read_results(path)
    if not complete(rows, PROBE_STEPS, 1):
        return None
    return per_step(rows, str(path))[0]


def series_states(root: Path, instance: str, series: str) -> list[PointState]:
    """M and completeness of every point of a series, computed from the files present."""
    grid = grid_of(series)
    times: dict[int, float] = {}
    states = []
    first = probe_time(root, instance, series)
    for k, r in enumerate(grid):
        if k == 0:
            guess = first
        elif k == 1:
            guess = times.get(grid[0])
        else:
            half, quarter = times.get(grid[k - 1]), times.get(grid[k - 2])
            guess = None if half is None or quarter is None else guess_next(half, quarter)
        if guess is None:
            states.append(PointState(r, None, False, None))
            continue
        steps = steps_for(guess)
        path = point_path(root, instance, series, r)
        rows = read_results(path)
        done = complete(rows, steps, REPS)
        ms = statistics.median(per_step(rows, str(path))) if done else None
        if ms is not None:
            times[r] = ms
        states.append(PointState(r, steps, done, ms))
    return states


def e4b_steps(root: Path) -> int | None:
    """M of the launches of E4b, from t of the point g9 R 1024 at 32000 (None while missing, and
    with the plan t4)."""
    if not E4B_ORDER:
        return None
    for state in series_states(root, "dense_n32000_s1", "g9"):
        if state.r == 1024:
            return steps_for(state.ms, T_E4B_MS) if state.complete else None
    return None


def calls_of(log: Path) -> list[tuple[str, ...]]:
    """The report lines "sbmc_run: <variant> call=..." of a log, in order."""
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return []
    return [m.groups() for line in text.splitlines() if (m := REPORT.fullmatch(line.strip()))]


def reporting(series: str) -> bool:
    """The series whose sbmc_run writes one report line per call: the GPU variants but g1."""
    s = SERIES[series]
    return s.platform == "gpu" and s.variant != "g1"


def counts(root: Path) -> dict[str, int]:
    """The counters of the summary of f21e4.sh: complete points and probes, report lines present
    and expected (6 per point and per launch of E4b of the reporting series), GPU rows with a
    clock and GPU rows, complete launches of E4b."""
    result = dict(points=0, probes=0, reports=0, reports_expected=0, telemetry=0, gpu_rows=0,
                  e4b=0)
    for inst in INSTANCES:
        for series in BLOCKS[inst.name]:
            if probe_time(root, inst.name, series) is not None:
                result["probes"] += 1
            for state in series_states(root, inst.name, series):
                path = point_path(root, inst.name, series, state.r)
                if reporting(series):
                    result["reports_expected"] += CALLS
                if not state.complete:
                    continue
                result["points"] += 1
                if reporting(series):
                    variant = SERIES[series].variant
                    result["reports"] += sum(c[0] == variant and c[2] == str(state.r)
                                             for c in calls_of(path.with_suffix(".log")))
                if SERIES[series].platform == "gpu":
                    rows = read_results(path) or []
                    result["gpu_rows"] += len(rows)
                    result["telemetry"] += sum(bool(r["sm_clock_avg_mhz"]) for r in rows)
    steps = e4b_steps(root)
    for form, k in E4B_ORDER:
        result["reports_expected"] += CALLS
        path = e4b_path(root, form, k)
        rows = read_results(path)
        if steps is None or not complete(rows, steps, REPS):
            continue
        result["e4b"] += 1
        result["reports"] += sum(c[0] == "g9" and c[2] == "1024"
                                 for c in calls_of(path.with_suffix(".log")))
        result["gpu_rows"] += len(rows)
        result["telemetry"] += sum(bool(r["sm_clock_avg_mhz"]) for r in rows)
    return result


def plan_main(argv: Sequence[str]) -> int:
    """For scripts/laptop/f21e4.sh and scripts/kaggle/f21k.sh (with the leading options --plan t4
    --dir DIR), from the repository root:
      series                 one line per series: <instance>|<series>|<R,...>|<options>
      probe I S              1 when the probe of series S on instance I is complete, else 0
      steps I S R            "<M> <complete>" of a point, or "none" while the points before it
                             (or the probe) are missing
      e4b FORM K             "<M> <complete>" of a launch of E4b, or "none"
      counts                 "points=<n> probes=<n> reports=<n> reports_expected=<n>
                             telemetry=<n> gpu_rows=<n> e4b=<n>"
    Exit status 0, 1 (data), 2 (usage)."""
    root = Path.cwd()
    try:
        argv = plan_options(argv)
        if not argv:
            raise UsageError("missing command")
        command, args = argv[0], list(argv[1:])
        if command == "series" and not args:
            for inst in INSTANCES:
                for s in BLOCKS[inst.name]:
                    grid = ",".join(str(r) for r in grid_of(s))
                    print(f"{inst.name}|{s}|{grid}|{' '.join(run_args(inst, s))}")
        elif command == "probe" and len(args) == 2:
            instance_of(args[0])
            print(int(probe_time(root, args[0], args[1]) is not None))
        elif command == "steps" and len(args) == 3:
            instance_of(args[0])
            states = series_states(root, args[0], args[1])
            state = next((s for s in states if str(s.r) == args[2]), None)
            if state is None:
                raise UsageError(f"R {args[2]} is not in the grid of {args[1]}")
            print("none" if state.steps is None else f"{state.steps} {int(state.complete)}")
        elif command == "e4b" and len(args) == 2:
            steps = e4b_steps(root)
            if steps is None:
                print("none")
            else:
                rows = read_results(e4b_path(root, args[0], int(args[1])))
                print(f"{steps} {int(complete(rows, steps, REPS))}")
        elif command == "counts" and not args:
            print(" ".join(f"{k}={v}" for k, v in counts(root).items()))
        else:
            raise UsageError(f"invalid command {' '.join(argv)!r}")
    except UsageError as error:
        print(f"{PROG}: {error}", file=sys.stderr)
        return EXIT_USAGE
    except (DataError, KeyError, ValueError) as error:
        print(f"{PROG}: {error}", file=sys.stderr)
        return EXIT_DATA
    return EXIT_OK


# --- Models and roofs ----------------------------------------------------------------------


def padded(n: int) -> int:
    return (n + PAD - 1) // PAD * PAD


def bytes_model(series: str, n: int, r: int, edges: int) -> float | None:
    """Bytes per step of the traffic model of the series (module docstring); None for the CPU."""
    p = padded(n)
    q = p * r
    if series == "g1":
        return 4 * p * p + 36 * q
    if series in ("g2", "g3", "g3c"):
        return sbmc_g3.bytes_model(series, n, r)
    if series in ("g3b", "g3bc"):
        return sbmc_g3b.bytes_model(series, n, r)
    if series in ("g4b1", "g4b2"):
        return sbmc_g4.bytes_model(series, n, r)
    if series in ("g6-fp32", "g6-tf32"):
        return 4 * p * p + 28 * q
    if series in ("g6-fp16", "g6-bf16"):
        return 2 * p * p + 28 * q
    if series == "g9":
        return p * p / 8 + 27.25 * q
    if series == "g5":
        return 4 * (p + 1) + 10 * edges + 27 * q
    return None


def read_micro(path: Path) -> list[dict[str, str]]:
    try:
        return sbmc_micro.read_rows(path, sbmc_micro.MICRO_COLUMNS, "micro schema 1")
    except sbmc_micro.DataError as error:
        raise DataError(str(error)) from None


def roof_values(rows: list[dict[str, str]]) -> dict[str, float]:
    """The roofs of ROOF_NAMES (roofs_of of sbmc_micro, its table restricted to them: E4 runs only
    bandwidth and compute) and bmma, bmma256 (PASS rows, as sbmc_g9.py), in GB/s or GOPS; the
    median over the rounds of the rows."""
    table = sbmc_micro.ROOFS
    sbmc_micro.ROOFS = [roof for roof in table if roof[0] in ROOF_NAMES]
    try:
        values = {roof.name: roof.value for roof in sbmc_micro.roofs_of(rows)}
    except sbmc_micro.DataError as error:
        raise DataError(str(error)) from None
    finally:
        sbmc_micro.ROOFS = table
    for kernel in ("bmma", "bmma256"):
        rates = [float(r["gops"]) for r in rows if r["bench"] == "compute"
                 and r["kernel"] == kernel and r["check"] == "PASS"]
        if any(not (math.isfinite(x) and x > 0) for x in rates):
            raise DataError(f"invalid {kernel} roof")
        if rates:
            values[kernel] = statistics.median(rates)
    if "bmma" not in values:
        raise DataError("no PASS row of the bmma roof")
    return values


@dataclass
class Roofs:
    start: dict[str, float]
    end: dict[str, float] | None
    median: dict[str, float]


def read_roofs(root: Path) -> Roofs:
    start_path, end_path = root / E4_DIR / "micro_start.csv", root / E4_DIR / "micro_end.csv"
    if not start_path.exists():
        raise DataError(f"{start_path} missing: the roofs of the start")
    start_rows = read_micro(start_path)
    start = roof_values(start_rows)
    if not end_path.exists():
        return Roofs(start, None, start)
    end_rows = read_micro(end_path)
    end = roof_values(end_rows)
    median = roof_values(start_rows + end_rows)
    for kernel in ("bmma", "bmma256"):
        both = [v[kernel] for v in (start, end) if kernel in v]
        if both:
            median[kernel] = statistics.median(both)
    return Roofs(start, end, median)


def compute_roof(series: str, roofs: dict[str, float]) -> tuple[str, float | None]:
    name = SERIES[series].roof
    if not name:
        return "", None
    if name == "bmma*":
        best = max((k for k in ("bmma", "bmma256") if k in roofs), key=lambda k: roofs[k])
        return best, roofs[best]
    return name, roofs[name]


# --- Points --------------------------------------------------------------------------------


def quartiles(values: list[float]) -> tuple[float, float, float]:
    if len(values) == 1:
        return values[0], values[0], values[0]
    q1, q2, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return q2, q1, q3


def telemetry(rows: list[dict[str, str]], where: str) -> tuple[float | None, ...]:
    clocks = [number(r, "sm_clock_avg_mhz", where) for r in rows if r["sm_clock_avg_mhz"]]
    temps = [number(r, "temp_max_c", where) for r in rows if r["temp_max_c"]]
    powers = [number(r, "power_avg_w", where) for r in rows if r["power_avg_w"]]
    return (statistics.median(clocks) if clocks else None, max(temps) if temps else None,
            statistics.median(powers) if powers else None)


def check_rows(rows: list[dict[str, str]], path: Path, inst: Instance, series: Series,
               replicas: int) -> None:
    for number_, row in enumerate(rows, start=2):
        where = f"{path}:{number_}"
        expected = dict(schema_version="2", algo=series.algo, variant=series.variant,
                        replicas=str(replicas), n=str(inst.n))
        for column, value in expected.items():
            if row[column] != value:
                raise DataError(f"{where}: {column} = {row[column]!r}, expected {value!r}")


def call_summary(log: Path, variant: str) -> tuple[str, float | None]:
    """The algorithm of the 6 calls of a point ("mixed" when it changes) and the median tuning
    time of the 5 recorded calls (the last 5); ("", None) without report lines."""
    calls = [c for c in calls_of(log) if c[0] == variant][-CALLS:]
    if not calls:
        return "", None
    algorithms = {c[7] for c in calls}
    tuning = [float(c[6]) for c in calls[-REPS:]]
    return (algorithms.pop() if len(algorithms) == 1 else "mixed"), statistics.median(tuning)


def fmt(value: float | int | None) -> str:
    if value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    return repr(float(value))


def short(value: float | None) -> str:
    return "none" if value is None or not math.isfinite(value) else f"{value:.4g}"


def point_rows(root: Path, roofs: Roofs) -> list[dict[str, object]]:
    result = []
    dram = roofs.median["dram_read"]
    for inst in INSTANCES:
        for name in BLOCKS[inst.name]:
            series = SERIES[name]
            for state in series_states(root, inst.name, name):
                if not state.complete:
                    continue
                path = point_path(root, inst.name, name, state.r)
                rows = read_results(path) or []
                check_rows(rows, path, inst, series, state.r)
                where = str(path)
                med, q1, q3 = quartiles(per_step(rows, where))
                run_ms = statistics.median(number(r, "t_run_ms", where) for r in rows)
                ops = 4 * inst.nnz * state.r
                gops = ops / (med * 1e6)
                row: dict[str, object] = dict.fromkeys(STEP_COLUMNS)
                row.update(instance=inst.name, n=inst.n, nnz=inst.nnz, series=name,
                           variant=series.variant, algo=series.algo, platform=series.platform,
                           R=state.r, steps=state.steps, reps=len(rows), ms_per_step=med,
                           q1_ms=q1, q3_ms=q3, run_s=run_ms / 1000, gops=gops)
                if series.platform == "gpu":
                    traffic = bytes_model(name, inst.n, state.r, inst.nnz)
                    intensity = ops / traffic
                    roof_name, roof_gops = compute_roof(name, roofs.median)
                    memory = intensity * dram
                    attainable = memory if roof_gops is None else min(roof_gops, memory)
                    row.update(bytes_model=traffic, intensity=intensity,
                               roof_compute=roof_name, roof_compute_gops=roof_gops,
                               roof_dram_gbs=dram, attainable_gops=attainable,
                               roof_fraction=gops / attainable,
                               above_dram=int(gops > memory))
                algorithm, tuning = call_summary(path.with_suffix(".log"), series.variant)
                clock, temp, power = telemetry(rows, where)
                row.update(algorithm=algorithm, tuning_ms=tuning,
                           tuning_fraction=None if tuning is None else tuning / run_ms,
                           clock_mhz=clock, temp_max_c=temp, power_w=power)
                result.append(row)
    return result


# --- Crossings, winners, E4b ---------------------------------------------------------------


Crossing = tuple[list[int], str, "float | None", "float | None"]


def crossing(curve_a: dict[int, float], curve_b: dict[int, float]) -> Crossing:
    """(common R, the crossing text, d at the first and at the last common R)."""
    common = sorted(set(curve_a) & set(curve_b))
    if not common:
        return [], "n/a", None, None
    d = [math.log(curve_a[r]) - math.log(curve_b[r]) for r in common]
    found = []
    previous = None  # (index, sign) of the last nonzero d
    for k, value in enumerate(d):
        sign = (value > 0) - (value < 0)
        if sign == 0:
            continue
        if previous is not None and previous[1] != sign:
            j = previous[0]
            if j == k - 1:
                lo, hi = math.log(common[j]), math.log(common[k])
                found.append(math.exp(lo + (0 - d[j]) * (hi - lo) / (d[k] - d[j])))
            else:
                found.append(float(common[j + 1]))  # the first R with d = 0 between them
        previous = (k, sign)
    if found:
        text = ";".join(f"{x:.4g}" for x in found)
    elif all(v < 0 for v in d):
        text = "always_a"
    elif all(v > 0 for v in d):
        text = "always_b"
    else:
        text = "n/a"
    return common, text, d[0], d[-1]


def curves(points: list[dict[str, object]]) -> dict[tuple[str, str], dict[int, float]]:
    result: dict[tuple[str, str], dict[int, float]] = {}
    for p in points:
        result.setdefault((str(p["instance"]), str(p["series"])), {})[int(p["R"])] = \
            float(p["ms_per_step"])
    return result


def cross_rows(points: list[dict[str, object]]) -> list[dict[str, object]]:
    table = curves(points)
    rows = []
    for inst in INSTANCES:
        for a, b in PAIRS[inst.name]:
            common, text, first, last = crossing(table.get((inst.name, a), {}),
                                                 table.get((inst.name, b), {}))
            rows.append(dict(instance=inst.name, a=a, b=b,
                             common_r=";".join(str(r) for r in common), d_first=first,
                             d_last=last, crossing=text))
    return rows


def winner_rows(points: list[dict[str, object]]) -> list[dict[str, object]]:
    rows = []
    for inst in INSTANCES:
        mine = [p for p in points if p["instance"] == inst.name]
        for r in R_GPU:
            gpu = sorted((float(p["ms_per_step"]), str(p["series"])) for p in mine
                         if p["R"] == r and p["platform"] == "gpu")
            cpu = sorted((float(p["ms_per_step"]), str(p["series"])) for p in mine
                         if p["R"] == r and p["platform"] == "cpu")
            if not gpu:
                continue
            row: dict[str, object] = dict.fromkeys(WINNER_COLUMNS)
            row.update(instance=inst.name, R=r, gpu_first=gpu[0][1], gpu_first_ms=gpu[0][0])
            if len(gpu) > 1:
                row.update(gpu_second=gpu[1][1], gpu_second_ms=gpu[1][0],
                           ratio_second_first=gpu[1][0] / gpu[0][0])
            if cpu and r <= max(R_CPU):
                row.update(cpu_best=cpu[0][1], cpu_best_ms=cpu[0][0],
                           ratio_cpu_gpu=cpu[0][0] / gpu[0][0])
            rows.append(row)
    return rows


def winner_bands(winners: list[dict[str, object]], instance: str) -> list[tuple[int, int, str]]:
    bands: list[tuple[int, int, str]] = []
    for row in winners:
        if row["instance"] != instance:
            continue
        r, name = int(row["R"]), str(row["gpu_first"])
        if bands and bands[-1][2] == name:
            bands[-1] = (bands[-1][0], r, name)
        else:
            bands.append((r, r, name))
    return bands


def e4b_rows(root: Path) -> tuple[list[dict[str, object]], dict[str, object] | None,
                                  str | None]:
    """The rows of the launches of E4b that are complete, the aggregate row (None unless all six
    are) and the tile chosen by the automatic form."""
    steps = e4b_steps(root)
    rows, values = [], {"A": [], "B": []}
    clocks: dict[str, list[float]] = {"A": [], "B": []}
    chosen: set[str] = set()
    for form, k in E4B_ORDER:
        path = e4b_path(root, form, k)
        data = read_results(path)
        if steps is None or not complete(data, steps, REPS):
            continue
        check_rows(data, path, instance_of("dense_n32000_s1"), SERIES["g9"], 1024)
        where = str(path)
        times = per_step(data, where)
        med, q1, q3 = quartiles(times)
        clock, temp, power = telemetry(data, where)
        tiles = [c[7] for c in calls_of(path.with_suffix(".log")) if c[0] == "g9"][-CALLS:]
        if form == "A":
            chosen.update(tiles)
        values[form].extend(times)
        clocks[form].extend(number(r, "sm_clock_avg_mhz", where) for r in data
                            if r["sm_clock_avg_mhz"])
        row: dict[str, object] = dict.fromkeys(E4B_COLUMNS)
        row.update(form=form, k=k, steps=steps, ms_per_step=med, iqr_ms=q3 - q1,
                   clock_mhz=clock, power_w=power, temp_max_c=temp,
                   run_s=statistics.median(number(r, "t_run_ms", where) for r in data) / 1000,
                   tiles="|".join(dict.fromkeys(tiles)))
        rows.append(row)
    choice = None if not chosen else (chosen.pop() if len(chosen) == 1 else "mixed")
    if len(rows) != len(E4B_ORDER):
        return rows, None, choice
    ratio = statistics.median(values["B"]) / statistics.median(values["A"])
    clock_ratio = None
    normalized = None
    if clocks["A"] and clocks["B"]:
        clock_ratio = statistics.median(clocks["B"]) / statistics.median(clocks["A"])
        normalized = ratio * clock_ratio
    aggregate: dict[str, object] = dict.fromkeys(E4B_COLUMNS)
    aggregate.update(form="all", k="", ratio_forced_over_auto=ratio, clock_ratio=clock_ratio,
                     normalized=normalized)
    return rows, aggregate, choice


# --- Output --------------------------------------------------------------------------------


def write_csv(path: Path, columns: list[str], rows: list[dict[str, object]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow(fmt(row.get(c)) if not isinstance(row.get(c), str) else row[c]
                            for c in columns)


def roof_rows(roofs: Roofs) -> list[dict[str, object]]:
    rows = []
    for name in (*ROOF_NAMES, "bmma", "bmma256"):
        if name not in roofs.start and name not in roofs.median:
            continue
        start = roofs.start.get(name)
        end = roofs.end.get(name) if roofs.end else None
        rows.append(dict(name=name, unit=ROOF_UNITS.get(name, "GOPS"), start=start, end=end,
                         median=roofs.median.get(name),
                         ratio=end / start if start and end else None))
    return rows


def analysis_lines(roofs: Roofs, points, crosses, winners, e4b_aggregate, chosen) -> list[str]:
    lines = []
    for row in roof_rows(roofs):
        lines.append(f"ROOF {row['name']} start={short(row['start'])} end={short(row['end'])} "
                     f"ratio={short(row['ratio'])}")
    if any("g6-tf32" in block for block in BLOCKS.values()):
        lines.append("NOTE g6-tf32: sbmc_bench has no TF32 kernel, only the memory roof applies")
    for inst in INSTANCES:
        for lo, hi, name in winner_bands(winners, inst.name):
            lines.append(f"WINNER {inst.name} R={lo}-{hi} {name}")
    for inst in INSTANCES:
        for r in CPU_REPORT_R:
            row = next((w for w in winners if w["instance"] == inst.name and w["R"] == r), None)
            if row and row["cpu_best"]:
                lines.append(f"CPU {inst.name} R={r} best={row['cpu_best']} "
                             f"ratio_to_gpu={short(row['ratio_cpu_gpu'])}")
    for row in crosses:
        lines.append(f"CROSS {row['instance']} {row['a']} {row['b']} R*={row['crossing']}")
    for inst in INSTANCES:
        for name in BLOCKS[inst.name]:
            mine = sorted((p for p in points if p["instance"] == inst.name
                           and p["series"] == name and p["platform"] == "gpu"),
                          key=lambda p: int(p["R"]))
            if not mine:
                continue
            first = next((p for p in mine if p["R"] == 1), None)
            last = mine[-1]
            roof = str(last["roof_compute"] or "dram")
            lines.append(f"FRACTION {inst.name} {name} R=1 "
                         f"{short(first['roof_fraction'] if first else None)} R={last['R']} "
                         f"{short(last['roof_fraction'])} roof={roof}")
    gpu = [p for p in points if p["platform"] == "gpu"]
    clocks = [float(p["clock_mhz"]) for p in gpu if p["clock_mhz"] is not None]
    temps = [float(p["temp_max_c"]) for p in gpu if p["temp_max_c"] is not None]
    powers = [float(p["power_w"]) for p in gpu if p["power_w"] is not None]
    if clocks:
        import numpy

        median = statistics.median(clocks)
        p5 = float(numpy.percentile(clocks, 5))
        low = sum(c < 0.9 * median for c in clocks)
        lines.append(f"CLOCK median={short(median)} p5={short(p5)} low_points={low} "
                     f"temp_max={short(max(temps) if temps else None)} "
                     f"power_median={short(statistics.median(powers) if powers else None)}")
    else:
        lines.append("CLOCK median=none p5=none low_points=0 temp_max=none power_median=none")
    if not E4B_ORDER:
        lines.append("E4T4_DONE")
        return lines
    if e4b_aggregate:
        lines.append(f"E4B ratio={short(e4b_aggregate['ratio_forced_over_auto'])} "
                     f"clock_ratio={short(e4b_aggregate['clock_ratio'])} "
                     f"normalized={short(e4b_aggregate['normalized'])} chosen={chosen or 'none'}")
    else:
        lines.append(f"E4B ratio=none clock_ratio=none normalized=none chosen={chosen or 'none'}")
    lines.append("E4_DONE")
    return lines


# --- Plots ---------------------------------------------------------------------------------


def pyplot():
    try:
        return sbmc_micro.pyplot()
    except sbmc_micro.DataError as error:
        raise DataError(str(error)) from None


def save(fig, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(stem.with_suffix(".png"), dpi=PNG_DPI)
    import matplotlib.pyplot as plt

    plt.close(fig)


def line_style(series: str) -> str:
    if SERIES[series].platform == "cpu":
        return "--"
    return ":" if series.startswith("g6-") else "-"


def plot_steps(plots: Path, points, inst: Instance) -> None:
    plt = pyplot()
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    table = curves(points)
    for k, name in enumerate(BLOCKS[inst.name]):
        curve = table.get((inst.name, name))
        if not curve:
            continue
        rs = sorted(curve)
        ax.plot(rs, [curve[r] for r in rs], line_style(name), marker="o", markersize=3,
                color=plt.cm.tab20(k % 20), label=name)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("replicas R")
    ax.set_ylabel("time per step (ms)")
    ax.set_title(f"E4: time per step against R, {inst.name}")
    ax.grid(True, which="both", alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    save(fig, plots / f"steps_vs_r_{inst.name}")


def plot_roofline(plots: Path, points, roofs: Roofs, inst: Instance) -> None:
    plt = pyplot()
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    mine = [p for p in points if p["instance"] == inst.name and p["platform"] == "gpu"]
    xs = [float(p["intensity"]) for p in mine]
    lo = min(xs + [0.1]) / 2
    hi = max(xs + [100.0]) * 2
    grid = [lo * (hi / lo) ** (k / 100) for k in range(101)]
    for roof, style in (("dram_read", "-"), ("l2_read", "--")):
        bw = roofs.median[roof]
        ax.plot(grid, [bw * x for x in grid], style, color="black", linewidth=1,
                label=f"{roof} {bw:.0f} GB/s")
    used = sorted({str(p["roof_compute"]) for p in mine if p["roof_compute"]})
    for name in used:
        value = roofs.median[name]
        ax.axhline(value, color="gray", linewidth=0.8)
        ax.text(hi, value, f" {name}", va="center", fontsize=7)
    for k, name in enumerate(BLOCKS[inst.name]):
        series = sorted((p for p in mine if p["series"] == name), key=lambda p: int(p["R"]))
        if series:
            ax.plot([float(p["intensity"]) for p in series], [float(p["gops"]) for p in series],
                    line_style(name), marker="o", markersize=3, color=plt.cm.tab20(k % 20),
                    label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("intensity (operations per byte of the traffic model)")
    ax.set_ylabel("GOPS")
    ax.set_title(f"E4: roofline, {inst.name}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    save(fig, plots / f"roofline_{inst.name}")


def plot_e4b(plots: Path, rows) -> None:
    plt = pyplot()
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    labels = [f"{r['form']}{r['k']}" for r in rows]
    if rows:
        ax.bar(range(len(rows)), [float(r["ms_per_step"]) for r in rows],
               yerr=[float(r["iqr_ms"]) / 2 for r in rows],
               color=["C0" if r["form"] == "A" else "C1" for r in rows])
        ax.set_xticks(range(len(rows)), labels)
        clocks = [r["clock_mhz"] for r in rows]
        if all(c is not None for c in clocks):
            twin = ax.twinx()
            twin.plot(range(len(rows)), [float(c) for c in clocks], "k.-", label="SM clock")
            twin.set_ylabel("SM clock (MHz)")
    else:
        ax.text(0.5, 0.5, "no complete launch", ha="center", transform=ax.transAxes)
    ax.set_ylabel("time per step (ms)")
    ax.set_title(f"E4b: g9 automatic (A) and {E4B_TILE} (B), dense 32000, R 1024")
    fig.tight_layout()
    save(fig, plots / "e4b")


def read_gpu_log(path: Path) -> list[tuple[float, float, float, float]]:
    """(seconds from the first sample, SM clock, temperature, power) of the lines of gpu_log.csv
    with the 8 fields (others ignored)."""
    if not path.exists():
        return []
    samples = []
    start = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) != 8 or line.startswith("timestamp"):
            continue
        try:
            when = datetime.strptime(fields[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            clock, temp, power = float(fields[2]), float(fields[4]), float(fields[5])
        except ValueError:
            continue
        start = when if start is None else start
        samples.append((when - start, clock, temp, power))
    return samples


def plot_telemetry(plots: Path, samples) -> None:
    plt = pyplot()
    fig, axes = plt.subplots(3, 1, figsize=FIGURE_SIZE, sharex=True)
    names = ("SM clock (MHz)", "temperature (C)", "power (W)")
    for k, (ax, name) in enumerate(zip(axes, names)):
        if samples:
            ax.plot([s[0] / 3600 for s in samples], [s[k + 1] for s in samples], linewidth=0.6)
        ax.set_ylabel(name, fontsize=8)
        ax.grid(True, alpha=0.3)
    if not samples:
        axes[0].text(0.5, 0.5, "no samples in gpu_log.csv", ha="center",
                     transform=axes[0].transAxes)
    axes[-1].set_xlabel("hours from the first sample")
    axes[0].set_title("E4: telemetry of nvidia-smi")
    fig.tight_layout()
    save(fig, plots / "telemetry")


def analyze(root: Path) -> int:
    out = root / E4_DIR
    roofs = read_roofs(root)
    points = point_rows(root, roofs)
    crosses = cross_rows(points)
    winners = winner_rows(points)
    e4b, aggregate, chosen = e4b_rows(root) if E4B_ORDER else ([], None, None)
    write_csv(out / f"{PREFIX}_steps.csv", STEP_COLUMNS, points)
    write_csv(out / f"{PREFIX}_cross.csv", CROSS_COLUMNS, crosses)
    write_csv(out / f"{PREFIX}_winners.csv", WINNER_COLUMNS, winners)
    write_csv(out / f"{PREFIX}_roofs.csv", ROOF_TABLE_COLUMNS, roof_rows(roofs))
    if E4B_ORDER:
        write_csv(out / "e4b.csv", E4B_COLUMNS, e4b + ([aggregate] if aggregate else []))
    plots = out / "plots"
    for inst in INSTANCES:
        plot_steps(plots, points, inst)
        plot_roofline(plots, points, roofs, inst)
    if E4B_ORDER:
        plot_e4b(plots, e4b)
        plot_telemetry(plots, read_gpu_log(out / "gpu_log.csv"))
    lines = analysis_lines(roofs, points, crosses, winners, aggregate, chosen)
    (out / "analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return EXIT_OK


class Parser(argparse.ArgumentParser):
    def error(self, message: str):
        raise UsageError(message)


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    parser = Parser(prog=PROG, description="E4 of phase 21: time per step, roofline, E4b.")
    commands = parser.add_subparsers(dest="command", required=True, parser_class=Parser)
    command = commands.add_parser("analyze", help="analyze results/f21/e4 (or DIR of the plan t4)")
    command.add_argument("--root", default=".", help="repository root (default: .)")
    command.add_argument("--plan", default="laptop", help="laptop (default) or t4")
    command.add_argument("--dir", help="directory of the plan t4, relative to the root")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_arguments(sys.argv[1:] if argv is None else argv)
        root = Path(args.root)
        if not root.is_dir():
            raise UsageError(f"--root {args.root}: not a directory")
        use_plan(args.plan, args.dir)
        return analyze(root)
    except UsageError as error:
        print(f"{PROG}: {error}", file=sys.stderr)
        return EXIT_USAGE
    except (DataError, ImportError) as error:
        print(f"{PROG}: {error}", file=sys.stderr)
        return EXIT_DATA


if __name__ == "__main__":
    sys.exit(main())
