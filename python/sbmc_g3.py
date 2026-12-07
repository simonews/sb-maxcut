#!/usr/bin/env python3
"""Phase 13 (F13-R2, F13-R5): G3 and G3c against G2 as a function of R, with Nsight Compute
profiles.

Usage:
  python3 python/sbmc_g3.py analyze --steps CSV --configs CSV --micro CSV --algorithms TXT
                                    --ncu CSV --out DIR [--prefix P] [--baseline CSV]

--steps and --configs are results schema 2 files of sbmc_run; the series come from run_tag, and
variant must agree with it: <P>_g2 (variant g2), <P>_g3c (g3c, the Tile product with the update
kernels of the engine) and <P>_g3 (g3, the fused step) in --steps; <P>_cfg_<name> (g3, the
configuration forced with --tile-config) in --configs, where <name> is one of TILE_CONFIGS, the 11
entries of kSbTileConfigs (src/gpu/sb_tile.hpp, F13-R5; the first three are the shapes of F13-R2).
P is --prefix (letters and digits, default f13r2: the campaign f13r2; f13r5 for the campaign of
F13-R5). The configurations compared are the forced ones present in --configs (at least one), in
the order of the table; every (instance, R) of --configs has all of them. Groups are formed as in
sbmc_g4.py (F12-R3): a group is (instance, n, series, replicas); dt, c0 and steps are equal in a
group and between the compared groups of the same instance and R; threads is a positive integer in
every row but is not compared (the host team of the final check). Every (instance, R) of --steps
has the three series. nnz tells the dense instances: nnz = n (n - 1) / 2.
--micro is the micro schema 1 file of sbmc_bench bandwidth and compute of the same campaign: the
roofs dram_read and l2_read (GB/s) and imma (GOPS), read with read_rows and roofs_of of
sbmc_micro.py; a missing roof is an error. --algorithms has the lines
"<tag> <instance> R=<R> sbmc_run: <g3|g3c> call=<k> replicas=<R> product=<p> candidates=<c>
chosen=<i> tuning_ms=<t> algorithm=<shape>" of every g3 and g3c invocation (warm-ups first, then
the recorded repetitions): the variant of the line is the one of the tag, the product agrees with
it (tile_fused for g3, tile_int8 for g3c), a forced configuration is the chosen one (with
candidates 1), algorithm is the name of index chosen in TILE_CONFIGS, and every g3 and g3c group
has a report for each of its repetitions.
--baseline (optional) is the g3_steps_summary.csv of an earlier campaign (results/f13/r2 for
f13r5): one GAIN line per instance of --steps that is also in the baseline (with the same n).

Traffic model per step (bytes_model), with P = N_pad = n rounded up to a multiple of 128 (as the
engine) and Q = P R:
  g2 and g3c = P^2 + 27 Q: the product reads J (P^2, INT8) and the signs (Q) and writes F (4 Q); the
               update reads F, x, y and the signs (13 Q) and writes x, y and the signs (9 Q):
               1 + 4 + 13 + 9 = 27 bytes per element (as in sbmc_g4.py; G3c has the product of
               G3 and the update kernels of G2);
  g3         = P^2 + 22 Q (also the forced configurations): the fused kernel reads J (P^2) and,
               for the product, the signs s[cur] (1 byte per element); its epilogue reads x and
               y (8), s[cur] (1), s[1 - cur] and best (2) and writes x, y, s[1 - cur] and best
               (10); F is never written: 1 + 8 + 1 + 2 + 10 = 22 bytes per element;
  g4b1, g4b2 (profiles only) = the models of sbmc_g4.py.
The energy reductions are neglected. Work: 2 n^2 R operations; gops = work / t_step; intensity =
work / bytes_model. The reads of the step (reads_model) are bytes_model without its written part:
  g2 and g3c = P^2 + 14 Q: J, then the signs (1) of the product and F, x, y and the signs (13) of
               the update; F (4) and x, y and the signs (9) are written, 13 Q;
  g3         = P^2 + 12 Q (also the forced configurations): J, the signs (1) and x, y (8),
               s[cur] (1), s[1 - cur] and best (2); x, y, s[1 - cur] and best are written, 10 Q;
  g4b1       = P^2 / 8 + 14.125 Q and g4b2 = P^2 / 4 + 4 P + 14.125 Q: bytes_model of sbmc_g4.py
               (P^2 / 8 + 27.25 Q and P^2 / 4 + 4 P + 27.25 Q) without the 13.125 Q written.

--ncu is the raw page of Nsight Compute ("ncu -i <report> --csv --page raw --print-units base") of
every profile of the campaign in one file, with the columns series, instance and replicas added in
front by f13r2.sh: one row per kernel launch, after the header and, when present, the row of units
(recognized by an empty ID). Columns used, with the names of Nsight Compute 2026.2 (f13r2.sh asks
for these metrics explicitly; an error names the first missing one): ID (the launch index in its
report), Kernel Name, gpu__time_duration.sum, dram__bytes_read.sum, dram__bytes_write.sum,
sm__throughput.avg.pct_of_peak_sustained_elapsed (sm_pct) and
gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed (dram_pct); l2_read_bytes is filled when the
file has lts__t_sectors_op_read.sum (asked by f13r2.sh) or lts__t_sectors_srcunit_tex_op_read.sum
(32-byte sectors), otherwise it stays empty (lts__t_bytes.sum counts every L2 access, reads and
writes, and is not used for it).
Units: time in nsecond, usecond, msecond or second; bytes in byte, Kbyte, Mbyte, Gbyte
or Tbyte; sectors in sector, Ksector, Msector or Gsector; percentages in %; without a row of units
the base units (nsecond, byte, sector, %). Numbers may carry thousands separators (","). Kernel
names may be bare or demangled: the base name is the last component of the qualified name, without
template arguments and parameters. A profile is (series, instance, replicas), with series g2, g3c,
g3, g4b1, g4b2 or cfg_<name> (g3 with a forced configuration of TILE_CONFIGS, the model of g3) and
an instance of --steps (for n). Its launches of step m = 1 are those after the
first balance_kernel up to the second balance_kernel included (with --steps 2: the product and the
update of m = 1 and their balance); a profile with fewer than two balance_kernel launches is an
error. Roles: step = step_kernel and sb_tile_step_kernel; product = sb_tile_field_kernel, the
kernels of G4 (pack_kernel, warp_rows_kernel, tile_kernel) and every kernel that is not one of the
project (the GEMM of cuBLASLt and its helpers, recognized by exclusion); other = init_kernel,
balance_kernel, copy_best_kernel, check_load_kernel and check_energy_kernel.

Outputs in DIR:
  g3_steps_summary.csv  instance, n, series, replicas, reps, t_step_us (median), t_step_q1_us,
                        t_step_q3_us, gops, bytes_model, intensity, ratio_g2 = t_step of g2 /
                        t_step of the series (empty for g2);
  g3_fusion.csv         instance, n, R, t_g2, t_g3c, t_g3 (medians, us), fusion = t_g3c / t_g3,
                        tile_product = t_g2 / t_g3c, total = t_g2 / t_g3;
  g3_configs.csv        instance, n, replicas, t_<name>_us for every configuration compared (in
                        the order of the table; medians of the forced runs), fastest (the smallest
                        index on ties), auto (the configuration chosen in the recorded repetitions
                        of <P>_g3, or "mixed"), match (1 when auto is the fastest);
  g3_ncu.csv            series, instance, replicas, role (product, step, other: only the roles
                        with launches; then step_total), launches, time_us (sum of
                        gpu__time_duration), dram_read_bytes, dram_write_bytes, l2_read_bytes (empty
                        without an L2 read metric), sm_pct and dram_pct (means weighted by the
                        time of the launches), reread = (dram_read_bytes + dram_write_bytes) /
                        bytes_model, reads_model and reread_l2 = l2_read_bytes / reads_model
                        (the last three in step_total only; reread_l2 empty without the L2
                        column). The DRAM counters of the laptop of the campaign count about a
                        third of the bytes (F13-R2, g2 R 1: one step reads J once, 404 MB, and
                        lts__t_sectors_op_read gives 407.6 MB, but dram__bytes_read gives
                        135.8 MB in 2192 us, while 184 GB/s is the dram_read roof). reread_l2 is
                        therefore the reference reread; reread stays only for comparison;
  g3_ncu_tile.csv       series, instance, replicas, kernel, metric, unit, value: the columns of
                        --ncu whose name contains "tile" (the metrics of the Tile Statistics
                        section, when collected) for the launches of step m = 1 of the kernels
                        sb_tile_* (only the header when there are none);
  plots/steps_vs_r.png, ratio_vs_r.png, fusion_vs_r.png, roofline.png, configs_vs_r.png
  (per instance the forced configurations without a hint, the color for the tile shape and a dashed
  line for 8 warps of a shape that also has 4, then, when present, t of 64x64x128w8 / t of each of
  its hinted variants), ncu_bytes.png (per profile the bars L2 read, reads_model and DRAM read +
  write; without the L2 column DRAM read + write and bytes_model) (Agg backend);
  analysis.txt          at most 22 lines: ROOFS; STEP per instance (g2, g3c and g3 at R 1, 64 and
                        2048 with ratio_g2); CROSS per instance (the R where g3 is faster than g2,
                        r_cross = the first R of the grid from which g2 is faster or equal at that
                        R and at every larger one, monotone); FUSION (per instance, the ranges
                        of fusion and tile_product with the R where they are reached);
                        FRACTION (R 2048 on the dense instance with the largest n: gops / imma
                        of g2, g3c and g3); GAIN per instance with --baseline (t of the baseline /
                        t of --steps for g2, g3c and g3 at R 1, 64 and 2048; g2 measures the noise
                        between the campaigns); NCU per series g2, g3c, g3, g4b1 and g4b2 (per
                        profile: time of step m = 1, reread_l2, dram_l2 = dram_read_bytes /
                        l2_read_bytes, sm_pct of the kernel with the largest time; reread without
                        the L2 column); NCU cfg per instance and R (the same values per forced
                        configuration, the main kernel named only when it is not
                        sb_tile_step_kernel); CONFIGS (match, fastest and auto per band of R).
Exit status: 0 success; 1 missing or inconsistent data (with file and line), NumPy or matplotlib
missing; 2 error of the command line. No PASS/FAIL threshold on the performance.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

# Also usable with python -I -B, as in the repository's Python tests.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sbmc_g4  # noqa: E402
import sbmc_micro  # noqa: E402
from sbmc_g1 import DataError, numeric, quartiles, write_csv  # noqa: E402

# kSbTileConfigs (src/gpu/sb_tile.hpp): the names in the order of the table (F13-R5).
TILE_CONFIGS = ("64x64x32", "64x32x32", "32x32x32", "64x64x64w8", "64x64x128w8", "128x64x64w8",
                "128x64x128w8", "64x64x128w8o2", "64x64x32w8", "64x64x128w8l8", "64x64x128w8g8")
CONFIG_NAME = re.compile(r"(\d+x\d+x\d+)(w8)?((?:o\d+)?(?:l\d+)?(?:g\d+)?)")
PAD = sbmc_g4.PAD
SERIES = ("g2", "g3c", "g3")
TILE_SERIES = ("g3c", "g3")
PREFIX = re.compile(r"[A-Za-z0-9]+")
PRODUCTS = {"g3": "tile_fused", "g3c": "tile_int8"}  # per variant
ROOF_NAMES = ("dram_read", "l2_read", "imma")
REPORT_R = (1, 64, 2048)
MAX_LINES = 22
BASELINE_FIELDS = ("instance", "n", "series", "replicas", "t_step_us")
STEP_FIELDS = ["instance", "n", "series", "replicas", "reps", "t_step_us", "t_step_q1_us",
               "t_step_q3_us", "gops", "bytes_model", "intensity", "ratio_g2"]
FUSION_FIELDS = ["instance", "n", "R", "t_g2", "t_g3c", "t_g3", "fusion", "tile_product",
                 "total"]
NCU_FIELDS = ["series", "instance", "replicas", "role", "launches", "time_us", "dram_read_bytes",
              "dram_write_bytes", "l2_read_bytes", "sm_pct", "dram_pct", "reread", "reads_model",
              "reread_l2"]
TILE_FIELDS = ["series", "instance", "replicas", "kernel", "metric", "unit", "value"]
REPORT = re.compile(r"(\S+) (\S+) R=(\d+) sbmc_run: (g3|g3c) call=(\d+) replicas=(\d+) "
                    r"product=(\S+) candidates=(\d+) chosen=(\d+) tuning_ms=(\d+\.\d{3}) "
                    r"algorithm=(\S+)")

# Nsight Compute: the columns read, their kinds, and the units of each kind.
NCU_KEYS = ("series", "instance", "replicas")
NCU_ID = "ID"
NCU_KERNEL = "Kernel Name"
NCU_METRICS = {"time": ("gpu__time_duration.sum", "time"),
               "dram_read": ("dram__bytes_read.sum", "bytes"),
               "dram_write": ("dram__bytes_write.sum", "bytes"),
               "sm_pct": ("sm__throughput.avg.pct_of_peak_sustained_elapsed", "pct"),
               "dram_pct": ("gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed", "pct")}
NCU_L2_READ = ("lts__t_sectors_op_read.sum", "lts__t_sectors_srcunit_tex_op_read.sum")
SECTOR_BYTES = 32
UNITS = {"time": {"nsecond": 1e-3, "usecond": 1.0, "msecond": 1e3, "second": 1e6,  # to us
                  "ns": 1e-3, "us": 1.0, "ms": 1e3, "s": 1e6},  # labels of Nsight Compute 2026.2
         "bytes": {"byte": 1.0, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "Tbyte": 1e12},
         "sectors": {"sector": 1.0, "Ksector": 1e3, "Msector": 1e6, "Gsector": 1e9},
         "pct": {"%": 1.0}}
BASE_UNITS = {"time": "nsecond", "bytes": "byte", "sectors": "sector", "pct": "%"}
NCU_BASE_SERIES = ("g2", "g3c", "g3", "g4b1", "g4b2")
NCU_SERIES = (*NCU_BASE_SERIES, *(f"cfg_{name}" for name in TILE_CONFIGS))
STEP_KERNELS = {"step_kernel", "sb_tile_step_kernel"}
PRODUCT_KERNELS = {"sb_tile_field_kernel", "pack_kernel", "warp_rows_kernel", "tile_kernel"}
OTHER_KERNELS = {"init_kernel", "balance_kernel", "copy_best_kernel", "check_load_kernel",
                 "check_energy_kernel"}
ROLES = ("product", "step", "other")

# Plots: categorical slots in a fixed order (series, then tile shapes), markers as a second
# encoding. The tile shapes (TM x TR x TK) of TILE_CONFIGS take the slots in the order of the table;
# the hints (warps, occupancy, latency, group) are not colors (see plots).
COLORS = {"g2": "#257de0", "g3c": "#f47230", "g3": "#00b894", "g4b1": "#6a4ce2",
          "g4b2": "#ee7fac"}
SHAPE_COLORS = dict(zip(dict.fromkeys(CONFIG_NAME.fullmatch(c).group(1) for c in TILE_CONFIGS),
                        ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
                         "#6a4ce2", "#ec4647")))
HINT_STYLES = {"o": ("o", "-"), "l": ("s", "--"), "g": ("^", ":")}  # occupancy, latency, group
MARKERS = {"g2": "o", "g3c": "s", "g3": "^", "g4b1": "D", "g4b2": "v"}


def tags_of(prefix):
    """The run_tag of every series of --steps and of --configs: {tag: (series, variant)}."""
    steps = {f"{prefix}_{series}": (series, series) for series in SERIES}
    configs = {f"{prefix}_cfg_{name}": (f"cfg_{name}", "g3") for name in TILE_CONFIGS}
    return steps, configs


def config_fields(shapes):
    return ["instance", "n", "replicas", *(f"t_{c}_us" for c in shapes), "fastest", "auto",
            "match"]


def bytes_model(series, n, r):
    p = (n + PAD - 1) // PAD * PAD
    if series in ("g2", "g3c"):
        return p * p + 27 * p * r
    if series == "g3" or series.startswith("cfg_"):
        return p * p + 22 * p * r
    return sbmc_g4.bytes_model(series, n, r)  # g4b1 and g4b2


def reads_model(series, n, r):
    """bytes_model without its written part (13 Q, 10 Q for g3, 13.125 Q for G4)."""
    p = (n + PAD - 1) // PAD * PAD
    written = {"g2": 13, "g3c": 13, "g4b1": 13.125, "g4b2": 13.125}.get(
        series, 10 if series == "g3" or series.startswith("cfg_") else None)
    return bytes_model(series, n, r) - written * p * r


def dense_instances(path, groups):
    """{(instance, n)} with nnz = n (n - 1) / 2; nnz is a positive integer, one per instance."""
    nnz = {}
    for (name, n, _, _), entries in groups.items():
        for where, row in entries:
            value = numeric(row, "nnz", where, integer=True, positive=True)
            if nnz.setdefault((name, n), value) != value:
                raise DataError(f"{where}: nnz {value} differs from {nnz[(name, n)]} of {name}")
    if len({name for name, _ in nnz}) != len(nnz):
        raise DataError(f"{path}:1: an instance with two values of n")
    return {key for key, value in nnz.items() if value == key[1] * (key[1] - 1) // 2}


def summarize_steps(path, groups):
    result = {}
    for key, entries in sorted(groups.items()):
        name, n, series, r = key
        med, q1, q3 = quartiles([row["t_step_us"] for _, row in entries])
        traffic = bytes_model(series, n, r)
        ops = 2 * n * n * r
        result[key] = dict(instance=name, n=n, series=series, replicas=r, reps=len(entries),
                           t_step_us=med, t_step_q1_us=q1, t_step_q3_us=q3,
                           gops=ops / (1000 * med), bytes_model=traffic,
                           intensity=ops / traffic, ratio_g2="")
    for name, n, r in sorted({(i, m, r) for (i, m, _, r) in groups}):
        for series in SERIES:
            if (name, n, series, r) not in groups:
                raise DataError(f"{path}:1: missing series {series} for {name} R={r}")
    for key, row in result.items():
        name, n, series, r = key
        if series != "g2":
            other = (name, n, "g2", r)
            sbmc_g4.paired(groups, key, groups, other)
            row["ratio_g2"] = result[other]["t_step_us"] / row["t_step_us"]
    return result


def fusion_rows(groups, steps):
    rows = []
    for name, n, r in sorted({(i, m, r) for (i, m, _, r) in steps}):
        sbmc_g4.paired(groups, (name, n, "g3", r), groups, (name, n, "g3c", r))
        t = {s: steps[(name, n, s, r)]["t_step_us"] for s in SERIES}
        rows.append(dict(instance=name, n=n, R=r, t_g2=t["g2"], t_g3c=t["g3c"], t_g3=t["g3"],
                         fusion=t["g3c"] / t["g3"], tile_product=t["g2"] / t["g3c"],
                         total=t["g2"] / t["g3"]))
    return rows


def crossover(steps, name, n, series):
    """(the R where series is faster than g2, r_cross or "", monotone) as in sbmc_g4.py."""
    grid = sorted(r for (i, m, s, r) in steps if (i, m, s) == (name, n, series))
    t = {r: steps[(name, n, series, r)]["t_step_us"] for r in grid}
    g2 = {r: steps[(name, n, "g2", r)]["t_step_us"] for r in grid}
    wins = [r for r in grid if t[r] < g2[r]]
    cross = ""
    for r in reversed(grid):
        if t[r] < g2[r]:
            break
        cross = r
    return wins, cross, 1 if wins == grid[:len(wins)] else 0


def read_reports(path, steps_groups, config_groups, tags):
    """{(series, instance, R): [chosen configurations]} of the g3 and g3c reports, checked; tags
    is {run_tag: (series, variant)} of --steps and --configs."""
    tile = {(s, i, r): entries for groups in (steps_groups, config_groups)
            for (i, _, s, r), entries in groups.items() if s != "g2"}
    reports = defaultdict(list)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise DataError(f"{path}:1: {exc}") from exc
    for number, line in enumerate(lines, 1):
        where = f"{path}:{number}"
        match = REPORT.fullmatch(line)
        if match is None:
            raise DataError(f"{where}: malformed g3 or g3c report")
        tag, name, variant, product, shape = (match.group(k) for k in (1, 2, 4, 7, 11))
        r, call, replicas, candidates, chosen = (int(match.group(k)) for k in (3, 5, 6, 8, 9))
        series, tag_variant = tags.get(tag, ("g2", "g2"))
        if series == "g2":
            raise DataError(f"{where}: {tag!r} is not a g3 or g3c series")
        if variant != tag_variant:
            raise DataError(f"{where}: report of {variant}, but {tag} is variant {tag_variant}")
        key = (series, name, r)
        if key not in tile:
            raise DataError(f"{where}: no rows of {tag} {name} R={r}")
        if replicas != r or call != len(reports[key]) + 1:
            raise DataError(f"{where}: replicas or call out of order")
        if product != PRODUCTS[variant]:
            raise DataError(f"{where}: product {product} differs from {PRODUCTS[variant]} of "
                            f"{tag}")
        if not 0 <= chosen < len(TILE_CONFIGS) or shape != TILE_CONFIGS[chosen]:
            raise DataError(f"{where}: chosen {chosen} and algorithm {shape} disagree")
        if series.startswith("cfg_") and (shape != series[4:] or candidates != 1):
            raise DataError(f"{where}: chosen {shape} (candidates {candidates}) differs from "
                            f"the forced configuration {series[4:]}")
        reports[key].append(shape)
    for key, entries in tile.items():
        if len(reports.get(key, [])) < len(entries):
            raise DataError(f"{path}:1: {len(reports.get(key, []))} reports for {key}, "
                            f"{len(entries)} repetitions")
    return reports


def summarize_configs(path, config_groups, steps_groups, reports):
    """The rows of g3_configs.csv and the configurations compared: those present in --configs,
    in the order of TILE_CONFIGS."""
    present = {series[4:] for (_, _, series, _) in config_groups}
    shapes = [config for config in TILE_CONFIGS if config in present]
    if not shapes:
        raise DataError(f"{path}:1: no forced configuration")
    times = {key: quartiles([row["t_step_us"] for _, row in entries])[0]
             for key, entries in config_groups.items()}
    rows = []
    for name, n, r in sorted({(i, m, r) for (i, m, _, r) in config_groups}):
        row = dict(instance=name, n=n, replicas=r)
        for config in shapes:
            key = (name, n, f"cfg_{config}", r)
            if key not in times:
                raise DataError(f"{path}:1: missing configuration {config} for {name} R={r}")
            row[f"t_{config}_us"] = times[key]
            sbmc_g4.paired(config_groups, key, steps_groups, (name, n, "g3", r))
        fastest = min(shapes, key=lambda c: (row[f"t_{c}_us"], TILE_CONFIGS.index(c)))
        reps = len(steps_groups[(name, n, "g3", r)])
        chosen = set(reports[("g3", name, r)][-reps:])
        auto = chosen.pop() if len(chosen) == 1 else "mixed"
        row.update(fastest=fastest, auto=auto, match=1 if auto == fastest else 0)
        rows.append(row)
    return rows, shapes


def read_baseline(path):
    """{(instance, series, R): (n, t_step_us)} of a g3_steps_summary.csv (series g2, g3c, g3)."""
    try:
        with path.open(encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source, strict=True)
            missing = [f for f in BASELINE_FIELDS if f not in (reader.fieldnames or [])]
            if missing:
                raise DataError(f"{path}:1: missing column {missing[0]!r} of "
                                "g3_steps_summary.csv")
            records = [(f"{path}:{reader.line_num}", row) for row in reader]
    except (OSError, UnicodeError, csv.Error) as exc:
        raise DataError(f"{path}:1: {exc}") from exc
    baseline = {}
    for where, row in records:
        if row["series"] not in SERIES or not row["instance"]:
            raise DataError(f"{where}: series {row['series']!r} is not one of "
                            f"{', '.join(SERIES)}, or empty instance")
        n = numeric(row, "n", where, integer=True, positive=True)
        r = numeric(row, "replicas", where, integer=True, positive=True)
        key = (row["instance"], row["series"], r)
        if key in baseline:
            raise DataError(f"{where}: a second row for {' '.join(map(str, key))}")
        baseline[key] = (n, numeric(row, "t_step_us", where, positive=True))
    return baseline


def gain_lines(path, steps, baseline):
    """GAIN per instance of steps that is also in the baseline: t of the baseline / t of steps."""
    lines = []
    for name, n in sorted({(row["instance"], row["n"]) for row in steps.values()}):
        sizes = {m for (i, _, _), (m, _) in baseline.items() if i == name}
        if not sizes:
            continue
        if sizes != {n}:
            raise DataError(f"{path}:1: instance {name} has n {sorted(sizes)} in the baseline, "
                            f"{n} in --steps")
        parts = []
        for r in REPORT_R:
            items = []
            for series in SERIES:
                row, old = steps.get((name, n, series, r)), baseline.get((name, series, r))
                value = f"x{old[1] / row['t_step_us']:.3g}" if row and old else "n/a"
                items.append(f"{series}={value}")
            parts.append(f"R={r} " + " ".join(items))
        lines.append(f"GAIN {name} N={n} (baseline / this campaign): " + "; ".join(parts))
    return lines


def read_roofs(path):
    """The roofs of ROOF_NAMES with roofs_of of sbmc_micro (its table restricted to them)."""
    rows = sbmc_micro.read_rows(path, sbmc_micro.MICRO_COLUMNS, "micro schema 1")
    table = sbmc_micro.ROOFS
    sbmc_micro.ROOFS = [roof for roof in table if roof[0] in ROOF_NAMES]
    try:
        roofs = sbmc_micro.roofs_of(rows)
    except sbmc_micro.DataError as exc:
        raise DataError(f"{path}: {exc}") from exc
    finally:
        sbmc_micro.ROOFS = table
    return {roof.name: roof for roof in roofs}


# --- Nsight Compute ------------------------------------------------------------------------


def base_name(kernel):
    """The function name of a kernel name of Nsight Compute: without the trailing parameter list
    and then the trailing template arguments, the last C identifier at the end. It also works when
    the qualified name is truncated ("void unnamed>::balance_kernel<signed char, int>(SbDevice<T1,
    T2>, int, bool)" -> "balance_kernel") or has no return type ("unnamed>::pack_kernel(...)")."""
    text = kernel.strip()
    for opening, closing in (("(", ")"), ("<", ">")):
        if text.endswith(closing):  # the trailing parameter list, then the template arguments
            depth = 0
            for k in range(len(text) - 1, -1, -1):
                depth += {closing: 1, opening: -1}.get(text[k], 0)
                if depth == 0:
                    text = text[:k].rstrip()
                    break
    match = re.search(r"[A-Za-z_][A-Za-z0-9_]*$", text)
    return match.group(0) if match else ""


def label_of(row):
    """The name of a kernel in analysis.txt: its base name, or for a library kernel whose base
    name is a generic wrapper (cutlass::Kernel2<...>) its first template argument."""
    name = row["base"]
    if name in STEP_KERNELS | PRODUCT_KERNELS | OTHER_KERNELS:
        return name
    match = re.search(r"\b" + re.escape(name) + r"<([A-Za-z_][A-Za-z0-9_]*)", row[NCU_KERNEL])
    return (match.group(1) if match else name)[:60]


def role_of(name):
    if name in STEP_KERNELS:
        return "step"
    if name in OTHER_KERNELS:
        return "other"
    return "product"  # the product kernels of the project and every library kernel


def ncu_number(text, where, column):
    value = text.strip().replace(",", "")
    try:
        return float(value)
    except ValueError:
        raise DataError(f"{where}: {column} is {text!r}, not a number") from None


def read_ncu(path):
    """The launches of every profile: {(series, instance, R): [(where, row)]}, the scale of every
    numeric column read, and the L2 read column (or None)."""
    try:
        with path.open(encoding="utf-8", newline="") as source:
            reader = csv.reader(source, strict=True)
            header = next(reader, None)
            if header is None:
                raise DataError(f"{path}:1: empty file")
            records = [(reader.line_num, values) for values in reader]
    except (OSError, UnicodeError, csv.Error) as exc:
        raise DataError(f"{path}:1: {exc}") from exc
    needed = [*NCU_KEYS, NCU_ID, NCU_KERNEL, *(column for column, _ in NCU_METRICS.values())]
    for column in needed:
        if column not in header:
            raise DataError(f"{path}:1: missing column {column!r} of the raw page of Nsight "
                            "Compute (see the docstring of sbmc_g3.py)")
    l2 = next((column for column in NCU_L2_READ if column in header), None)
    tile = [column for column in header
            if "tile" in column.lower() and column not in (*NCU_KEYS, NCU_ID, NCU_KERNEL)]
    units = {}
    if records and records[0][1][header.index(NCU_ID)].strip() == "":
        line, values = records.pop(0)
        if len(values) != len(header):
            raise DataError(f"{path}:{line}: {len(values)} fields instead of {len(header)}")
        units = dict(zip(header, (value.strip() for value in values)))
    scale = {}
    kinds = [(column, kind) for column, kind in NCU_METRICS.values()]
    if l2 is not None:
        kinds.append((l2, "sectors"))
    for column, kind in kinds:
        unit = units.get(column) or BASE_UNITS[kind]
        if unit not in UNITS[kind]:
            raise DataError(f"{path}:2: unit {unit!r} of {column} is not one of "
                            f"{', '.join(UNITS[kind])}")
        scale[column] = UNITS[kind][unit] * (SECTOR_BYTES if kind == "sectors" else 1)
    profiles = defaultdict(list)
    for line, values in records:
        where = f"{path}:{line}"
        if len(values) != len(header):
            raise DataError(f"{where}: {len(values)} fields instead of {len(header)}")
        row = dict(zip(header, values))
        if row["series"] not in NCU_SERIES:
            raise DataError(f"{where}: series {row['series']!r} is not one of "
                            f"{', '.join(NCU_SERIES)}")
        replicas = numeric(row, "replicas", where, integer=True, positive=True)
        row["id"] = numeric(row, NCU_ID, where, integer=True, nonnegative=True)
        row["base"] = base_name(row[NCU_KERNEL])
        if not row["base"] or not row["instance"]:
            raise DataError(f"{where}: empty kernel name or instance")
        profiles[(row["series"], row["instance"], replicas)].append((where, row))
    if not profiles:
        raise DataError(f"{path}:2: no launches")
    return profiles, scale, l2, units, tile


def step_window(path, key, launches):
    """The launches of step m = 1: after the first balance_kernel, up to the second included."""
    ordered = sorted(launches, key=lambda item: item[1]["id"])
    balance = [k for k, (_, row) in enumerate(ordered) if row["base"] == "balance_kernel"]
    if len(balance) < 2:
        series, name, r = key
        raise DataError(f"{path}: profile {series} {name} R={r}: {len(balance)} balance_kernel "
                        "launch(es), 2 needed to find step m = 1")
    return ordered[balance[0] + 1:balance[1] + 1]


def aggregate(window, scale, l2):
    def value(where, row, column):
        return ncu_number(row[column], where, column) * scale[column]

    time = sum(value(w, r, NCU_METRICS["time"][0]) for w, r in window)
    result = dict(launches=len(window), time_us=time,
                  dram_read_bytes=sum(value(w, r, NCU_METRICS["dram_read"][0]) for w, r in window),
                  dram_write_bytes=sum(value(w, r, NCU_METRICS["dram_write"][0])
                                       for w, r in window),
                  l2_read_bytes="" if l2 is None else sum(value(w, r, l2) for w, r in window))
    for field in ("sm_pct", "dram_pct"):
        column = NCU_METRICS[field][0]
        weighted = sum(value(w, r, column) * value(w, r, NCU_METRICS["time"][0])
                       for w, r in window)
        result[field] = weighted / time if time > 0 else ""
    return result


def summarize_ncu(path, steps):
    """The rows of g3_ncu.csv and g3_ncu_tile.csv, and per profile its main kernel."""
    sizes = defaultdict(set)
    for name, n, _, _ in steps:
        sizes[name].add(n)
    profiles, scale, l2, units, tile = read_ncu(path)
    rows, tile_rows, main = [], [], {}
    order = {s: k for k, s in enumerate(NCU_SERIES)}
    for key in sorted(profiles, key=lambda k: (order[k[0]], k[1], k[2])):
        series, name, r = key
        if len(sizes.get(name, ())) != 1:
            raise DataError(f"{profiles[key][0][0]}: instance {name} is not in --steps")
        n = next(iter(sizes[name]))
        window = step_window(path, key, profiles[key])
        for role in ROLES:
            members = [(w, row) for w, row in window if role_of(row["base"]) == role]
            if members:
                rows.append(dict(series=series, instance=name, replicas=r, role=role,
                                 **aggregate(members, scale, l2), reread="", reads_model="",
                                 reread_l2=""))
        total = aggregate(window, scale, l2)
        total["reread"] = ((total["dram_read_bytes"] + total["dram_write_bytes"])
                           / bytes_model(series, n, r))
        total["reads_model"] = reads_model(series, n, r)
        total["reread_l2"] = ("" if total["l2_read_bytes"] == ""
                              else total["l2_read_bytes"] / total["reads_model"])
        rows.append(dict(series=series, instance=name, replicas=r, role="step_total", **total))
        kernels = defaultdict(list)
        for where, row in window:
            kernels[label_of(row)].append((where, row))
        times = {k: aggregate(v, scale, l2) for k, v in kernels.items()}
        kernel = max(times, key=lambda k: (times[k]["time_us"], k))
        main[key] = (kernel, times[kernel]["sm_pct"], total)
        for where, row in window:
            if row["base"].startswith("sb_tile_"):
                tile_rows += [dict(series=series, instance=name, replicas=r, kernel=row["base"],
                                   metric=column, unit=units.get(column, ""),
                                   value=row[column].strip()) for column in tile]
    return rows, tile_rows, main


# --- Report --------------------------------------------------------------------------------


def roof_text(roofs, name):
    value = roofs[name]
    text = f"{name}={value.value:.6g} {value.unit}"
    return text + (f" at {value.mhz:.6g} MHz" if value.mhz else "")


def bands(rows, field):
    """The values of field per band of consecutive R: 'value R=a-b' items."""
    return sbmc_g4.bands([dict(fastest=row[field], replicas=row["replicas"]) for row in rows])


def ncu_values(total):
    """reread_l2 and dram_l2 of a step_total, or reread without the L2 column."""
    if total["reread_l2"] == "":
        return f"reread={total['reread']:.3g}"
    dram_l2 = (total["dram_read_bytes"] / total["l2_read_bytes"] if total["l2_read_bytes"]
               else float("nan"))
    return f"reread_l2={total['reread_l2']:.3g} dram_l2={dram_l2:.3g}"


def analysis_lines(steps, fusion, configs, roofs, ncu_main, dense, gains=()):
    lines = ["ROOFS " + " ".join(roof_text(roofs, name) for name in ROOF_NAMES)]
    instances = sorted({(row["instance"], row["n"]) for row in steps.values()})
    for name, n in instances:
        parts = []
        for r in REPORT_R:
            items = []
            for series in SERIES:
                row = steps.get((name, n, series, r))
                if row is not None:
                    ratio = f" (x{row['ratio_g2']:.3g})" if series != "g2" else ""
                    items.append(f"{series}={row['t_step_us']:.6g} us{ratio}")
            parts.append(f"R={r} " + (" ".join(items) or "n/a"))
        lines.append(f"STEP {name} N={n}: " + "; ".join(parts))
    for name, n in instances:
        wins, cross, monotone = crossover(steps, name, n, "g3")
        lines.append(f"CROSS {name} N={n}: g3 r_faster={';'.join(map(str, wins)) or 'none'} "
                     f"r_cross={cross or 'none'} monotone={monotone}")
    parts = []
    for name, n in instances:
        rows = [row for row in fusion if (row["instance"], row["n"]) == (name, n)]
        items = []
        for field in ("fusion", "tile_product"):
            low = min(rows, key=lambda row: row[field])
            high = max(rows, key=lambda row: row[field])
            items.append(f"{field} {low[field]:.3g} (R={low['R']})..{high[field]:.3g} "
                         f"(R={high['R']})")
        parts.append(f"{name} " + " ".join(items))
    lines.append("FUSION " + "; ".join(parts))
    if dense:
        n, name = max((n, name) for name, n in dense)
        items = []
        for series in SERIES:
            row = steps.get((name, n, series, 2048))
            items.append(f"{series}/imma=" + (f"{row['gops'] / roofs['imma'].value:.4g}"
                                              if row else "n/a"))
        lines.append(f"FRACTION {name} R=2048: " + " ".join(items))
    lines += gains
    for series in NCU_BASE_SERIES:
        keys = sorted(key for key in ncu_main if key[0] == series)
        for name in sorted({key[1] for key in keys}):
            parts = []
            for key in (k for k in keys if k[1] == name):
                kernel, sm_pct, total = ncu_main[key]
                sm = f"{sm_pct:.3g}%" if sm_pct != "" else "n/a"
                parts.append(f"R={key[2]} step={total['time_us']:.6g} us {ncu_values(total)} "
                             f"sm={sm} {kernel}")
            lines.append(f"NCU {series} {name}: " + "; ".join(parts))
    forced = {(key[1], key[2]) for key in ncu_main if key[0].startswith("cfg_")}
    for name, r in sorted(forced):  # F13-R5: one line per instance and R
        parts = []
        for config in TILE_CONFIGS:
            if (f"cfg_{config}", name, r) not in ncu_main:
                continue
            kernel, sm_pct, total = ncu_main[(f"cfg_{config}", name, r)]
            sm = f"{sm_pct:.3g}%" if sm_pct != "" else "n/a"
            main = "" if kernel == "sb_tile_step_kernel" else f" {kernel}"
            parts.append(f"{config} step={total['time_us']:.6g} us {ncu_values(total)} sm={sm}"
                         f"{main}")
        lines.append(f"NCU cfg {name} R={r}: " + "; ".join(parts))
    for name in sorted({row["instance"] for row in configs}):
        rows = [row for row in configs if row["instance"] == name]
        lines.append(f"CONFIGS {name}: match {sum(row['match'] for row in rows)}/{len(rows)} R; "
                     f"fastest {bands(rows, 'fastest')}; auto {bands(rows, 'auto')}")
    if len(lines) > MAX_LINES:
        lines = lines[:MAX_LINES - 1] + ["; ".join(lines[MAX_LINES - 1:])]
    return lines


def plots(out, steps, fusion, configs, shapes, roofs, ncu_rows, dense):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    instances = sorted({(row["instance"], row["n"]) for row in steps.values()})

    def series_points(name, n, series, field="t_step_us"):
        points = sorted((r, row[field]) for (i, m, s, r), row in steps.items()
                        if (i, m, s) == (name, n, series))
        return [p[0] for p in points], [p[1] for p in points]

    def finish(fig, axes, filename):
        for axis in axes if isinstance(axes, (list, tuple)) else [axes]:
            axis.grid(True, which="both", alpha=.25, linewidth=.5)
            axis.legend(fontsize="small")
        fig.tight_layout()
        fig.savefig(out / filename, dpi=150)
        plt.close(fig)

    def style(series):
        return dict(color=COLORS[series], marker=MARKERS[series], markersize=4, linewidth=1.5)

    fig, axes = plt.subplots(1, len(instances), figsize=(5 * len(instances), 4.2), squeeze=False)
    for ax, (name, n) in zip(axes[0], instances):
        for series in SERIES:
            x, y = series_points(name, n, series)
            ax.loglog(x, y, label=series, **style(series))
        ax.set(title=f"{name} (N={n})", xlabel="Replicas R", ylabel="Step time (us)")
    finish(fig, list(axes[0]), "steps_vs_r.png")

    fig, axes = plt.subplots(1, len(instances), figsize=(5 * len(instances), 4.2), squeeze=False)
    for ax, (name, n) in zip(axes[0], instances):
        for series in TILE_SERIES:
            x, y = series_points(name, n, series, "ratio_g2")
            ax.semilogx(x, y, label=f"{series}", **style(series))
        ax.axhline(1.0, color="#666666", linewidth=1)
        ax.set(title=f"{name} (N={n})", xlabel="Replicas R",
               ylabel="t_step G2 / t_step (> 1: faster than G2)")
    finish(fig, list(axes[0]), "ratio_vs_r.png")

    fig, axes = plt.subplots(1, len(instances), figsize=(5 * len(instances), 4.2), squeeze=False)
    for ax, (name, n) in zip(axes[0], instances):
        rows = sorted((row for row in fusion if (row["instance"], row["n"]) == (name, n)),
                      key=lambda row: row["R"])
        x = [row["R"] for row in rows]
        for field, color, marker, label in (
                ("fusion", "#00b894", "^", "fusion = t_G3c / t_G3"),
                ("tile_product", "#f47230", "s", "tile product = t_G2 / t_G3c"),
                ("total", "#257de0", "o", "total = t_G2 / t_G3")):
            ax.semilogx(x, [row[field] for row in rows], color=color, marker=marker,
                        markersize=4, linewidth=1.5, label=label)
        ax.axhline(1.0, color="#666666", linewidth=1)
        ax.set(title=f"{name} (N={n})", xlabel="Replicas R", ylabel="Speed-up")
    finish(fig, list(axes[0]), "fusion_vs_r.png")

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    intensities = []
    for name, n in sorted(dense):
        for series in SERIES:
            rows = sorted((row for (i, m, s, _), row in steps.items() if (i, m, s) ==
                           (name, n, series)), key=lambda row: row["replicas"])
            intensities += [row["intensity"] for row in rows]
            linestyle = "-" if n == max(m for _, m in dense) else "--"
            ax.loglog([row["intensity"] for row in rows], [row["gops"] for row in rows],
                      linestyle=linestyle, label=f"{name} {series}", **style(series))
    if intensities:
        x = [min(intensities) / 2, max(intensities) * 2]
        for name, linestyle in (("dram_read", (0, (4, 2))), ("l2_read", (0, (1, 2)))):
            ax.loglog(x, [roofs[name].value * i for i in x], color="#666666",
                      linestyle=linestyle, linewidth=1, label=f"{name} roof")
        ax.axhline(roofs["imma"].value, color="#191919", linestyle="-.", linewidth=1,
                   label="imma roof")
    ax.set(xlabel="Arithmetic intensity (op/byte)", ylabel="Throughput (Gop/s)")
    finish(fig, ax, "roofline.png")

    # Per instance: the configurations without a hint (color: tile shape; dashed: 8 warps of a
    # shape that also has 4) and auto; then t of each hinted variant against its base (F13-R5).
    names = sorted({(row["instance"], row["n"]) for row in configs})
    parts = {c: CONFIG_NAME.fullmatch(c).groups() for c in shapes}
    plain = [c for c in shapes if not parts[c][2]]
    hinted = [c for c in shapes if parts[c][2] and "".join(parts[c][:2]) in shapes]
    columns = 2 if hinted else 1
    fig, axes = plt.subplots(max(1, len(names)), columns,
                             figsize=(5.5 * columns, 4.2 * max(1, len(names))), squeeze=False)
    for row_axes, (name, n) in zip(axes, names):
        rows = [row for row in configs if (row["instance"], row["n"]) == (name, n)]
        x = [row["replicas"] for row in rows]
        ax = row_axes[0]
        for config in plain:
            shape, warps, _ = parts[config]
            dashed = warps and any(parts[c][0] == shape and not parts[c][1] for c in plain)
            ax.loglog(x, [row[f"t_{config}_us"] for row in rows], color=SHAPE_COLORS[shape],
                      linestyle="--" if dashed else "-", marker="o", markersize=4,
                      linewidth=1.5, label=f"{config} (forced)")
        auto_x, auto_y = series_points(name, n, "g3")
        ax.loglog(auto_x, auto_y, color="#191919", linestyle="--", marker="x", markersize=5,
                  linewidth=1, label="auto (g3)")
        ax.set(title=f"{name} (N={n}): forced configurations", xlabel="Replicas R",
               ylabel="Step time (us)")
        if hinted:
            ax = row_axes[1]
            for config in hinted:
                base = "".join(parts[config][:2])
                marker, linestyle = HINT_STYLES.get(parts[config][2][0], ("D", "-."))
                ax.semilogx(x, [row[f"t_{base}_us"] / row[f"t_{config}_us"] for row in rows],
                            color="#191919", marker=marker, linestyle=linestyle, markersize=5,
                            linewidth=1.2, label=f"{config} vs {base}")
            ax.axhline(1.0, color="#9c9c9c", linewidth=1)
            ax.set(title=f"{name} (N={n}): hints", xlabel="Replicas R",
                   ylabel="t of the base / t of the variant (> 1: faster)")
    finish(fig, [ax for row_axes in axes for ax in row_axes], "configs_vs_r.png")

    totals = [row for row in ncu_rows if row["role"] == "step_total"]
    fig, ax = plt.subplots(figsize=(max(6.4, 0.8 * len(totals) + 2), 4.8))
    l2 = bool(totals) and all(row["l2_read_bytes"] != "" for row in totals)
    sizes = {i: m for (i, m, _, _) in steps}
    x = list(range(len(totals)))
    width = 0.8 / (3 if l2 else 2)
    dram = 2 * width if l2 else 0  # the position of the DRAM bars
    if l2:
        ax.bar(x, [row["l2_read_bytes"] for row in totals], width=width, color="#00b894",
               label="L2 read (measured)", edgecolor="white", linewidth=1)
        ax.bar([p + width for p in x], [row["reads_model"] for row in totals], width=width,
               color="#9c9c9c", label="reads_model", edgecolor="white", linewidth=1)
    reads = [row["dram_read_bytes"] for row in totals]
    ax.bar([p + dram for p in x], reads, width=width, color="#257de0",
           label="DRAM read (counter)" if l2 else "DRAM read (measured)", edgecolor="white",
           linewidth=1)
    ax.bar([p + dram for p in x], [row["dram_write_bytes"] for row in totals], width=width,
           bottom=reads, color="#f47230",
           label="DRAM write (counter)" if l2 else "DRAM write (measured)", edgecolor="white",
           linewidth=1)
    if not l2:
        ax.bar([p + width for p in x],
               [bytes_model(row["series"], sizes[row["instance"]], row["replicas"])
                for row in totals], width=width, color="#9c9c9c", label="bytes_model",
               edgecolor="white", linewidth=1)
    ax.set_yscale("log")
    values = [v for row in totals
              for v in (row["dram_read_bytes"], row["l2_read_bytes"], row["reads_model"])
              if v not in ("", 0)]
    if values:
        ax.set_ylim(bottom=min(values) / 2)  # every bar visible on the log axis
    ax.set_xticks([p + width * (1 if l2 else 0.5) for p in x])
    ax.set_xticklabels([f"{row['series']}\nR={row['replicas']}" for row in totals],
                       fontsize="small", rotation=90 if len(totals) > 12 else 0)
    if l2:
        ax.set(ylabel="Bytes of step m = 1",
               title="Nsight Compute: L2 reads of one step against reads_model "
                     "(DRAM counters for reference)")
    else:
        ax.set(ylabel="Bytes of step m = 1",
               title="Nsight Compute: DRAM bytes of one step against bytes_model")
    finish(fig, ax, "ncu_bytes.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    analyze = parser.add_subparsers(dest="command", required=True).add_parser("analyze")
    for flag in ("steps", "configs", "micro", "algorithms", "ncu", "out"):
        analyze.add_argument(f"--{flag}", required=True, type=Path)
    analyze.add_argument("--prefix", default="f13r2",
                         help="prefix of the run tags (letters and digits, default f13r2)")
    analyze.add_argument("--baseline", type=Path,
                         help="g3_steps_summary.csv of an earlier campaign (GAIN lines)")
    args = parser.parse_args()
    if not PREFIX.fullmatch(args.prefix):
        analyze.error(f"--prefix {args.prefix!r}: letters and digits only")
    step_tags, config_tags = tags_of(args.prefix)
    try:
        steps_groups = sbmc_g4.grouped(args.steps, step_tags)
        config_groups = sbmc_g4.grouped(args.configs, config_tags)
        dense = dense_instances(args.steps, steps_groups)
        roofs = read_roofs(args.micro)
        steps = summarize_steps(args.steps, steps_groups)
        reports = read_reports(args.algorithms, steps_groups, config_groups,
                               {**step_tags, **config_tags})
        fusion = fusion_rows(steps_groups, steps)
        configs, shapes = summarize_configs(args.configs, config_groups, steps_groups, reports)
        ncu_rows, tile_rows, ncu_main = summarize_ncu(args.ncu, steps)
        gains = ([] if args.baseline is None
                 else gain_lines(args.baseline, steps, read_baseline(args.baseline)))
        (args.out / "plots").mkdir(parents=True, exist_ok=True)
        plots(args.out / "plots", steps, fusion, configs, shapes, roofs, ncu_rows, dense)
        write_csv(args.out / "g3_steps_summary.csv", STEP_FIELDS, list(steps.values()))
        write_csv(args.out / "g3_fusion.csv", FUSION_FIELDS, fusion)
        write_csv(args.out / "g3_configs.csv", config_fields(shapes), configs)
        write_csv(args.out / "g3_ncu.csv", NCU_FIELDS, ncu_rows)
        write_csv(args.out / "g3_ncu_tile.csv", TILE_FIELDS, tile_rows)
        (args.out / "analysis.txt").write_text(
            "\n".join(analysis_lines(steps, fusion, configs, roofs, ncu_main, dense, gains))
            + "\n", encoding="utf-8")
    except (DataError, sbmc_micro.DataError, OSError, ImportError) as exc:
        print(f"sbmc_g3: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
