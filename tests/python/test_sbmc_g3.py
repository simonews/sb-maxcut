#!/usr/bin/env python3
"""F13-R2, F13-R4 and F13-R5: synthetic tests of the G3 analysis, python/sbmc_g3.py (no GPU
needed).

Three instances (A dense n 100, B sparse n 400, C dense n 300) with the series g2, g3c and g3, R in
{1, 2, 4, 64}, three repetitions per group: medians and quartiles, gops, bytes_model and intensity
of the three series with N_pad rounded up to 128 (P^2 + 27 P R for g2 and g3c, P^2 + 22 P R for g3),
ratio_g2; g3_fusion.csv (fusion, tile_product, total); r_faster, r_cross and monotone of g3 in a
monotone case (with a tie), a non-monotone case and a case without crossing; g3_configs.csv with
match and "mixed" (the warm-up report excluded) and the tie on the smallest index; the roofs from a
fake micro CSV (the sparse instance has the largest n: FRACTION takes the dense ones); g3_ncu.csv
from a fake raw page of Nsight Compute with six profiles on C (the kernel names of Nsight Compute
2026.2: truncated "unnamed>::" namespaces, "sbmc::<unnamed>::", a name without "void", Tile kernels
with template arguments, a GEMV and a GEMM recognized by exclusion, the GEMM named by its template
argument; times in "ns"; thousands separators): the launches of step m = 1 (after the first
balance_kernel, up to the second included), the roles, the sums, the means weighted by time (sm_pct
from sm__throughput, dram_pct from gpu__dram_throughput, the names of Nsight Compute 2026.2) and
reread; l2_read_bytes from lts__t_sectors_op_read.sum (32 bytes per sector, three times the DRAM
reads), reads_model and reread_l2 in step_total, the NCU lines with reread_l2 and dram_l2;
g3_ncu.csv unchanged with times in "nsecond" or usecond and without the row of units; without
lts__t_sectors_op_read.sum, l2_read_bytes and reread_l2 empty and the NCU lines with reread;
g3_ncu_tile.csv; the six plots and analysis.txt (14 lines, at most 18); FRACTION at R 2048 on C.
Exit status 1 for: run_tag and variant that disagree, a report of another variant than its tag, a
product that disagrees with the variant, a chosen shape other than the forced one, a missing imma
roof, a profile with one balance_kernel, a missing column of the raw page (gpu__dram_throughput), a
missing series, another header, a missing file; 2 for wrong options.
F13-R5: TILE_CONFIGS of sbmc_g3.py is the table of src/gpu/sb_tile.hpp (11 names, in order). A
second campaign with --prefix f13r5 (instances A and C; g3 of C twice as fast) and a partial table
of forced configurations (64x64x32, 64x64x128w8, 64x64x128w8o2 and 64x64x128w8g8, indices 0, 4, 7
and 10 of the table): the columns of g3_configs.csv follow the present configurations in the order
of the table, fastest with ties on the smaller index, auto excluding the warm-up and an auto choice
(64x64x128w8l8) absent from --configs (match 0); the profiles cfg_<name> of Nsight Compute (the
model of g3, one NCU cfg line per R in the order of the table, the main kernel named only when it
is not sb_tile_step_kernel); --baseline with the g3_steps_summary.csv of the first campaign: one
GAIN line per instance present in both (B only in the baseline: no line; n/a at R 2048), none
without --baseline, a baseline without A gives only the line of C; the six plots with the panel of
the hints; analysis.txt with 14 lines. Errors: the tags of f13r5 with the default prefix, a
configuration missing at one R, --configs without forced configurations, a series cfg_ that is not
in the table, a baseline with another n or without t_step_us (exit 1); a prefix with "-" (exit 2).
Exit status 0 passed, 1 failed, 77 without NumPy or matplotlib.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import subprocess
import sys
from pathlib import Path

PYROOT = Path(__file__).resolve().parents[2] / "python"
sys.path.insert(0, str(PYROOT))
from sbmc_g3 import TILE_CONFIGS  # noqa: E402
from sbmc_micro import MICRO_COLUMNS  # noqa: E402
from sbmc_tts import RESULTS_COLUMNS_2  # noqa: E402

GRID = (1, 2, 4, 64)
FACTORS = (0.5, 1, 2)  # per repetition: median t, q1 0.75 t, q3 1.5 t
SHAPES = ("64x64x32", "64x32x32", "32x32x32")
INSTANCES = {"A": (100, 4950), "B": (400, 500), "C": (300, 44850)}  # n, nnz (A and C dense)
# Median step times (us) per instance and series.
TIMES = {
    "A": {"g2": (10, 20, 40, 640), "g3c": (8, 20, 50, 800), "g3": (5, 10, 40, 700)},
    "B": {"g2": (10, 20, 40, 640), "g3c": (10, 20, 40, 640), "g3": (5, 30, 20, 700)},
    "C": {"g2": (10, 20, 40, 640), "g3c": (20, 40, 80, 1280), "g3": (1, 2, 4, 64)},
}
# Forced shapes on C (median us) and the shapes chosen in the four g3 calls (warm-up first).
CONFIG_TIMES = {1: (3, 4, 5), 2: (4, 3, 5), 4: (6, 6, 7), 64: (9, 9, 8)}
AUTO_CALLS = {1: ["64x64x32"] * 4, 2: ["32x32x32"] + ["64x32x32"] * 3,
              4: ["64x64x32", "64x64x32", "32x32x32", "64x64x32"], 64: ["64x64x32"] * 4}
PRODUCTS = {"g3": "tile_fused", "g3c": "tile_int8"}
SB_TILE_HPP = PYROOT.parent / "src" / "gpu" / "sb_tile.hpp"
# F13-R5: the second campaign (prefix f13r5), with a partial table of forced configurations.
R5_INSTANCES = ("A", "C")
R5_TIMES = {"A": TIMES["A"], "C": dict(TIMES["C"], g3=tuple(t / 2 for t in TIMES["C"]["g3"]))}
R5_SHAPES = ("64x64x32", "64x64x128w8", "64x64x128w8o2", "64x64x128w8g8")
R5_CONFIG_TIMES = {1: (3, 2, 4, 5), 2: (4, 3, 3, 5), 4: (6, 7, 8, 5), 64: (9, 9, 8, 8)}
R5_AUTO_CALLS = {1: ["64x64x128w8"] * 4, 2: ["64x64x128w8g8"] + ["64x64x128w8"] * 3,
                 4: ["64x64x128w8g8"] * 4, 64: ["64x64x128w8l8"] * 4}

# Nsight Compute: launches per profile, (kernel, time ns, DRAM read, DRAM write, sm %, dram %).
# The kernel names are the forms of the raw page of Nsight Compute 2026.2 (F13-C4 §2): truncated
# "unnamed>::" namespaces, names without "void", template arguments on the Tile kernels.
GEMM = ("void cutlass::Kernel2<cutlass_80_tensorop_i16832gemm_s8_128x64_128x3_tn_align16>"
        "(T1::Params)")
GEMV = ("void gemmSN_kernel_int32<256, 32, 4, 8, 8, 1, 1, 1, cublasGemvTensorStridedBatched<const "
        "signed char>, cublasGemvTensorStridedBatched<int>, cublasGemvTensorStridedBatched<int>>"
        "(cublasGemmSmallNParams<cublasGemvTensorStridedBatched<const signed char>, int>)")
STEP = ("void sbmc::<unnamed>::step_kernel<1, signed char, int>(sbmc::SbDevice<T2, T3>, int, int, "
        "float, float, float)")
BALANCE = "void unnamed>::balance_kernel<signed char, int>(SbDevice<T1, T2>, int, bool)"
INIT = "void unnamed>::init_kernel<signed char, int>(SbDevice<T1, T2>, unsigned long long)"
FIELD = ("void sb_tile_field_kernel<64, 64, 32>(const signed char *, const signed char *, int *, "
         "int, int, int)")
FUSED = "void sb_tile_step_kernel<64, 64, 32>(const signed char *, int *, int, int, int)"
PACK = "unnamed>::pack_kernel(const signed char *, unsigned int *, int, int)"
TILE = "void unnamed>::tile_kernel<4, 2>(const unsigned int *, int *, int)"
L2_FACTOR = 3  # L2 read bytes = 3 x DRAM read bytes, as on the laptop (DRAM / L2 about 0.33)


def launches(product, fused=False, fused_ns=8000):
    """A profile with --steps 2: tuning, init, steps 0 and 1 with their balance, the final
    evaluation and the device check; the values of step m = 1 are distinct (fused_ns: the time of
    the fused step kernel of m = 1)."""
    first = [(INIT, 1000, 10, 20, 5, 5)] + [(k, 9000, 1, 1, 50, 50) for k in product] * 2
    if fused:
        step0 = [(FUSED, 7000, 100, 50, 60, 70)]
        step1 = [(FUSED, fused_ns, 300, 100, 80, 40)]
        final = [(FIELD, 5000, 1, 1, 1, 1), (STEP, 100, 1, 1, 1, 1)]
    else:
        step0 = [(k, 7000, 100, 50, 60, 70) for k in product] + [(STEP, 700, 30, 30, 10, 90)]
        step1 = ([(k, 6000 + 1000 * i, 200 + i, 10, 70, 30) for i, k in enumerate(product)]
                 + [(STEP, 1500, 64, 32, 20, 80)])
        final = [(k, 5000, 1, 1, 1, 1) for k in product] + [(STEP, 100, 1, 1, 1, 1)]
    balance = [("balance_kernel", 3000, 4, 4, 2, 2)]
    tail = [(BALANCE, 3, 1, 1, 1, 1), ("copy_best_kernel", 2, 1, 1, 1, 1),
            ("check_load_kernel", 2, 1, 1, 1, 1)]
    return (first + [(INIT, 1000, 10, 20, 5, 5)] + step0 + [(BALANCE, 50, 1, 1, 3, 3)] + step1
            + balance + final + tail), step1 + balance


PROFILES = {("g2", 1): launches([GEMV]), ("g2", 64): launches([GEMM]),
            ("g3c", 1): launches([FIELD]), ("g3", 1): launches([], fused=True),
            ("g3", 64): launches([], fused=True),
            ("g4b1", 1): launches([PACK, TILE])}
# F13-R5: the profiles of the second campaign, with the forced configurations (series cfg_<name>);
# in cfg_64x64x128w8g8 R 64 the balance_kernel takes longer than the fused step.
R5_PROFILES = {("g2", 1): launches([GEMV]), ("g3c", 1): launches([FIELD]),
               ("cfg_64x64x128w8g8", 1): launches([], fused=True, fused_ns=6000),
               ("cfg_64x64x128w8", 1): launches([], fused=True),
               ("cfg_64x64x128w8", 64): launches([], fused=True, fused_ns=4000),
               ("cfg_64x64x128w8g8", 64): launches([], fused=True, fused_ns=2000)}
NCU_HEADER = ["series", "instance", "replicas", "ID", "Process ID", "Process Name",
              "Kernel Name", "Block Size", "dram__bytes_read.sum", "dram__bytes_write.sum",
              "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed", "gpu__time_duration.sum",
              "lts__t_bytes.sum", "sm__throughput.avg.pct_of_peak_sustained_elapsed",
              "smsp__tile_ops.sum"]
NCU_UNITS = ["", "", "", "", "", "", "", "", "byte", "byte", "%", "ns", "byte", "%",
             "tile"]


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def require(condition, text):
    if not condition:
        raise AssertionError(text)


def expect(row, **expected):
    for key, value in expected.items():
        ok = (math.isclose(float(row[key]), value, rel_tol=1e-9, abs_tol=1e-12)
              if isinstance(value, (int, float)) else row[key] == value)
        require(ok, f"{row.get('instance')} {row.get('series')} R={row.get('replicas')} {key}: "
                    f"got {row[key]!r}, expected {value!r}")


def result(tag, variant, instance, r, t, rep):
    n, nnz = INSTANCES[instance]
    row = dict.fromkeys(RESULTS_COLUMNS_2, "")
    row.update(schema_version="2", instance=instance, algo="dsb", variant=variant, n=n, nnz=nnz,
               replicas=r, steps=20, rep=rep, threads=min(r, 3 - rep % 2), dt="1.25",
               c0="0.01", t_step_us=t, t_run_ms=t * 20 / 1000, run_tag=tag)
    return row


def micro_row(bench, kernel, size, **values):
    row = dict.fromkeys(MICRO_COLUMNS, "")
    row.update(schema_version="1", round="1", bench=bench, kernel=kernel, size_bytes=size,
               check="PASS", **values)
    return row


def report(tag, variant, instance, r, call, shape, candidates, product=None):
    return (f"{tag} {instance} R={r} sbmc_run: {variant} call={call} replicas={r} "
            f"product={product or PRODUCTS[variant]} candidates={candidates} "
            f"chosen={TILE_CONFIGS.index(shape)} tuning_ms=0.123 algorithm={shape}")


def campaign(prefix="f13r2", times=TIMES, shapes=SHAPES, config_times=CONFIG_TIMES,
             auto_calls=AUTO_CALLS):
    """The rows of steps.csv and configs.csv, the micro rows and the lines of algorithms.txt."""
    steps, configs, lines = [], [], []
    candidates = 3 if prefix == "f13r2" else len(TILE_CONFIGS)
    for instance, table in times.items():
        for series, values in table.items():
            for r, t in zip(GRID, values):
                steps += [result(f"{prefix}_{series}", series, instance, r, t * f, k)
                          for k, f in enumerate(FACTORS)]
                if series == "g2":
                    continue
                chosen = (auto_calls[r] if (instance, series) == ("C", "g3")
                          else ["64x32x32"] * 4)
                lines += [report(f"{prefix}_{series}", series, instance, r, k, c, candidates)
                          for k, c in enumerate(chosen, 1)]
    for r, values in config_times.items():
        for shape, t in zip(shapes, values):
            configs += [result(f"{prefix}_cfg_{shape}", "g3", "C", r, t * f, k)
                        for k, f in enumerate(FACTORS)]
            lines += [report(f"{prefix}_cfg_{shape}", "g3", "C", r, k, shape, 1)
                      for k in range(1, 5)]
    micro = [micro_row("bandwidth", "read", str(size << 20), gbps=str(gbps))
             for size, gbps in ((8, 1000), (1024, 200), (64, 400))]
    micro += [micro_row("bandwidth", "copy", str(1024 << 20), gbps="150")]
    micro += [micro_row("compute", kernel, "", gops=str(gops), sm_clock_kernel_mhz="2000",
                        ops_per_clk_sm=str(opc))
              for kernel, gops, opc in (("ffma", 9000, 256), ("popc", 20000, 512),
                                        ("imma", 100000, 2048))]
    return steps, configs, micro, lines


def ncu_rows(time_scale=1.0, units=True, l2=True, single_balance=None, time_unit="ns",
             profiles=None):
    """The raw page: the header, the row of units (optional; times in time_unit) and the launches
    of every profile (times divided by time_scale, in usecond when it is not 1; with l2, a column
    of L2 read sectors, L2_FACTOR x the DRAM read bytes)."""
    header = NCU_HEADER + (["lts__t_sectors_op_read.sum"] if l2 else [])
    rows = [header]
    if units:
        unit = dict(zip(NCU_HEADER, NCU_UNITS), **{"lts__t_sectors_op_read.sum": "sector"})
        unit["gpu__time_duration.sum"] = time_unit
        if time_scale != 1.0:
            unit["gpu__time_duration.sum"] = "usecond"
        rows.append([unit[c] for c in header])
    for (series, r), (launch_list, _) in (profiles or PROFILES).items():
        kept = launch_list
        if (series, r) == single_balance:  # drop every balance after the first
            seen = 0
            kept = []
            for item in launch_list:
                seen += "balance_kernel" in item[0]
                if "balance_kernel" not in item[0] or seen == 1:
                    kept.append(item)
        for k, (kernel, ns, read, write, sm, dram) in enumerate(kept):
            time = ns / time_scale
            values = dict(series=series, instance="C", replicas=str(r), ID=str(k),
                          **{"Process ID": "4242", "Process Name": "sbmc_run",
                             "Kernel Name": kernel, "Block Size": "(256, 1, 1)",
                             "dram__bytes_read.sum": f"{read * 1000:,}",
                             "dram__bytes_write.sum": str(write * 1000),
                             "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed": str(dram),
                             "gpu__time_duration.sum": f"{time:,}" if time_scale == 1.0
                             else repr(time),
                             "lts__t_bytes.sum": "1,000,000",
                             "sm__throughput.avg.pct_of_peak_sustained_elapsed": str(sm),
                             "smsp__tile_ops.sum": "77" if "sb_tile" in kernel else "n/a",
                             "lts__t_sectors_op_read.sum": str(L2_FACTOR * read * 1000 / 32)})
            rows.append([values[c] for c in header])
    return rows


def write_ncu(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        csv.writer(out, lineterminator="\n", quoting=csv.QUOTE_ALL).writerows(rows)


def expected_ncu(series, r, l2=True, profiles=None):
    """{role: (launches, time us, read, write, l2 or "", sm, dram)} of step m = 1."""
    window = (profiles or PROFILES)[(series, r)][1]

    def role(kernel):
        if "sb_tile_step_kernel" in kernel or "step_kernel<" in kernel:
            return "step"
        if any(name in kernel for name in ("balance_kernel", "init_kernel", "copy_best")):
            return "other"
        return "product"

    def total(items):
        time = sum(x[1] for x in items) / 1000
        return (len(items), time, sum(x[2] for x in items) * 1000,
                sum(x[3] for x in items) * 1000,
                L2_FACTOR * sum(x[2] for x in items) * 1000 if l2 else "",
                sum(x[4] * x[1] for x in items) / 1000 / time,
                sum(x[5] * x[1] for x in items) / 1000 / time)

    result = {name: total([x for x in window if role(x[0]) == name])
              for name in ("product", "step", "other") if any(role(x[0]) == name for x in window)}
    result["step_total"] = total(window)
    return result


def bytes_model(series, n, r):
    p = (n + 127) // 128 * 128
    series = "g3" if series.startswith("cfg_") else series  # the model of g3
    return {"g2": p * p + 27 * p * r, "g3c": p * p + 27 * p * r, "g3": p * p + 22 * p * r,
            "g4b1": p * p / 8 + 27.25 * p * r}[series]


def reads_model(series, n, r):
    p = (n + 127) // 128 * 128
    series = "g3" if series.startswith("cfg_") else series
    return {"g2": p * p + 14 * p * r, "g3c": p * p + 14 * p * r, "g3": p * p + 12 * p * r,
            "g4b1": p * p / 8 + 14.125 * p * r}[series]


def check_ncu(out, l2=True, profiles=None, order=("g2", "g2", "g3c", "g3", "g3", "g4b1")):
    rows = read_csv(out / "g3_ncu.csv")
    got = {(x["series"], int(x["replicas"]), x["role"]): x for x in rows}
    count = 0
    for series, r in profiles or PROFILES:
        for role, values in expected_ncu(series, r, l2, profiles).items():
            count += 1
            launches, time, read, write, l2_read, sm, dram = values
            row = got.get((series, r, role))
            require(row is not None, f"missing g3_ncu row {series} R={r} {role}")
            expect(row, instance="C", launches=launches, time_us=time, dram_read_bytes=read,
                   dram_write_bytes=write, l2_read_bytes=l2_read, sm_pct=sm, dram_pct=dram,
                   reread=(read + write) / bytes_model(series, 300, r)
                   if role == "step_total" else "",
                   reads_model=reads_model(series, 300, r) if role == "step_total" else "",
                   reread_l2=l2_read / reads_model(series, 300, r)
                   if role == "step_total" and l2 else "")
    require(len(rows) == count, f"g3_ncu.csv has {len(rows)} rows, expected {count}")
    require([x["series"] for x in rows if x["role"] == "step_total"] == list(order),
            "order of the profiles")
    return rows


def table_names():
    """The names of kSbTileConfigs in src/gpu/sb_tile.hpp, in the order of the table."""
    text = SB_TILE_HPP.read_text(encoding="utf-8")
    table = text[text.index("kSbTileConfigs[kSbTileConfigCount] = {"):]
    return tuple(re.findall(r'\{"([^"]+)",', table[:table.index("};")]))


def run_analysis(command, status, diagnostic=None):
    proc = subprocess.run(command, capture_output=True, text=True)
    require(proc.returncode == status, f"exit {proc.returncode} != {status}: {proc.stderr}")
    if diagnostic:
        require(diagnostic in proc.stderr, f"missing {diagnostic!r}: {proc.stderr}")


def f13r5_checks(work, baseline_summary):
    """F13-R5: --prefix f13r5, a partial table of forced configurations, the profiles cfg_<name>
    and --baseline (the g3_steps_summary.csv of the first campaign)."""
    work.mkdir(parents=True, exist_ok=True)
    steps, configs, micro, algorithms, ncu, baseline = (
        work / name for name in ("steps.csv", "configs.csv", "micro.csv", "algorithms.txt",
                                 "ncu_raw.csv", "baseline.csv"))
    out = work / "analysis"
    command = [sys.executable, "-I", "-B", str(PYROOT / "sbmc_g3.py"), "analyze",
               "--steps", str(steps), "--configs", str(configs), "--micro", str(micro),
               "--algorithms", str(algorithms), "--ncu", str(ncu), "--out", str(out),
               "--prefix", "f13r5"]
    with_baseline = command + ["--baseline", str(baseline)]
    times = {name: R5_TIMES[name] for name in R5_INSTANCES}
    step_rows, config_rows, micro_rows, lines = campaign("f13r5", times, R5_SHAPES,
                                                         R5_CONFIG_TIMES, R5_AUTO_CALLS)

    def write_all(configs_rows=config_rows, report_lines=lines):
        write_csv(steps, RESULTS_COLUMNS_2, step_rows)
        write_csv(configs, RESULTS_COLUMNS_2, configs_rows)
        write_csv(micro, MICRO_COLUMNS, micro_rows)
        algorithms.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
        write_ncu(ncu, ncu_rows(profiles=R5_PROFILES))
        baseline.write_bytes(baseline_summary)

    write_all()
    run_analysis(with_baseline, 0)
    header = next(csv.reader((out / "g3_configs.csv").open(encoding="utf-8")))
    require(header == ["instance", "n", "replicas", *(f"t_{c}_us" for c in R5_SHAPES),
                       "fastest", "auto", "match"], f"g3_configs.csv header: {header}")
    table = {int(x["replicas"]): x for x in read_csv(out / "g3_configs.csv")}
    expect(table[1], t_64x64x32_us=3, t_64x64x128w8_us=2, t_64x64x128w8o2_us=4,
           t_64x64x128w8g8_us=5, fastest="64x64x128w8", auto="64x64x128w8", match="1")
    expect(table[2], fastest="64x64x128w8", auto="64x64x128w8", match="1")  # tie, warm-up
    expect(table[4], fastest="64x64x128w8g8", auto="64x64x128w8g8", match="1")
    expect(table[64], fastest="64x64x128w8o2", auto="64x64x128w8l8", match="0")  # tie
    order = ("g2", "g3c", "cfg_64x64x128w8", "cfg_64x64x128w8", "cfg_64x64x128w8g8",
             "cfg_64x64x128w8g8")
    check_ncu(out, profiles=R5_PROFILES, order=order)
    for name in ("steps_vs_r.png", "ratio_vs_r.png", "fusion_vs_r.png", "roofline.png",
                 "configs_vs_r.png", "ncu_bytes.png"):
        path = out / "plots" / name
        require(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), f"invalid {name}")
    text = (out / "analysis.txt").read_text(encoding="utf-8").splitlines()
    require(len(text) == 14, f"analysis.txt has {len(text)} lines: {text}")
    gains = [line for line in text if line.startswith("GAIN ")]
    require(gains == ["GAIN A N=100 (baseline / this campaign): R=1 g2=x1 g3c=x1 g3=x1; "
                      "R=64 g2=x1 g3c=x1 g3=x1; R=2048 g2=n/a g3c=n/a g3=n/a",
                      "GAIN C N=300 (baseline / this campaign): R=1 g2=x1 g3c=x1 g3=x2; "
                      "R=64 g2=x1 g3c=x1 g3=x2; R=2048 g2=n/a g3c=n/a g3=n/a"]
            and text.index(gains[0]) == 7, f"gain lines: {text}")
    items = {}
    for (series, r), _ in R5_PROFILES.items():
        total = expected_ncu(series, r, profiles=R5_PROFILES)["step_total"]
        items[(series, r)] = (f"{series[4:]} step={total[1]:.6g} us reread_l2="
                              f"{total[4] / reads_model(series, 300, r):.3g} dram_l2="
                              f"{1 / L2_FACTOR:.3g} sm=")
    cfg = [line for line in text if line.startswith("NCU cfg ")]
    require(len(cfg) == 2 and cfg[0].startswith("NCU cfg C R=1: " + items[("cfg_64x64x128w8", 1)])
            and "%; " + items[("cfg_64x64x128w8g8", 1)] in cfg[0]
            and cfg[0].endswith("%") and cfg[1].startswith(
                "NCU cfg C R=64: " + items[("cfg_64x64x128w8", 64)])
            and cfg[1].endswith("% balance_kernel"), f"NCU cfg lines: {cfg}")
    require([line.split(":")[0] for line in text[9:14]] ==
            ["NCU g2 C", "NCU g3c C", "NCU cfg C R=1", "NCU cfg C R=64", "CONFIGS C"],
            f"order of the lines: {text}")
    require(text[13] == "CONFIGS C: match 3/4 R; fastest 64x64x128w8 R=1-2, 64x64x128w8g8 R=4, "
            "64x64x128w8o2 R=64; auto 64x64x128w8 R=1-2, 64x64x128w8g8 R=4, 64x64x128w8l8 R=64",
            f"configs line: {text[13]}")
    run_analysis(command, 0)
    text = (out / "analysis.txt").read_text(encoding="utf-8").splitlines()
    require(len(text) == 12 and not any(line.startswith("GAIN") for line in text),
            f"analysis.txt without --baseline: {text}")
    rows = list(csv.DictReader(baseline_summary.decode("utf-8").splitlines()))
    fields = list(rows[0])
    baseline.write_text("\n".join([",".join(fields)] + [",".join(x[f] for f in fields)
                                                        for x in rows if x["instance"] != "A"])
                        + "\n", encoding="utf-8")
    run_analysis(with_baseline, 0)
    text = (out / "analysis.txt").read_text(encoding="utf-8").splitlines()
    require([line[:11] for line in text if line.startswith("GAIN")] == ["GAIN C N=30"],
            f"a baseline without A: {text}")
    print("f13r5: prefix, partial table, cfg profiles and baseline: PASS")

    baseline.write_text("\n".join([",".join(fields)] + [
        ",".join("301" if f == "n" and x["instance"] == "C" else x[f] for f in fields)
        for x in rows]) + "\n", encoding="utf-8")
    run_analysis(with_baseline, 1, f"{baseline}:1: instance C has n [301] in the baseline, 300")
    baseline.write_text("\n".join([",".join(f for f in fields if f != "t_step_us")] + [
        ",".join(x[f] for f in fields if f != "t_step_us") for x in rows]) + "\n",
        encoding="utf-8")
    run_analysis(with_baseline, 1, f"{baseline}:1: missing column 't_step_us'")
    write_all()
    run_analysis(command[:-2], 1, f"{steps}:2: unexpected run_tag 'f13r5_g2'")
    run_analysis(command[:-1] + ["f13-r5"], 2, "--prefix 'f13-r5': letters and digits only")
    write_all([x for x in config_rows if (x["run_tag"], x["replicas"])
               != ("f13r5_cfg_64x64x128w8o2", 4)],
              [line for line in lines if not line.startswith("f13r5_cfg_64x64x128w8o2 C R=4 ")])
    run_analysis(command, 1, f"{configs}:1: missing configuration 64x64x128w8o2 for C R=4")
    write_all([], [line for line in lines if "_cfg_" not in line])
    run_analysis(command, 1, f"{configs}:2: no data rows")  # at least one forced configuration
    write_all()
    raw = ncu_rows(profiles=R5_PROFILES)
    raw[-1][0] = "cfg_64x64x16"
    write_ncu(ncu, raw)
    run_analysis(command, 1, "series 'cfg_64x64x16' is not one of")
    print("f13r5: invalid inputs: PASS")


def main(work):
    work.mkdir(parents=True, exist_ok=True)
    names = table_names()
    require(TILE_CONFIGS == names and len(names) == 11 and TILE_CONFIGS[:3] == SHAPES,
            f"TILE_CONFIGS of sbmc_g3.py {TILE_CONFIGS} differs from {SB_TILE_HPP}: {names}")
    print("table of the configurations: PASS")
    steps, configs, micro, algorithms, ncu = (work / name for name in
                                              ("steps.csv", "configs.csv", "micro.csv",
                                               "algorithms.txt", "ncu_raw.csv"))
    out = work / "analysis"
    command = [sys.executable, "-I", "-B", str(PYROOT / "sbmc_g3.py"), "analyze",
               "--steps", str(steps), "--configs", str(configs), "--micro", str(micro),
               "--algorithms", str(algorithms), "--ncu", str(ncu), "--out", str(out)]

    def invoke(status, cmd=command, diagnostic=None):
        proc = subprocess.run(cmd, capture_output=True, text=True)
        require(proc.returncode == status, f"exit {proc.returncode} != {status}: {proc.stderr}")
        if diagnostic:
            require(diagnostic in proc.stderr, f"missing {diagnostic!r}: {proc.stderr}")

    step_rows, config_rows, micro_rows, lines = campaign()

    def write_all():
        write_csv(steps, RESULTS_COLUMNS_2, step_rows)
        write_csv(configs, RESULTS_COLUMNS_2, config_rows)
        write_csv(micro, MICRO_COLUMNS, micro_rows)
        algorithms.write_text("\n".join(lines) + "\n", encoding="utf-8")
        write_ncu(ncu, ncu_rows())

    write_all()
    invoke(0)

    # Steps summary: P = 128 for n 100, 512 for n 400 and 384 for n 300.
    summary = {(x["instance"], x["series"], int(x["replicas"])): x
               for x in read_csv(out / "g3_steps_summary.csv")}
    require(len(summary) == 36, f"{len(summary)} groups instead of 36")
    for instance, table in TIMES.items():
        n = INSTANCES[instance][0]
        for series, times in table.items():
            for r, t in zip(GRID, times):
                traffic = bytes_model(series, n, r)
                g2 = table["g2"][GRID.index(r)]
                expect(summary[instance, series, r], n=n, reps=3, t_step_us=t,
                       t_step_q1_us=0.75 * t, t_step_q3_us=1.5 * t,
                       gops=2 * n * n * r / (1000 * t), bytes_model=traffic,
                       intensity=2 * n * n * r / traffic,
                       ratio_g2="" if series == "g2" else g2 / t)
    print("steps summary: PASS")

    fusion = {(x["instance"], int(x["R"])): x for x in read_csv(out / "g3_fusion.csv")}
    require(len(fusion) == 12, f"{len(fusion)} fusion rows instead of 12")
    for instance, table in TIMES.items():
        for k, r in enumerate(GRID):
            g2, g3c, g3 = (table[s][k] for s in ("g2", "g3c", "g3"))
            expect(fusion[instance, r], n=INSTANCES[instance][0], t_g2=g2, t_g3c=g3c, t_g3=g3,
                   fusion=g3c / g3, tile_product=g2 / g3c, total=g2 / g3)
    print("fusion: PASS")

    table = {int(x["replicas"]): x for x in read_csv(out / "g3_configs.csv")}
    require(sorted(table) == list(GRID), f"config rows {sorted(table)}")
    expect(table[1], instance="C", n=300, t_64x64x32_us=3, t_64x32x32_us=4, t_32x32x32_us=5,
           fastest="64x64x32", auto="64x64x32", match="1")
    expect(table[2], fastest="64x32x32", auto="64x32x32", match="1")  # warm-up excluded
    expect(table[4], fastest="64x64x32", auto="mixed", match="0")  # tie: the smallest index
    expect(table[64], fastest="32x32x32", auto="64x64x32", match="0")
    print("configurations: PASS")

    check_ncu(out)
    tile = read_csv(out / "g3_ncu_tile.csv")
    require([(x["series"], x["replicas"], x["kernel"], x["metric"], x["unit"], x["value"])
             for x in tile] ==
            [("g3c", "1", "sb_tile_field_kernel", "smsp__tile_ops.sum", "tile", "77"),
             ("g3", "1", "sb_tile_step_kernel", "smsp__tile_ops.sum", "tile", "77"),
             ("g3", "64", "sb_tile_step_kernel", "smsp__tile_ops.sum", "tile", "77")],
            f"g3_ncu_tile.csv: {tile}")
    print("ncu: PASS")

    for name in ("steps_vs_r.png", "ratio_vs_r.png", "fusion_vs_r.png", "roofline.png",
                 "configs_vs_r.png", "ncu_bytes.png"):
        path = out / "plots" / name
        require(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), f"invalid {name}")
    text = (out / "analysis.txt").read_text(encoding="utf-8").splitlines()
    require(len(text) == 14 and len(text) <= 22, f"analysis.txt has {len(text)} lines: {text}")
    require(text[0] == "ROOFS dram_read=200 GB/s l2_read=1000 GB/s imma=100000 GOPS at 2000 MHz",
            f"roofs line: {text[0]}")
    require(text[1] == "STEP A N=100: R=1 g2=10 us g3c=8 us (x1.25) g3=5 us (x2); R=64 g2=640 us "
            "g3c=800 us (x0.8) g3=700 us (x0.914); R=2048 n/a", f"step line: {text[1]}")
    # A R=4: g3 equals g2, so g2 is "faster or equal" there (r_cross 4) and g3 does not win.
    require(text[4:7] == ["CROSS A N=100: g3 r_faster=1;2 r_cross=4 monotone=1",
                          "CROSS B N=400: g3 r_faster=1;4 r_cross=64 monotone=0",
                          "CROSS C N=300: g3 r_faster=1;2;4;64 r_cross=none monotone=1"],
            f"cross lines: {text[4:7]}")
    require(text[7] == "FUSION A fusion 1.14 (R=64)..2 (R=2) tile_product 0.8 (R=4)..1.25 (R=1); "
            "B fusion 0.667 (R=2)..2 (R=1) tile_product 1 (R=1)..1 (R=1); "
            "C fusion 20 (R=1)..20 (R=1) tile_product 0.5 (R=1)..0.5 (R=1)",
            f"fusion line: {text[7]}")
    require(text[8] == "FRACTION C R=2048: g2/imma=n/a g3c/imma=n/a g3/imma=n/a",
            f"fraction: {text[8]}")
    require([line.split(":")[0] for line in text[9:13]] ==
            ["NCU g2 C", "NCU g3c C", "NCU g3 C", "NCU g4b1 C"], f"ncu lines: {text[9:13]}")
    g3 = expected_ncu("g3", 1)["step_total"]
    require(text[11].startswith(f"NCU g3 C: R=1 step={g3[1]:.6g} us reread_l2="
                                f"{g3[4] / reads_model('g3', 300, 1):.3g} dram_l2="
                                f"{1 / L2_FACTOR:.3g} sm=80% sb_tile_step_kernel; R=64 "),
            f"ncu g3 line: {text[11]}")
    require(" sm=70% gemmSN_kernel_int32; R=64 " in text[9] and text[9].endswith(
        " sm=70% cutlass_80_tensorop_i16832gemm_s8_128x64_128x3_tn_align16"),
        f"ncu g2 line (main kernel: the GEMV and the GEMM, the GEMM named by its template "
        f"argument): {text[9]}")
    require(text[13] == "CONFIGS C: match 2/4 R; fastest 64x64x32 R=1, 64x32x32 R=2, "
            "64x64x32 R=4, 32x32x32 R=64; auto 64x64x32 R=1, 64x32x32 R=2, mixed R=4, "
            "64x64x32 R=64", f"configs line: {text[13]}")
    print("plots and analysis.txt: PASS")

    # The fraction at R 2048: one more R on C (the dense instance with the largest n).
    extra = [result(f"f13r2_{s}", s, "C", 2048, t * f, k)
             for s, t in (("g2", 1000), ("g3c", 2000), ("g3", 500)) for k, f in enumerate(FACTORS)]
    more = [report(f"f13r2_{s}", s, "C", 2048, k, "64x64x32", 3) for s in ("g3c", "g3")
            for k in range(1, 5)]
    step_rows += extra
    lines += more
    write_all()
    invoke(0)
    text = (out / "analysis.txt").read_text(encoding="utf-8").splitlines()
    ops = 2 * 300 * 300 * 2048
    require(text[8] == f"FRACTION C R=2048: g2/imma={ops / 1e6 / 100000:.4g} "
            f"g3c/imma={ops / 2e6 / 100000:.4g} g3/imma={ops / 5e5 / 100000:.4g}",
            f"fraction: {text[8]}")
    step_rows = step_rows[:-len(extra)]
    lines = lines[:-len(more)]
    print("fractions: PASS")

    # The raw page with times in "nsecond" and in usecond, without the row of units, without L2
    # read sectors.
    write_all()
    invoke(0)
    outputs = ("g3_ncu.csv", "g3_ncu_tile.csv", "analysis.txt")
    before = {name: (out / name).read_bytes() for name in outputs}
    write_ncu(ncu, ncu_rows(time_unit="nsecond"))
    invoke(0)
    require((out / "g3_ncu.csv").read_bytes() == before["g3_ncu.csv"],
            "g3_ncu.csv changed with times in nsecond")
    write_ncu(ncu, ncu_rows(time_scale=1000.0))
    invoke(0)
    require(all((out / name).read_bytes() == before[name] for name in outputs[:1]),
            "g3_ncu.csv changed with times in usecond")
    write_ncu(ncu, ncu_rows(units=False))
    invoke(0)
    require((out / "g3_ncu.csv").read_bytes() == before["g3_ncu.csv"],
            "g3_ncu.csv changed without the row of units")
    write_ncu(ncu, ncu_rows(l2=False))
    invoke(0)
    check_ncu(out, l2=False)
    text = (out / "analysis.txt").read_text(encoding="utf-8").splitlines()
    require(text[11].startswith(f"NCU g3 C: R=1 step={g3[1]:.6g} us reread="
                                f"{(g3[2] + g3[3]) / bytes_model('g3', 300, 1):.3g} sm=80% "
                                "sb_tile_step_kernel; R=64 ") and "reread_l2" not in text[11],
            f"ncu g3 line without the L2 column: {text[11]}")
    print("ncu units and L2 reads: PASS")

    # Invalid inputs: exit status 1 with the file and the line.
    write_all()
    bad = [dict(row) for row in step_rows]
    bad[3]["variant"] = "g3c"
    bad[3]["run_tag"] = "f13r2_g3"
    write_csv(steps, RESULTS_COLUMNS_2, bad)
    invoke(1, diagnostic=f"{steps}:5: run_tag f13r2_g3 needs variant g3")
    write_csv(steps, RESULTS_COLUMNS_2,
              [row for row in step_rows if (row["run_tag"], row["instance"], row["replicas"])
               != ("f13r2_g3c", "A", 4)])
    invoke(1, diagnostic=f"{steps}:1: missing series g3c for A R=4")
    steps.write_text("bad,header\n1,2\n", encoding="utf-8")
    invoke(1, diagnostic=f"{steps}:1: incorrect CSV header")
    write_all()
    original = algorithms.read_text(encoding="utf-8")
    first = next(i for i, line in enumerate(lines) if line.startswith("f13r2_g3 A R=1 "))
    algorithms.write_text(original.replace(lines[first],
                                           lines[first].replace("tile_fused", "tile_int8")),
                          encoding="utf-8")
    invoke(1, diagnostic=f"{algorithms}:{first + 1}: product tile_int8 differs from tile_fused")
    algorithms.write_text(original.replace(lines[first], lines[first].replace(
        "sbmc_run: g3 call=", "sbmc_run: g3c call=").replace("tile_fused", "tile_int8")),
        encoding="utf-8")
    invoke(1, diagnostic=f"{algorithms}:{first + 1}: report of g3c, but f13r2_g3 is variant g3")
    forced = next(i for i, line in enumerate(lines) if line.startswith("f13r2_cfg_64x64x32"))
    algorithms.write_text(original.replace(
        lines[forced], lines[forced].replace("chosen=0", "chosen=1").replace(
            "algorithm=64x64x32", "algorithm=64x32x32")), encoding="utf-8")
    invoke(1, diagnostic=f"{algorithms}:{forced + 1}: chosen 64x32x32 (candidates 1) differs "
           "from the forced configuration 64x64x32")
    algorithms.write_text(original, encoding="utf-8")
    write_csv(micro, MICRO_COLUMNS, [row for row in micro_rows if row["kernel"] != "imma"])
    invoke(1, diagnostic="missing point of the micro CSV: compute imma")
    write_all()
    write_ncu(ncu, ncu_rows(single_balance=("g3", 64)))
    invoke(1, diagnostic=f"{ncu}: profile g3 C R=64: 1 balance_kernel launch(es), 2 needed")
    rows = ncu_rows()
    column = rows[0].index("gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed")
    write_ncu(ncu, [row[:column] + row[column + 1:] for row in rows])
    invoke(1, diagnostic=f"{ncu}:1: missing column "
           "'gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed'")
    write_all()
    configs.unlink()
    invoke(1, diagnostic=f"{configs}:")
    write_all()
    invoke(2, command + ["--bogus"])
    invoke(2, [arg for arg in command if arg not in ("--ncu", str(ncu))])
    invoke(0)
    print("invalid inputs and usage: PASS")
    f13r5_checks(work / "f13r5", (out / "g3_steps_summary.csv").read_bytes())
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workdir", type=Path, required=True)
    args = parser.parse_args()
    try:
        import numpy  # noqa: F401
        import matplotlib  # noqa: F401
    except ImportError as exc:
        print(f"G3_VERDICT: SKIP ({exc})")
        sys.exit(77)
    try:
        main(args.workdir.resolve())
        print("G3_VERDICT: PASS")
    except (AssertionError, OSError, ValueError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        print("G3_VERDICT: FAIL")
        sys.exit(1)
