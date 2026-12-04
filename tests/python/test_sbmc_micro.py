#!/usr/bin/env python3
"""python/sbmc_micro.py, the analysis of the microbenchmarks of phase 08 (F08-C3, sections 5.3 and
5.4).

Run by CTest as:
  <python> -I -B test_sbmc_micro.py --pyroot <root>/python --workdir <build>/tests/micro
The test writes fake files to --workdir: a micro CSV (micro schema 1, three rounds, the points of
the roofs) and layout CSVs (layout schema 1, two rounds) with a dense dimension N 1031 (N_pad 1056)
and G22 (n 2000, N_pad 2016), R 1, 4, 33, every component of sbmc_bench layout, whose times come
from a rule of each case. Checks:
1. col faster everywhere (row 1.3 times col): LAYOUT_VERDICT single=col dense=col sparse=col; the
   ROOF lines and roofs.csv (medians over the rounds; launch_batch per launch in us); the columns
   and the rows of layout_summary.csv and layout_steps.csv; the plots, PDF and PNG, not empty;
2. row faster by more than 10% on the sparse dimension (0.8 times col) and slower on the dense
   one: single=none dense=col sparse=row, and the LAYOUT_FAMILY lines of the losses;
3. row 5% faster everywhere: both layouts admissible, so single=col dense=col sparse=col;
4. lt_int8 row and gemmex_int8 rejected (UNSUPPORTED): the row step of dense_int8 goes through
   transpose_s8 + lt_int8 col + transpose_i32, with its time; UNSUPPORTED rows have an empty time
   in layout_summary.csv;
5. errors of the data, exit 1: a FAIL row, a point missing in one round, a product missing in
   every round, the header of another schema, a partial last line; of the command line, exit 2.

Exit status: 0 passed, 1 failed, 77 when NumPy or matplotlib cannot be imported. The last line is
"MICRO_VERDICT: PASS", "MICRO_VERDICT: FAIL" or "MICRO_VERDICT: SKIP".
"""

from __future__ import annotations

import argparse
import csv
import platform
import shutil
import subprocess
import sys
from pathlib import Path

EXIT_PASS, EXIT_FAIL, EXIT_SKIP = 0, 1, 77
TOLERANCE = 1e-6
REPLICAS = (1, 4, 33)
DENSE = (1031, 1056)                # n, n_pad
SPARSE = ("G22", 2000, 2016, 39980)  # instance, n, n_pad, nnz
ALGORITHMS = ("ALG1", "ALG2", "ALG3")


class Report:
    def __init__(self) -> None:
        self.failures = 0

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        print(f"MICRO {name}: {'PASS' if ok else 'FAIL'}" + (f" ({detail})" if detail else ""))
        if not ok:
            self.failures += 1


def stderr_of(process):
    """Ignore only the two known Kaggle sitecustomize diagnostic lines."""
    ignored = {"Error in sitecustomize; set PYTHONVERBOSE for traceback:",
               "ModuleNotFoundError: No module named 'wrapt'"}
    return "".join(line for line in process.stderr.splitlines(keepends=True)
                   if line.strip() not in ignored)


def close(text: str, value: float) -> bool:
    try:
        return abs(float(text) - value) <= TOLERANCE * max(1.0, abs(value))
    except ValueError:
        return False


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})


# --- The micro CSV -------------------------------------------------------------------------

MIB = 1 << 20
# bench, kernel, size, values of the three rounds (gbps or gops or t_median_ms), MHz, ops/clk/SM.
MICRO_POINTS = [
    ("bandwidth", "read", 1024 * MIB, (186.0, 186.5, 185.0), None, None),
    ("bandwidth", "copy", 1024 * MIB, (169.0, 170.0, 169.5), None, None),
    ("bandwidth", "read", 8 * MIB, (585.0, 455.0, 585.1), None, None),
    ("bandwidth", "read", 64 * MIB, (190.0, 190.0, 190.0), None, None),
    ("pcie", "h2d_pinned", 1 * MIB, (5.0, 5.0, 5.0), None, None),
    ("pcie", "h2d_pinned", 256 * MIB, (12.7, 12.8, 12.6), None, None),
    ("pcie", "d2h_pinned", 256 * MIB, (13.1, 13.2, 13.0), None, None),
    ("compute", "ffma", None, (12937.0, 12951.0, 12958.0), (2683.0, 2685.0, 2692.0),
     (241.0, 241.1, 240.6)),
    ("compute", "dp4a", None, (27231.0, 27220.0, 27224.0), (2688.0, 2687.0, 2685.0),
     (506.5, 506.4, 506.9)),
    ("compute", "popc", None, (53474.0, 53495.0, 53148.0), (2683.0, 2683.0, 2670.0),
     (996.2, 996.7, 995.1)),
    ("compute", "imma", None, (106880.0, 106436.0, 107743.0), (2676.0, 2674.0, 2666.0),
     (1996.4, 1990.1, 2020.6)),
    ("compute", "hmma", None, (27150.0, 27147.0, 27143.0), (2686.0, 2689.0, 2686.0),
     (505.2, 504.6, 505.0)),
    ("launch", "launch_latency", None, (0.019523, 0.017806, 0.021493), None, None),
    ("launch", "launch_batch_10000", None, (54.78529, 53.17572, 57.11944), None, None),
]
EXPECTED_ROOFS = {  # name -> (value, unit)
    "dram_read": (186.0, "GB/s"), "dram_copy": (169.5, "GB/s"), "l2_read": (585.0, "GB/s"),
    "pcie_h2d_pinned": (12.7, "GB/s"), "pcie_d2h_pinned": (13.1, "GB/s"),
    "ffma": (12951.0, "GOPS"), "dp4a": (27224.0, "GOPS"), "popc": (53474.0, "GOPS"),
    "imma": (106880.0, "GOPS"), "hmma": (27147.0, "GOPS"),
    "launch_latency": (19.523, "us"), "launch_batch": (5.478529, "us"),
}


def micro_rows() -> list[dict[str, str]]:
    rows = []
    for k in range(3):
        for bench, kernel, size, values, mhz, opc in MICRO_POINTS:
            row = {"schema_version": "1", "round": str(k + 1), "bench": bench, "kernel": kernel,
                   "size_bytes": "" if size is None else str(size), "check": "PASS",
                   "reps": "5"}
            if bench in ("bandwidth", "pcie"):
                row["gbps"] = repr(values[k])
            elif bench == "compute":
                row.update(gops=repr(values[k]), sm_clock_kernel_mhz=repr(mhz[k]),
                           ops_per_clk_sm=repr(opc[k]))
            else:
                row["t_median_ms"] = repr(values[k])
            rows.append(row)
    return rows


# --- The layout CSV ------------------------------------------------------------------------


def layout_points() -> list[dict[str, str]]:
    """Every point of sbmc_bench layout for the two dimensions, without times."""
    n, n_pad = DENSE
    instance, sn, sn_pad, nnz = SPARSE
    points = []

    def add(component, kernel, layout, dim_n, dim_pad, r, inst="", algorithm="", nnz_text=""):
        points.append({"component": component, "kernel": kernel, "layout": layout,
                       "n": str(dim_n), "n_pad": str(dim_pad), "replicas": str(r),
                       "instance": inst, "nnz": nnz_text, "algorithm": algorithm,
                       "bytes": str(1000 * r), "ops": str(4000 * r) if component == "product"
                       else ""})

    for r in REPLICAS:
        add("product", "sgemm", "col", n, n_pad, r, algorithm="NN")
        add("product", "sgemm", "row", n, n_pad, r, algorithm="NN")
        add("product", "lt_int8", "col", n, n_pad, r, algorithm="TN")
        add("product", "lt_int8", "row", n, n_pad, r, algorithm="ROW_T")
        add("product", "gemmex_int8", "row", n, n_pad, r, algorithm="NN")
        add("transpose", "transpose_s8", "row", n, n_pad, r)
        add("transpose", "transpose_i32", "row", n, n_pad, r)
        for layout in ("col", "row"):
            add("pack", "pack", layout, n, n_pad, r)
        for kernel in ("update_f32", "update_i32"):
            for layout in ("col", "row"):
                add("update", kernel, layout, n, n_pad, r)
    for r in REPLICAS:
        for kernel in ("spmm_fp32", "spmm_int8"):
            for algorithm in ALGORITHMS:
                for layout in ("col", "row"):
                    add("product", kernel, layout, sn, sn_pad, r, instance, algorithm, str(nnz))
        for kernel in ("update_f32", "update_i32"):
            for layout in ("col", "row"):
                add("update", kernel, layout, sn, sn_pad, r)
    return points


def base_time(point: dict[str, str]) -> float:
    """Time of the col layout: distinct per component, kernel, algorithm and R."""
    r = int(point["replicas"])
    weights = {"sgemm": 3.0, "lt_int8": 1.0, "gemmex_int8": 1.5, "transpose_s8": 0.05,
               "transpose_i32": 0.1, "pack": 0.02, "update_f32": 0.3, "update_i32": 0.25,
               "spmm_fp32": 0.4, "spmm_int8": 0.5}
    algorithm = {"ALG1": 1.0, "ALG2": 1.2, "ALG3": 1.4}.get(point["algorithm"], 1.0)
    return weights[point["kernel"]] * algorithm * (1.0 + 0.1 * r)


def layout_rows(row_factor, unsupported=(), rounds=(1, 2)) -> list[dict[str, str]]:
    """The rows of every round: t = base_time, times row_factor(point) in the row layout."""
    rows = []
    for k in rounds:
        for point in layout_points():
            row = dict(point, schema_version="1", round=str(k), reps="5")
            key = (point["kernel"], point["layout"])
            if key in unsupported:
                row.update(check="UNSUPPORTED", reps="0")
            else:
                t = base_time(point) * (row_factor(point) if point["layout"] == "row" else 1.0)
                if point["component"] == "transpose":
                    t = base_time(point)  # always measured as given
                row.update(check="PASS", t_median_ms=repr(t * (1.0 + 0.001 * (k - 1))),
                           t_q1_ms=repr(t), t_q3_ms=repr(t))
            rows.append(row)
    return rows


def median_time(point: dict[str, str], row_factor, rounds=(1, 2)) -> float:
    t = base_time(point) * (row_factor(point) if point["layout"] == "row" else 1.0)
    values = sorted(t * (1.0 + 0.001 * (k - 1)) for k in rounds)
    middle = len(values) // 2
    return values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2


def main() -> int:
    parser = argparse.ArgumentParser(description="Checks of python/sbmc_micro.py.")
    parser.add_argument("--pyroot", required=True)
    parser.add_argument("--workdir", required=True)
    args = parser.parse_args()
    print(f"python: {platform.python_version()} ({sys.executable})")
    try:
        import matplotlib  # noqa: F401
        import numpy  # noqa: F401
    except ImportError as error:
        print(f"missing: {error} (run scripts/setup_python.sh, then configure again)")
        print("MICRO_VERDICT: SKIP")
        return EXIT_SKIP
    pyroot = Path(args.pyroot).resolve()
    sys.path.insert(0, str(pyroot))
    import sbmc_micro as sm

    work = Path(args.workdir).resolve()
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    report = Report()
    micro = work / "micro.csv"
    write(micro, sm.MICRO_COLUMNS, micro_rows())

    def analyze(name: str, rows: list[dict[str, str]] | None, *extra: str,
                layout: Path | None = None) -> subprocess.CompletedProcess:
        if layout is None:
            layout = work / f"{name}_layout.csv"
            write(layout, sm.LAYOUT_COLUMNS, rows or [])
        command = [sys.executable, "-I", "-B", str(pyroot / "sbmc_micro.py"), "analyze",
                   "--micro", str(micro), "--layout", str(layout), "--out", str(work / name)]
        return subprocess.run(command + list(extra), capture_output=True, text=True,
                              check=False, timeout=600)

    def verdict_line(result: subprocess.CompletedProcess) -> str:
        lines = [x for x in result.stdout.splitlines() if x.startswith("LAYOUT_VERDICT ")]
        return lines[0] if len(lines) == 1 else f"{len(lines)} verdict lines"

    def outcome(result: subprocess.CompletedProcess) -> str:
        return f"exit {result.returncode}: {stderr_of(result).strip()[:300]}"

    # 1. col faster everywhere.
    def slower(point):
        return 1.3

    result = analyze("col_best", layout_rows(slower))
    ok = result.returncode == 0 and result.stdout.strip().endswith("MICRO_DONE")
    report.check("col best: exit 0, last line MICRO_DONE", ok, outcome(result))
    report.check("col best: LAYOUT_VERDICT single=col dense=col sparse=col",
                 verdict_line(result) == "LAYOUT_VERDICT single=col dense=col sparse=col",
                 verdict_line(result))
    if ok:
        out = work / "col_best"
        roofs = {r["name"]: r for r in read(out / "roofs.csv")}
        roof_lines = [x for x in result.stdout.splitlines() if x.startswith("ROOF ")]
        good = (list(roofs) == list(EXPECTED_ROOFS) and len(roof_lines) == len(EXPECTED_ROOFS)
                and all(close(roofs[k]["value"], v) and roofs[k]["unit"] == u
                        for k, (v, u) in EXPECTED_ROOFS.items())
                and roofs["pcie_h2d_pinned"]["size_bytes"] == str(256 * MIB)
                and close(roofs["ffma"]["sm_clock_kernel_mhz"], 2685.0)
                and close(roofs["imma"]["ops_per_clk_sm"], 1996.4)
                and roofs["dram_read"]["rounds"] == "3"
                and "ROOF dram_read 186 GB/s" in roof_lines
                and "ROOF launch_batch 5.47853 us" in roof_lines)
        report.check("roofs: medians over three rounds, units, MHz, ops_per_clk_sm, ROOF lines",
                     good, f"{[(k, r['value'], r['unit']) for k, r in roofs.items()]}; "
                           f"{roof_lines[:3]}")
        summary = read(out / "layout_summary.csv")
        with (out / "layout_summary.csv").open(encoding="utf-8") as f:
            header = f.readline().strip().split(",")
        sgemm = next(r for r in summary if r["kernel"] == "sgemm" and r["layout"] == "row"
                     and r["replicas"] == "4")
        expected_t = median_time(next(p for p in layout_points() if p["kernel"] == "sgemm"
                                      and p["layout"] == "row" and p["replicas"] == "4"),
                                 slower)
        report.check("layout_summary.csv: columns, one row per point, median time, gops",
                     header == sm.SUMMARY_COLUMNS and len(summary) == len(layout_points())
                     and close(sgemm["t_median_ms"], expected_t) and sgemm["rounds"] == "2"
                     and close(sgemm["gops"], 16000.0 / (expected_t / 1000.0) / 1e9),
                     f"{len(summary)} rows, sgemm row R=4 {sgemm}")
        steps = read(out / "layout_steps.csv")
        with (out / "layout_steps.csv").open(encoding="utf-8") as f:
            header = f.readline().strip().split(",")
        fp32 = [s for s in steps if s["family"] == "dense_fp32" and s["replicas"] == "4"]
        point = {"kernel": "sgemm", "algorithm": "NN", "replicas": "4", "layout": "col"}
        update = {"kernel": "update_f32", "algorithm": "", "replicas": "4", "layout": "col"}
        t_col = median_time(point, slower) + median_time(update, slower)
        report.check("layout_steps.csv: columns, 4 families x 2 layouts x 3 R x their dimension, "
                     "step = product + update, ratio row/col",
                     header == sm.STEP_COLUMNS and len(steps) == 4 * 2 * 3
                     and len(fp32) == 2 and fp32[0]["layout"] == "col"
                     and close(fp32[0]["t_step_ms"], t_col)
                     and abs(float(fp32[0]["ratio_row_col"]) - 1.3) < 1e-2
                     and fp32[0]["dimension"] == "N1031" and fp32[0]["path"] == "sgemm"
                     and {s["dimension"] for s in steps if s["family"].startswith("sparse")}
                     == {"G22"},
                     f"{fp32}")
        plots = out / "plots"
        stems = ([f"step_{f}" for f in sm.FAMILIES] + [f"ratio_{f}" for f in sm.FAMILIES]
                 + ["products_roofline"])
        names = [plots / f"{s}.{e}" for s in stems for e in ("pdf", "png")]
        report.check("plots: step_*, ratio_* and products_roofline, PDF and PNG, not empty",
                     all(p.exists() and p.stat().st_size > 1000 for p in names),
                     ", ".join(p.name for p in names if not p.exists()))

    # 2. row faster by more than 10% on the sparse dimension.
    def sparse_row(point):
        return 0.8 if point["n_pad"] == str(SPARSE[2]) else 1.3

    result = analyze("sparse_row", layout_rows(sparse_row))
    report.check("row faster on the sparse dimension: single=none dense=col sparse=row",
                 result.returncode == 0
                 and verdict_line(result) == "LAYOUT_VERDICT single=none dense=col sparse=row",
                 f"{verdict_line(result)}; {outcome(result)}")
    families = [x for x in result.stdout.splitlines() if x.startswith("LAYOUT_FAMILY ")]
    report.check("LAYOUT_FAMILY lines: one per family and dimension, losses and their R",
                 len(families) == 4
                 and "LAYOUT_FAMILY sparse_fp32 G22 max_loss_col=25.0%@1 max_loss_row=-20.0%@1"
                 in families
                 and "LAYOUT_FAMILY dense_fp32 N1031 max_loss_col=-23.1%@1 "
                     "max_loss_row=30.0%@1" in families,
                 f"{families}")

    # 3. row 5% faster everywhere: both admissible, col.
    def five(point):
        return 0.95

    result = analyze("five", layout_rows(five))
    report.check("row 5% faster everywhere: both admissible, single=col dense=col sparse=col",
                 result.returncode == 0
                 and verdict_line(result) == "LAYOUT_VERDICT single=col dense=col sparse=col",
                 f"{verdict_line(result)}; {outcome(result)}")

    # 4. lt_int8 row and gemmex_int8 rejected: the transpose path.
    result = analyze("transposes", layout_rows(
        slower, unsupported={("lt_int8", "row"), ("gemmex_int8", "row")}))
    ok = result.returncode == 0
    if ok:
        out = work / "transposes"
        steps = read(out / "layout_steps.csv")
        row = next(s for s in steps if s["family"] == "dense_int8" and s["layout"] == "row"
                   and s["replicas"] == "33")
        lt_col = {"kernel": "lt_int8", "algorithm": "TN", "replicas": "33", "layout": "col"}
        expected = (base_time(lt_col)
                    + sum(base_time({"kernel": k, "algorithm": "", "replicas": "33",
                                     "layout": "row"}) for k in ("transpose_s8", "transpose_i32")))
        summary = read(out / "layout_summary.csv")
        rejected = [r for r in summary if r["check"] == "UNSUPPORTED"]
        ok = (row["path"] == "transpose_s8+lt_int8_col+transpose_i32"
              and abs(float(row["t_product_ms"]) - expected) <= 1e-3 * expected
              and len(rejected) == 2 * len(REPLICAS)
              and all(r["t_median_ms"] == "" and r["gops"] == "" for r in rejected))
        detail = f"{row}; {len(rejected)} UNSUPPORTED"
    else:
        detail = outcome(result)
    report.check("lt_int8 row and gemmex_int8 UNSUPPORTED: row path through the transposes",
                 ok, detail)

    # 5. Errors.
    rows = layout_rows(slower)
    rows[7]["check"] = "FAIL"
    result = analyze("fail", rows)
    report.check("a FAIL row: exit 1", result.returncode == 1 and "FAIL row" in stderr_of(result)
                 and stderr_of(result).startswith("sbmc_micro: "), outcome(result))
    rows = [r for r in layout_rows(slower)
            if not (r["round"] == "2" and r["kernel"] == "update_i32" and r["layout"] == "row"
                    and r["replicas"] == "4" and r["n_pad"] == "1056")]
    result = analyze("missing_round", rows)
    report.check("a point missing in one round: exit 1",
                 result.returncode == 1 and "missing point in round(s) 2" in stderr_of(result),
                 outcome(result))
    rows = [r for r in layout_rows(slower)
            if not (r["kernel"] == "spmm_int8" and r["algorithm"] == "ALG2"
                    and r["layout"] == "row" and r["replicas"] == "33")]
    result = analyze("missing_point", rows)
    report.check("a product missing in every round: exit 1",
                 result.returncode == 1 and "missing point: product" in stderr_of(result),
                 outcome(result))
    result = analyze("header", None, layout=micro)
    report.check("the header of micro schema 1 as the layout CSV: exit 1",
                 result.returncode == 1 and "layout schema 1" in stderr_of(result), outcome(result))
    partial = work / "partial_layout.csv"
    write(partial, sm.LAYOUT_COLUMNS, layout_rows(slower))
    partial.write_text(partial.read_text(encoding="utf-8").rstrip("\n"), encoding="utf-8")
    result = analyze("partial", None, layout=partial)
    report.check("a partial last line: exit 1",
                 result.returncode == 1 and "partial" in stderr_of(result), outcome(result))
    usage = subprocess.run([sys.executable, "-I", "-B", str(pyroot / "sbmc_micro.py"), "analyze",
                            "--micro", str(micro)], capture_output=True, text=True, check=False,
                           timeout=600)
    report.check("command line without --layout and --out: exit 2",
                 usage.returncode == 2 and stderr_of(usage).startswith("sbmc_micro: "),
                 f"exit {usage.returncode}: {stderr_of(usage).strip()[:200]}")

    verdict = "PASS" if report.failures == 0 else "FAIL"
    print(f"MICRO_VERDICT: {verdict}")
    return EXIT_PASS if report.failures == 0 else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
