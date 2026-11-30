#!/usr/bin/env python3
"""F09-R2: synthetic CSV tests of the G1 analysis (no GPU needed)."""
from __future__ import annotations

import argparse
import csv
import math
import subprocess
import sys
from pathlib import Path

PYROOT = Path(__file__).resolve().parents[2] / "python"
sys.path.insert(0, str(PYROOT))
from sbmc_micro import STEP_COLUMNS  # noqa: E402
from sbmc_tts import RESULTS_COLUMNS_2  # noqa: E402


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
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
        require(ok, f"{key}: got {row[key]!r}, expected {value!r}")


def main(work):
    work.mkdir(parents=True, exist_ok=True)
    runs, steps, layout = (work / f"{name}.csv" for name in ("runs", "steps", "layout"))
    out = work / "analysis"
    command = [sys.executable, "-I", "-B", str(PYROOT / "sbmc_g1.py"), "analyze",
               "--runs", str(runs), "--steps", str(steps), "--layout", str(layout),
               "--out", str(out)]

    def invoke(status, cmd=command, diagnostic=None):
        proc = subprocess.run(cmd, capture_output=True, text=True)
        require(proc.returncode == status, f"exit {proc.returncode} != {status}: {proc.stderr}")
        if diagnostic:
            require(diagnostic in proc.stderr, f"missing {diagnostic!r}: {proc.stderr}")

    def result(instance, variant, n, r, m, t, i, **extra):
        row = dict.fromkeys(RESULTS_COLUMNS_2, "")
        row.update(schema_version="2", instance=instance, algo="dsb", variant=variant,
                   n=n, replicas=r, steps=m, rep=i, threads=2, dt="0.5", c0="0.1",
                   t_run_ms=t, t_solve_ms=t+4, t_prep_ms=3, t_check_ms=1,
                   t_step_us=t*1000/m, best_cut=10+i, mean_cut=8+i)
        row.update(extra)
        return row

    run_rows = []
    for instance, n, multiplier in (("A", 10, 1), ("B", 20, 2)):
        for variant, factor in (("g1", 1), ("c1", 4)):
            for i, t in enumerate((1, 3, 5, 7)):
                telemetry = {} if variant == "c1" else dict(
                    sm_clock_avg_mhz=(100, "", 300, 500)[i],
                    temp_max_c=(50, 60, "", 55)[i], power_avg_w=(10, 20, "", 40)[i])
                run_rows.append(result(instance, variant, n, 64, 100,
                                       t*multiplier*factor, i, **telemetry))
    write_csv(runs, RESULTS_COLUMNS_2, run_rows)
    step_rows = []
    for instance, n in (("A", 10), ("B", 20)):
        for r in (1, 64, 2048):
            for i, t in enumerate((2, 4, 8)):
                step_rows.append(result(instance, "g1", n, r, 20, 1, i,
                                        t_step_us=t*r))
    write_csv(steps, RESULTS_COLUMNS_2, step_rows)
    f08 = [dict(family="dense_fp32", dimension=f"N{n}", n=n, n_pad=32, replicas=r,
                layout="col", t_product_ms=0.001*r, t_update_ms=0.001*r,
                t_step_ms=0.002*r, path="sgemm", ratio_row_col=1)
           for n, r in ((10, 1), (10, 64), (10, 2048), (20, 1), (20, 64))]
    # A different family/layout must never be selected even when n and R match.
    f08 += [dict(f08[0], family="dense_int8", t_step_ms=999),
            dict(f08[0], layout="row", t_step_ms=999)]
    write_csv(layout, STEP_COLUMNS, f08)
    invoke(0)
    summary = {(x["instance"], x["variant"]): x for x in read_csv(out / "g1_vs_c1_summary.csv")}
    require(len(summary) == 4, "comparison groups")
    expect(summary["A", "g1"], reps=4, threads=2, t_run_ms=4, t_run_q1_ms=2.5, t_run_q3_ms=5.5,
           t_solve_ms=8, t_prep_ms=3, t_check_ms=1, best_cut=13, mean_cut=9.5,
           sm_clock_avg_mhz=300, power_avg_w=20, temp_max_c=60, speedup_run=4, speedup_solve=2.5)
    expect(summary["A", "c1"], t_run_ms=16, t_run_q1_ms=10, t_run_q3_ms=22,
           sm_clock_avg_mhz="", power_avg_w="", temp_max_c="", speedup_run="", speedup_solve="")
    expect(summary["B", "g1"], t_run_ms=8, t_run_q1_ms=5, t_run_q3_ms=11,
           speedup_run=4, speedup_solve=3)
    scaling = {(x["instance"], int(x["replicas"])): x
               for x in read_csv(out / "g1_steps_summary.csv")}
    require(len(scaling) == 6, "scaling groups")
    for instance, n in (("A", 10), ("B", 20)):
        for r in (1, 64, 2048):
            missing = instance == "B" and r == 2048
            expect(scaling[instance, r], n=n, reps=3, t_step_us=4*r, t_step_q1_us=3*r,
                   t_step_q3_us=6*r, gops=n*n/2000, f08_t_step_us="" if missing else 2*r,
                   ratio_g1_f08="" if missing else 2)
    for name in ("steps_vs_r.png", "per_replica_vs_r.png"):
        path = out / "plots" / name
        require(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), f"invalid {name}")
    lines = (out / "analysis.txt").read_text(encoding="utf-8").splitlines()
    require(len(lines) == 4 and len(lines) <= 12 and "ratio=n/a" in lines[-1], "analysis.txt")
    print("synthetic summaries and plots: PASS")

    bad = [dict(row) for row in run_rows]
    bad[1]["dt"] = "0.7"
    write_csv(runs, RESULTS_COLUMNS_2, bad)
    invoke(1, diagnostic=f"{runs}:3: inconsistent dt")
    write_csv(runs, RESULTS_COLUMNS_2, run_rows)
    original = layout.read_text(encoding="utf-8")
    layout.write_text("bad,header\n", encoding="utf-8")
    invoke(1, diagnostic=f"{layout}:1:")
    layout.write_text(original, encoding="utf-8")
    steps.unlink()
    invoke(1, diagnostic=f"{steps}:1:")
    invoke(2, command + ["--bogus"])
    print("invalid inputs and usage: PASS")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, required=True)
    args = parser.parse_args()
    try:
        import numpy  # noqa: F401
        import matplotlib  # noqa: F401
    except ImportError as exc:
        print(f"G1_VERDICT: SKIP ({exc})")
        sys.exit(77)
    try:
        main(args.workdir.resolve())
        print("G1_VERDICT: PASS")
    except (AssertionError, OSError, ValueError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        print("G1_VERDICT: FAIL")
        sys.exit(1)
