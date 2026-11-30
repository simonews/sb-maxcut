#!/usr/bin/env python3
"""F10-R2: synthetic CSV tests of the G2 analysis (no GPU needed)."""
from __future__ import annotations

import argparse
import csv
import math
import subprocess
import sys
from pathlib import Path

PYROOT = Path(__file__).resolve().parents[2] / "python"
sys.path.insert(0, str(PYROOT))
from sbmc_micro import ROOF_COLUMNS, STEP_COLUMNS  # noqa: E402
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
    runs, steps, layout, lt1, roofs = (work / f"{name}.csv" for name in
                                      ("runs", "steps", "layout", "lt1", "roofs"))
    out = work / "analysis"
    command = [sys.executable, "-I", "-B", str(PYROOT / "sbmc_g2.py"), "analyze",
               "--runs", str(runs), "--steps", str(steps), "--layout", str(layout),
               "--lt1", str(lt1), "--roofs", str(roofs), "--out", str(out)]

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
        for variant, factor in (("g1", 2), ("g2", 1), ("c1", 4)):
            for i, t in enumerate((1, 3, 5, 7)):
                telemetry = {} if variant == "c1" else dict(
                    sm_clock_avg_mhz=(100, "", 300, 500)[i],
                    temp_max_c=(50, 60, "", 55)[i], power_avg_w=(10, 20, "", 40)[i])
                run_rows.append(result(instance, variant, n, 64, 100,
                                       t*multiplier*factor, i, **telemetry))
    write_csv(runs, RESULTS_COLUMNS_2, run_rows)
    step_rows, lt_rows = [], []
    for instance, n in (("A", 10), ("B", 20)):
        for r in (1, 64, 2048):
            for i, t in enumerate((2, 4, 8)):
                for v, factor in (("g1", 2), ("g2", 1)):
                    step_rows.append(result(instance, v, n, r, 20, 1, i,
                                            t_step_us=t*r*factor))
                if instance == "A":
                    lt_rows.append(result(instance, "g2", n, r, 20, 1, i,
                                          t_step_us=t*r*3))
    write_csv(steps, RESULTS_COLUMNS_2, step_rows)
    write_csv(lt1, RESULTS_COLUMNS_2, lt_rows)
    f08 = [dict(family=family, dimension=f"N{n}", n=n, n_pad=32, replicas=r,
                layout="col", t_product_ms=0.001*r, t_update_ms=0.001*r,
                t_step_ms=factor*0.001*r, path="product", ratio_row_col=1)
           for n, r in ((10, 1), (10, 64), (10, 2048), (20, 1), (20, 64))
           for family, factor in (("dense_fp32", 4), ("dense_int8", 1))]
    f08 += [dict(f08[0], layout="row", t_step_ms=999),
            dict(f08[0], family="dense_int8", n=20, replicas=2048, path="none", t_step_ms="")]
    write_csv(layout, STEP_COLUMNS, f08)
    roof_rows = [dict(name=name, value=value, unit=unit) for name, value, unit in
                 (("dram_read", 100, "GB/s"), ("ffma", 1000, "GOPS"), ("imma", 2000, "GOPS"))]
    write_csv(roofs, ROOF_COLUMNS, roof_rows)
    invoke(0)
    summary = {(x["instance"], x["variant"]): x for x in read_csv(out / "g2_runs_summary.csv")}
    require(len(summary) == 6, "comparison groups")
    expect(summary["A", "g2"], reps=4, threads=2, t_run_ms=4, t_run_q1_ms=2.5,
           t_run_q3_ms=5.5, t_solve_ms=8, t_prep_ms=3, t_check_ms=1, best_cut=13,
           mean_cut=9.5, sm_clock_avg_mhz=300, power_avg_w=20, temp_max_c=60,
           speedup_run_c1=4, speedup_solve_c1=2.5, speedup_run_g1=2, speedup_solve_g1=1.5)
    expect(summary["B", "g2"], t_run_ms=8, t_run_q1_ms=5, t_run_q3_ms=11,
           speedup_run_c1=4, speedup_solve_c1=3, speedup_run_g1=2, speedup_solve_g1=5/3)
    expect(summary["A", "g1"], speedup_run=2, speedup_solve=5/3, speedup_run_c1="")
    expect(summary["A", "c1"], sm_clock_avg_mhz="", power_avg_w="", temp_max_c="")
    scaling = {(x["instance"], x["variant"], int(x["replicas"])): x
               for x in read_csv(out / "g2_steps_summary.csv")}
    require(len(scaling) == 12, "scaling groups")
    for instance, n in (("A", 10), ("B", 20)):
        for r in (1, 64, 2048):
            missing = instance == "B" and r == 2048
            g1, g2 = scaling[instance, "g1", r], scaling[instance, "g2", r]
            # Both n values pad to 32. 4*32^2=4096, 36*32=1152; 32^2=1024, 27*32=864.
            b1, b2 = 4096+1152*r, 1024+864*r
            expect(g1, n=n, reps=3, t_step_us=8*r, t_step_q1_us=6*r, t_step_q3_us=12*r,
                   gops=n*n/4000, bytes_model=b1, intensity=2*n*n*r/b1,
                   f08_t_step_us="" if missing else 4*r, ratio_f08="" if missing else 2,
                   ratio_g1_g2="", ratio_lt1="")
            expect(g2, n=n, reps=3, t_step_us=4*r, t_step_q1_us=3*r, t_step_q3_us=6*r,
                   gops=n*n/2000, bytes_model=b2, intensity=2*n*n*r/b2,
                   f08_t_step_us="" if missing else r, ratio_f08="" if missing else 4,
                   ratio_g1_g2=2, lt1_t_step_us=12*r if instance == "A" else "",
                   ratio_lt1=3 if instance == "A" else "")
    for name in ("steps_vs_r.png", "per_replica_vs_r.png", "roofline.png", "lt_candidates.png"):
        path = out / "plots" / name
        require(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), f"invalid {name}")
    lines = (out / "analysis.txt").read_text(encoding="utf-8").splitlines()
    require(len(lines) == 6 and "ratio_lt1=3" in lines[-2], "analysis.txt")
    require("2.5e-05" in lines[-1], "IMMA fraction")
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
    write_csv(roofs, ROOF_COLUMNS, roof_rows[:-1])
    invoke(1, diagnostic=f"{roofs}:1: missing roof imma")
    write_csv(roofs, ROOF_COLUMNS, roof_rows)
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
        print(f"G2_VERDICT: SKIP ({exc})")
        sys.exit(77)
    try:
        main(args.workdir.resolve())
        print("G2_VERDICT: PASS")
    except (AssertionError, OSError, ValueError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        print("G2_VERDICT: FAIL")
        sys.exit(1)
