#!/usr/bin/env python3
"""Phase 10: G2 comparisons, candidate tuning and measured roofline.

Minimum DRAM traffic per step, with P = N_pad and Q = P * R:
G1 product reads J (4 P^2), signs (4 Q), writes F (4 Q); update reads
F, x, y, signs (16 Q), writes x, y, signs (12 Q): 4 P^2 + 36 Q.
G2 product reads J (P^2), signs (Q), writes F (4 Q); update reads
F, x, y, signs (13 Q), writes x, y, signs (9 Q): P^2 + 27 Q.
Energy and best-sign copies are neglected; work is 2*n*n*R operations.
"""
from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sbmc_g1 import (DataError, RUN_COLUMNS, TELEMETRY, numeric, quartiles, read_rows,
                     write_csv)  # noqa: E402
from sbmc_micro import ROOF_COLUMNS, STEP_COLUMNS  # noqa: E402
from sbmc_tts import RESULTS_COLUMNS_2  # noqa: E402

RUN_FIELDS = RUN_COLUMNS + [f"speedup_{phase}_{v}" for v in ("c1", "g1")
                            for phase in ("run", "solve")]
STEP_FIELDS = ["instance", "n", "variant", "replicas", "reps", "t_step_us", "t_step_q1_us",
               "t_step_q3_us", "gops", "bytes_model", "intensity", "f08_t_step_us", "ratio_f08",
               "ratio_g1_g2", "lt1_t_step_us", "ratio_lt1"]
FAMILIES = {"g1": "dense_fp32", "g2": "dense_int8"}


def grouped(path, variants, scaling):
    groups = defaultdict(list)
    for where, row in read_rows(path, RESULTS_COLUMNS_2):
        if (row["schema_version"] != "2" or row["algo"] != "dsb" or not row["instance"]
                or row["variant"] not in variants):
            raise DataError(f"{where}: unexpected schema, algorithm, instance or variant")
        for field in ("n", "replicas", "steps", "threads"):
            row[field] = numeric(row, field, where, integer=True, positive=True)
        for field in ("dt", "c0"):
            row[field] = numeric(row, field, where, positive=True)
        key = ((row["instance"], row["n"], row["variant"], row["replicas"]) if scaling else
               (row["instance"], row["variant"], row["replicas"], row["steps"]))
        if groups[key]:
            for field in ("dt", "c0", "threads", "n", "steps"):
                if row[field] != groups[key][0][1][field]:
                    raise DataError(f"{where}: inconsistent {field} in group {key}")
        if scaling:
            row["t_step_us"] = numeric(row, "t_step_us", where, positive=True)
        else:
            for field in ("t_run_ms", "t_solve_ms", "t_prep_ms", "t_check_ms", "mean_cut"):
                row[field] = numeric(row, field, where, positive=field in (
                    "t_run_ms", "t_solve_ms"), nonnegative=field in ("t_prep_ms", "t_check_ms"))
            row["best_cut"] = numeric(row, "best_cut", where, integer=True)
            for field in TELEMETRY:
                row[field] = numeric(row, field, where, positive=True) if row[field] else None
        groups[key].append((where, row))
    return groups


def paired(left, right, fields):
    where, row = left[0]
    for field in fields:
        if row[field] != right[0][1][field]:
            raise DataError(f"{where}: inconsistent paired {field} (with {right[0][0]})")


def summarize_runs(path):
    groups = grouped(path, ("c1", "g1", "g2"), False)
    result = {}
    for key, entries in sorted(groups.items()):
        name, variant, r, m = key

        def values(field):
            return [row[field] for _, row in entries if row[field] is not None]

        med, q1, q3 = quartiles(values("t_run_ms"))
        row = dict.fromkeys(RUN_FIELDS, "")
        row.update(instance=name, variant=variant, replicas=r, steps=m, reps=len(entries),
                   threads=entries[0][1]["threads"], t_run_ms=med, t_run_q1_ms=q1,
                   t_run_q3_ms=q3, best_cut=max(values("best_cut")),
                   mean_cut=statistics.mean(values("mean_cut")))
        for f in ("t_solve_ms", "t_prep_ms", "t_check_ms", *TELEMETRY):
            v = values(f)
            if v:
                row[f] = max(v) if f == "temp_max_c" else statistics.median(v)
        result[key] = row
    for key, row in result.items():
        name, variant, r, m = key
        for v in ("c1", "g1", "g2"):
            other = (name, v, r, m)
            if other not in result:
                raise DataError(f"{groups[key][0][0]}: missing paired variant {other}")
            paired(groups[key], groups[other], ("dt", "c0", "n"))
            if (variant == "g2" and v != "g2") or (variant == "g1" and v == "c1"):
                for phase in ("run", "solve"):
                    field = f"t_{phase}_ms"
                    target = f"speedup_{phase}_{v}" if variant == "g2" else f"speedup_{phase}"
                    row[target] = result[other][field] / row[field]
    return list(result.values())


def layout_times(path):
    result = {}
    seen = set()
    for where, row in read_rows(path, STEP_COLUMNS, allow_empty=True):
        if row["layout"] != "col" or row["family"] not in FAMILIES.values():
            continue
        key = (row["family"], *(numeric(row, f, where, integer=True, positive=True)
                                for f in ("n", "replicas")))
        if key in seen:
            raise DataError(f"{where}: duplicate F08 row {key}")
        seen.add(key)
        # sbmc_micro writes no time for an unsupported path; it is not a measured reference.
        if row["path"] == "none" and row["t_step_ms"] == "":
            continue
        result[key] = 1000 * numeric(row, "t_step_ms", where, positive=True)
    return result


def roof_values(path):
    result = {}
    for where, row in read_rows(path, ROOF_COLUMNS):
        name = row["name"]
        if name not in ("dram_read", "ffma", "imma"):
            continue
        if name in result or row["unit"] != ("GB/s" if name == "dram_read" else "GOPS"):
            raise DataError(f"{where}: duplicate roof or incorrect unit for {name}")
        result[name] = numeric(row, "value", where, positive=True)
    for name in ("dram_read", "ffma", "imma"):
        if name not in result:
            raise DataError(f"{path}:1: missing roof {name}")
    return result


def summarize_steps(path, lt_path, layout):
    groups = grouped(path, ("g1", "g2"), True)
    lt = grouped(lt_path, ("g2",), True)
    result = {}
    for key, entries in sorted(groups.items()):
        name, n, v, r = key
        med, q1, q3 = quartiles([row["t_step_us"] for _, row in entries])
        p = ((n + 31) // 32) * 32
        traffic = 4*p*p + 36*p*r if v == "g1" else p*p + 27*p*r
        ops = 2*n*n*r
        f08 = layout.get((FAMILIES[v], n, r))
        row = dict.fromkeys(STEP_FIELDS, "")
        row.update(instance=name, n=n, variant=v, replicas=r, reps=len(entries),
                   t_step_us=med, t_step_q1_us=q1, t_step_q3_us=q3, gops=ops/(1000*med),
                   bytes_model=traffic, intensity=ops/traffic,
                   f08_t_step_us=f08 if f08 is not None else "",
                   ratio_f08=med/f08 if f08 is not None else "")
        result[key] = row
    for key, row in result.items():
        name, n, v, r = key
        other = (name, n, "g1" if v == "g2" else "g2", r)
        if other not in result:
            raise DataError(f"{groups[key][0][0]}: missing paired scaling variant {other}")
        paired(groups[key], groups[other], ("dt", "c0", "steps"))
        if v == "g2":
            row["ratio_g1_g2"] = result[other]["t_step_us"] / row["t_step_us"]
        if key in lt:
            paired(groups[key], lt[key], ("dt", "c0", "steps", "threads"))
            row["lt1_t_step_us"] = statistics.median(x["t_step_us"] for _, x in lt[key])
            row["ratio_lt1"] = row["lt1_t_step_us"] / row["t_step_us"]
    for key in lt:
        if key not in result:
            raise DataError(f"{lt[key][0][0]}: missing scaling group {key}")
    dense = {(key[0], key[1]) for key in lt}
    if len(dense) != 1:
        raise DataError(f"{lt_path}:1: expected one dense instance in lt1")
    dense = next(iter(dense))
    for key in groups:
        if key[:2] == dense and key[2] == "g2" and key not in lt:
            raise DataError(f"{lt_path}:1: missing lt1 group {key}")
    return list(result.values()), dense


def plots(out, steps, layout, roofs, dense):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    series = defaultdict(list)
    for row in steps:
        series[(row["instance"], row["n"], row["variant"])].append(
            (row["replicas"], row["t_step_us"]))
    for (family, n, r), t in layout.items():
        if any(row["n"] == n for row in steps):
            series[("F08", n, family)].append((r, t))
    for per, filename in ((False, "steps_vs_r.png"), (True, "per_replica_vs_r.png")):
        fig, ax = plt.subplots()
        for (name, n, v), points in series.items():
            x, y = zip(*sorted(points))
            ax.loglog(x, [t/r if per else t for r, t in zip(x, y)], marker="o",
                      label=f"{name} {v} (N={n})")
        ax.set(xlabel="Replicas R",
               ylabel="Step time per replica (us)" if per else "Step time (us)")
        ax.grid(True, which="both", alpha=.25)
        ax.legend(fontsize="small")
        fig.tight_layout()
        fig.savefig(out / filename, dpi=150)
        plt.close(fig)
    d = [row for row in steps if (row["instance"], row["n"]) == dense]
    fig, ax = plt.subplots()
    for v in ("g1", "g2"):
        rows = [row for row in d if row["variant"] == v]
        ax.loglog([r["intensity"] for r in rows], [r["gops"] for r in rows], "o-", label=v)
    x = [min(r["intensity"] for r in d)/2, max(r["intensity"] for r in d)*2]
    ax.loglog(x, [roofs["dram_read"]*i for i in x], "--", label="DRAM read")
    for roof in ("ffma", "imma"):
        ax.axhline(roofs[roof], linestyle=":", label=roof)
    ax.set(xlabel="Arithmetic intensity (op/byte)", ylabel="Throughput (Gop/s)")
    ax.legend()
    ax.grid(True, which="both", alpha=.25)
    fig.tight_layout()
    fig.savefig(out / "roofline.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots()
    rows = sorted((r for r in d if r["variant"] == "g2"), key=lambda r: r["replicas"])
    for field, label in (("t_step_us", "K=8"), ("lt1_t_step_us", "K=1")):
        ax.loglog([r["replicas"] for r in rows], [r[field] for r in rows], "o-", label=label)
    ax.set(xlabel="Replicas R", ylabel="Step time (us)")
    ax.legend()
    ax.grid(True, which="both", alpha=.25)
    fig.tight_layout()
    fig.savefig(out / "lt_candidates.png", dpi=150)
    plt.close(fig)


def analysis_lines(runs, steps, roofs, dense):
    lines = []
    for row in runs:
        if row["variant"] == "g2":
            lines.append(f"{row['instance']} R={row['replicas']} M={row['steps']}: " +
                         " ".join(f"{f}={row[f]:.6g}" for f in RUN_FIELDS[-4:]))
    by_instance = defaultdict(dict)
    for row in steps:
        if row["variant"] == "g2":
            by_instance[(row["instance"], row["n"])][row["replicas"]] = row
    for (name, n), rows in by_instance.items():
        parts = []
        for r in (1, 64, 2048):
            if r in rows:
                a = rows[r]
                parts.append(f"R={r}: {a['t_step_us']:.6g} us ratio={a['ratio_g1_g2']:.6g} "
                             f"gops={a['gops']:.6g}")
            else:
                parts.append(f"R={r}: n/a")
        lines.append(f"{name} N={n}: " + "; ".join(parts))
    d = by_instance[dense]
    best = max(d.values(), key=lambda row: row["ratio_lt1"])
    lines.append(f"LT1_MAX: R={best['replicas']} ratio_lt1={best['ratio_lt1']:.6g}")
    fraction = d[2048]["gops"]/roofs["imma"] if 2048 in d else None
    lines.append(f"IMMA_FRACTION R=2048: {fraction:.6g}" if fraction is not None else
                 "IMMA_FRACTION R=2048: n/a")
    return lines if len(lines) <= 16 else lines[:15] + ["; ".join(lines[15:])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    analyze = parser.add_subparsers(dest="command", required=True).add_parser("analyze")
    for flag in ("runs", "steps", "lt1", "layout", "roofs", "out"):
        analyze.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    try:
        runs = summarize_runs(args.runs)
        layout = layout_times(args.layout)
        roofs = roof_values(args.roofs)
        steps, dense = summarize_steps(args.steps, args.lt1, layout)
        (args.out / "plots").mkdir(parents=True, exist_ok=True)
        plots(args.out / "plots", steps, layout, roofs, dense)
        write_csv(args.out / "g2_runs_summary.csv", RUN_FIELDS, runs)
        write_csv(args.out / "g2_steps_summary.csv", STEP_FIELDS, steps)
        (args.out / "analysis.txt").write_text(
            "\n".join(analysis_lines(runs, steps, roofs, dense)) + "\n", encoding="utf-8")
    except (DataError, OSError, ImportError) as exc:
        print(f"sbmc_g2: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
