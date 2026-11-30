#!/usr/bin/env python3
"""Phase 09: summarize G1 versus C1 and the scaling with R (schema 2 and F08 layout)."""
from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

# Also usable with python -I -B, as in the repository's Python tests.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sbmc_micro import STEP_COLUMNS  # noqa: E402
from sbmc_tts import RESULTS_COLUMNS_2  # noqa: E402

RUN_COLUMNS = ["instance", "variant", "replicas", "steps", "reps", "threads",
               "t_run_ms", "t_run_q1_ms", "t_run_q3_ms", "t_solve_ms", "t_prep_ms",
               "t_check_ms", "best_cut", "mean_cut", "sm_clock_avg_mhz", "power_avg_w",
               "temp_max_c", "speedup_run", "speedup_solve"]
SCALING_COLUMNS = ["instance", "n", "replicas", "reps", "t_step_us", "t_step_q1_us",
                   "t_step_q3_us", "gops", "f08_t_step_us", "ratio_g1_f08"]
TELEMETRY = ("sm_clock_avg_mhz", "power_avg_w", "temp_max_c")


class DataError(ValueError):
    pass


def read_rows(path, columns, allow_empty=False):
    line = 1
    try:
        with path.open(encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source, strict=True)
            if reader.fieldnames != columns:
                raise DataError(f"{path}:1: incorrect CSV header")
            rows = []
            for row in reader:
                line = reader.line_num
                where = f"{path}:{line}"
                if None in row or any(value is None for value in row.values()):
                    raise DataError(f"{where}: incorrect number of columns")
                rows.append((where, row))
    except (OSError, UnicodeError, csv.Error) as exc:
        raise DataError(f"{path}:{line}: {exc}") from exc
    if not rows and not allow_empty:
        raise DataError(f"{path}:2: no data rows")
    return rows


def numeric(row, key, where, *, integer=False, positive=False, nonnegative=False):
    try:
        value = int(row[key]) if integer else float(row[key])
        if (not math.isfinite(value) or (positive and value <= 0)
                or (nonnegative and value < 0)):
            raise ValueError
        return value
    except (ValueError, OverflowError) as exc:
        raise DataError(f"{where}: invalid {key}={row[key]!r}") from exc


def groups(path, scaling=False):
    result = defaultdict(list)
    for where, row in read_rows(path, RESULTS_COLUMNS_2):
        if row["schema_version"] != "2" or row["algo"] != "dsb" or not row["instance"]:
            raise DataError(f"{where}: expected schema 2, dsb and a nonempty instance")
        if row["variant"] not in (("g1",) if scaling else ("c1", "g1")):
            raise DataError(f"{where}: unexpected variant {row['variant']!r}")
        for key in ("n", "replicas", "steps", "threads"):
            row[key] = numeric(row, key, where, integer=True, positive=True)
        for key in ("dt", "c0"):
            row[key] = numeric(row, key, where, positive=True)
        key = ((row["instance"], row["n"], row["replicas"]) if scaling else
               (row["instance"], row["variant"], row["replicas"], row["steps"]))
        if result[key]:
            first = result[key][0][1]
            for field in ("dt", "c0", "threads", "n", "steps"):
                if row[field] != first[field]:
                    raise DataError(f"{where}: inconsistent {field} in group {key}")
        fields = ("t_step_us",) if scaling else ("t_run_ms", "t_solve_ms", "t_prep_ms",
                                                  "t_check_ms", "mean_cut")
        for field in fields:
            row[field] = numeric(row, field, where, positive=field in (
                "t_step_us", "t_run_ms", "t_solve_ms"), nonnegative=field in (
                "t_prep_ms", "t_check_ms"))
        if not scaling:
            row["best_cut"] = numeric(row, "best_cut", where, integer=True)
            for field in TELEMETRY:
                row[field] = (numeric(row, field, where, positive=True) if row[field] else None)
        result[key].append((where, row))
    return result


def quartiles(values):
    # Linear interpolation, identical to numpy's default quantile (also for a singleton).
    ordered = sorted(values)

    def quantile(p):
        index = p * (len(ordered) - 1)
        low = math.floor(index)
        high = math.ceil(index)
        return ordered[low] + (ordered[high] - ordered[low]) * (index - low)

    return statistics.median(ordered), quantile(0.25), quantile(0.75)


def summarize_runs(path):
    grouped = groups(path)
    result = {}
    for key, entries in sorted(grouped.items()):
        rows = [row for _, row in entries]
        instance, variant, replicas, steps = key

        def values(field):
            return [row[field] for row in rows if row[field] is not None]

        med, q1, q3 = quartiles(values("t_run_ms"))
        summary = dict(instance=instance, variant=variant, replicas=replicas, steps=steps,
                       reps=len(rows), threads=rows[0]["threads"], t_run_ms=med,
                       t_run_q1_ms=q1, t_run_q3_ms=q3, best_cut=max(values("best_cut")),
                       mean_cut=statistics.mean(values("mean_cut")))
        for field in ("t_solve_ms", "t_prep_ms", "t_check_ms", *TELEMETRY):
            v = values(field)
            summary[field] = (max(v) if field == "temp_max_c" else statistics.median(v)) \
                if v else ""
        summary.update(speedup_run="", speedup_solve="")
        result[key] = summary
    for key, summary in result.items():
        instance, variant, replicas, steps = key
        other = (instance, "c1" if variant == "g1" else "g1", replicas, steps)
        where, row = grouped[key][0]
        if other not in result:
            raise DataError(f"{where}: missing paired variant for {key}")
        for field in ("dt", "c0", "n"):
            if row[field] != grouped[other][0][1][field]:
                raise DataError(f"{where}: inconsistent paired {field} for {key}")
        if variant == "g1":
            summary["speedup_run"] = result[other]["t_run_ms"] / summary["t_run_ms"]
            summary["speedup_solve"] = result[other]["t_solve_ms"] / summary["t_solve_ms"]
    return list(result.values())


def layout_times(path):
    result = {}
    for where, row in read_rows(path, STEP_COLUMNS, allow_empty=True):
        if row["family"] != "dense_fp32" or row["layout"] != "col":
            continue
        key = tuple(numeric(row, f, where, integer=True, positive=True) for f in ("n", "replicas"))
        if key in result:
            raise DataError(f"{where}: duplicate F08 dense_fp32 col row {key}")
        result[key] = 1000 * numeric(row, "t_step_ms", where, positive=True)
    return result


def summarize_steps(path, layout):
    result = []
    for (instance, n, replicas), entries in sorted(groups(path, scaling=True).items()):
        med, q1, q3 = quartiles([row["t_step_us"] for _, row in entries])
        f08 = layout.get((n, replicas))
        result.append(dict(instance=instance, n=n, replicas=replicas, reps=len(entries),
                           t_step_us=med, t_step_q1_us=q1, t_step_q3_us=q3,
                           gops=2 * n * n * replicas / (1000 * med),
                           f08_t_step_us=f08 if f08 is not None else "",
                           ratio_g1_f08=med / f08 if f08 is not None else ""))
    return result


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plots(out, steps, layout):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    series = defaultdict(list)
    for row in steps:
        series[(row["instance"], row["n"])].append((row["replicas"], row["t_step_us"]))
    for n in sorted({row["n"] for row in steps}):
        points = sorted((r, t) for (size, r), t in layout.items() if size == n)
        if points:
            series[("F08 dense_fp32 col", n)] = points
    for per_replica, filename in ((False, "steps_vs_r.png"), (True, "per_replica_vs_r.png")):
        fig, ax = plt.subplots()
        for (name, n), points in series.items():
            x, y = zip(*sorted(points))
            ax.loglog(x, [t / r if per_replica else t for r, t in zip(x, y)],
                      marker="o", label=f"{name} (N={n})")
        ax.set_xlabel("Replicas R")
        ax.set_ylabel("Step time per replica (us)" if per_replica else "Step time (us)")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / filename, dpi=150)
        plt.close(fig)


def analysis_lines(runs, steps):
    lines = []
    for row in runs:
        if row["variant"] == "g1":
            lines.append(f"{row['instance']} R={row['replicas']} M={row['steps']}: "
                         f"speedup_run={row['speedup_run']:.6g} "
                         f"speedup_solve={row['speedup_solve']:.6g}")
    by_instance = defaultdict(dict)
    for row in steps:
        by_instance[(row["instance"], row["n"])][row["replicas"]] = row
    for (name, n), by_r in by_instance.items():
        parts = []
        for r in (1, 64, 2048):
            row = by_r.get(r)
            if row is None:
                parts.append(f"R={r}: n/a")
            else:
                ratio = row["ratio_g1_f08"]
                text = f"{ratio:.6g}" if ratio != "" else "n/a"
                parts.append(f"R={r}: {row['t_step_us']:.6g} us ratio={text}")
        lines.append(f"{name} N={n}: " + "; ".join(parts))
    # The specified campaign has four lines; combine additional groups without dropping data.
    if len(lines) > 12:
        lines = lines[:11] + ["; ".join(lines[11:])]
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    analyze = sub.add_parser("analyze")
    for flag in ("runs", "steps", "layout", "out"):
        analyze.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    try:
        runs = summarize_runs(args.runs)
        layout = layout_times(args.layout)
        steps = summarize_steps(args.steps, layout)
        (args.out / "plots").mkdir(parents=True, exist_ok=True)
        plots(args.out / "plots", steps, layout)
        write_csv(args.out / "g1_vs_c1_summary.csv", RUN_COLUMNS, runs)
        write_csv(args.out / "g1_steps_summary.csv", SCALING_COLUMNS, steps)
        (args.out / "analysis.txt").write_text("\n".join(analysis_lines(runs, steps)) + "\n",
                                               encoding="utf-8")
    except (DataError, OSError, ImportError) as exc:
        print(f"sbmc_g1: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
