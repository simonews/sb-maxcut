#!/usr/bin/env python3
"""E10: compare the steady-state cost of a step with and without a full CUDA Graph.

python3 python/sbmc_e10.py analyze [--root R]
Input: results/f18/e10/e10.csv. Write e10_summary.csv and plots/e10_<variant>.{pdf,png}.
Times are in ms. Speedup excludes graph preparation, which is reported separately.
e10.csv (written by scripts/laptop/f18r3.sh): one row per instance, variant (g2, g4, g5 with dSB,
g6-fp16 with bSB and eval_every 0), replicas (1, 16, 64, 256, 1024) and graph (0, 1), with the
median ms per step over 5 repetitions of 2000 steps (t_run_ms / steps), its IQR, the graph nodes
and the median graph_ms (capture and instantiation) of the measured calls, and the best cuts.
e10_summary.csv: off_ms, on_ms, speedup = off_ms / on_ms, graph_ms and graph_ms_per_step =
graph_ms / steps. Lines on stdout: "E10 <instance> <variant> R=<r> off_ms=<x> on_ms=<x>
speedup=<x> graph_ms=<x>" for R 1 and 1024, then "E10_DONE".
Exit 0 on success, 1 for data errors, 2 for invalid arguments.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sbmc_campaign as sc  # noqa: E402
from sbmc_e2 import pyplot, save_figure  # noqa: E402

OUTPUT = Path("results/f18/e10")
INSTANCES = ("G1", "G11", "G14", "G43", "G22", "G48", "G55")
VARIANTS = ("g2", "g4", "g5", "g6-fp16")
REPLICAS = (1, 16, 64, 256, 1024)
STEPS = 2000
REPS = 5
KEYS = ["instance", "n", "nnz", "variant", "replicas"]
COLUMNS = KEYS + ["graph", "ms_per_step", "iqr", "graph_nodes", "graph_ms", "best_cut"]
SUMMARY = KEYS + ["off_ms", "on_ms", "speedup", "graph_nodes", "graph_ms", "graph_ms_per_step"]


def positive(value, *, zero=False):
    x = float(value)
    if not math.isfinite(x) or x < 0 or (not zero and x == 0):
        raise ValueError(f"invalid time: {value}")
    return x


def aggregate(rows, reports):
    """Five measured schema-2 rows and, for graph runs, five (nodes, ms) pairs."""
    if len(rows) != REPS or (reports and len(reports) != REPS):
        raise ValueError("expected five repetitions")
    if any(int(r["steps"]) != STEPS or int(r["rep"]) != k for k, r in enumerate(rows)):
        raise ValueError("unexpected step count or repetition order")
    times = [positive(r["t_run_ms"]) / STEPS for r in rows]
    q1, _, q3 = statistics.quantiles(times, method="inclusive")
    nodes, cost = 0, 0.0
    if reports:
        if any(n < 2 * STEPS for n, _ in reports):
            raise ValueError("too few graph nodes")
        nodes = statistics.median(n for n, _ in reports)
        cost = statistics.median(positive(t) for _, t in reports)
    cuts = [int(r["best_cut"]) for r in rows]
    return [rows[0][key] for key in KEYS] + [
        int(bool(reports)), statistics.median(times), q3 - q1, nodes, cost, json.dumps(cuts)]


def differences(off, on):
    """Compare every repetition, including means even when the best cuts agree."""
    if len(off) != REPS or len(on) != REPS:
        raise ValueError("incomplete pair")
    return [(k, key, a[key], b[key]) for k, (a, b) in enumerate(zip(off, on))
            for key in ("best_cut", "mean_cut") if a[key] != b[key]]


def summarize(rows):
    """Pair by identity, independent of file order. Do not mix different graph sizes."""
    pairs, shapes = {}, {}
    for row in rows:
        instance, variant = row["instance"], row["variant"]
        r, flag = int(row["replicas"]), int(row["graph"])
        key = instance, variant, r
        shape = int(row["n"]), int(row["nnz"])
        if (instance not in INSTANCES or variant not in VARIANTS or r not in REPLICAS
                or min(shape) <= 0 or shapes.setdefault(instance, shape) != shape):
            raise ValueError(f"invalid configuration {key} {shape}")
        pair = pairs.setdefault(key, {})
        if flag not in (0, 1) or flag in pair:
            raise ValueError(f"invalid or duplicate graph flag for {key}")
        nodes = int(row["graph_nodes"])
        cost = positive(row["graph_ms"], zero=True)
        if (flag and (nodes < 2 * STEPS or not cost)) or (not flag and (nodes or cost)):
            raise ValueError(f"invalid graph metadata for {key}")
        positive(row["iqr"], zero=True)
        cuts = json.loads(row["best_cut"])
        if (not isinstance(cuts, list) or len(cuts) != REPS
                or any(type(cut) is not int for cut in cuts)):
            raise ValueError(f"invalid best_cut list for {key}")
        pair[flag] = positive(row["ms_per_step"]), nodes, cost, cuts
    if not pairs:
        raise ValueError("no measurements")
    result = []
    for key, pair in pairs.items():
        if len(pair) != 2:
            raise ValueError(f"incomplete pair {key}")
        off, _, _, before = pair[0]
        on, nodes, cost, after = pair[1]
        if before != after:
            raise ValueError(f"different best cuts for {key}")
        name, variant, r = key
        values = [name, *shapes[name], variant, r, off, on, off / on, nodes, cost, cost / STEPS]
        result.append(dict(zip(SUMMARY, values)))
    return sorted(result, key=lambda x: (VARIANTS.index(x["variant"]),
                                         INSTANCES.index(x["instance"]), x["replicas"]))


def plot(rows, folder):
    plt = pyplot()
    for variant in VARIANTS:
        group = [x for x in rows if x["variant"] == variant]
        if not group:
            continue
        fig, ax = plt.subplots(figsize=(8.6, 5.2), layout="constrained")
        for i, name in enumerate(INSTANCES):
            series = [x for x in group if x["instance"] == name]
            if not series:
                continue
            replicas = [x["replicas"] for x in series]
            color = f"C{i}"
            ax.plot(replicas, [x["off_ms"] for x in series], "o-", color=color, ms=4,
                    label=f"{name}  (n={series[0]['n']})")
            ax.plot(replicas, [x["on_ms"] for x in series], "s--", color=color, ms=4,
                    markerfacecolor="white")
        ax.plot([], [], "o-", color="0.2", label="Direct")
        ax.plot([], [], "s--", color="0.2", markerfacecolor="white", label="CUDA Graph")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(REPLICAS, labels=[str(r) for r in REPLICAS])
        ax.set(xlabel="Replicas", ylabel="Median time per step (ms)",
               title=f"E10   |   {variant}   |   {STEPS} steps, excluding preparation")
        ax.grid(True, which="major", alpha=0.25)
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
        save_figure(fig, folder / f"e10_{variant}")


def analyze(root):
    folder = root / OUTPUT
    with (folder / "e10.csv").open(newline="", encoding="utf-8") as src:
        reader = csv.DictReader(src)
        if reader.fieldnames != COLUMNS:
            raise ValueError("unexpected e10.csv header")
        rows = summarize(reader)
    sc.write_csv(folder / "e10_summary.csv", SUMMARY, ([x[k] for k in SUMMARY] for x in rows))
    plot(rows, folder / "plots")
    for x in rows:
        if x["replicas"] in (1, 1024):
            print("E10 {instance} {variant} R={replicas} off_ms={off_ms:.7g} "
                  "on_ms={on_ms:.7g} speedup={speedup:.5g} graph_ms={graph_ms:.7g}".format(**x))
    print("E10_DONE")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="sbmc_e10", description=__doc__)
    command = parser.add_subparsers(required=True).add_parser("analyze")
    command.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    try:
        analyze(args.root.resolve())
    except (sc.DataError, OSError, csv.Error, KeyError, TypeError, ValueError) as error:
        print(f"sbmc_e10: {error}", file=sys.stderr)
        return sc.EXIT_DATA
    return 0


if __name__ == "__main__":
    sys.exit(main())
