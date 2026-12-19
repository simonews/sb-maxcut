#!/usr/bin/env python3
"""Compare C1 and C4 by global replica index or summarize paired schema-2 runs.

Speedup is median(C1) / median(C4) at equal thread count and workload. Gop/s counts
2 n^2 R M effective operations, excluding the extra final evaluation from the numerator.
"""

import argparse
import csv
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sbmc_tts as st  # noqa: E402

COLUMNS = ("instance variant threads n replicas steps repetitions t_run_ms iqr_ms "
           "ms_per_step gops speedup_c1_over_c4").split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def replicas(path, variant):
    _, rows = st.read_csv(path, [st.REPLICA_COLUMNS], "replica schema 1")
    config, data = None, {}
    for line, row in rows:
        size, steps, seed, rep, index, best, step, final = (
            int(row[k]) for k in ("replicas", "steps", "seed", "rep", "replica",
                                  "best_cut", "best_step", "final_cut"))
        key = (row["instance"], size, steps, seed)
        require(row["schema_version"] == "1" and row["algo"] == "dsb" and row["instance"]
                and row["variant"] == variant and config in (None, key) and size > 0
                and steps > 0 and seed >= 0 and rep >= 0 and 0 <= step <= steps
                and rep * size <= index < (rep + 1) * size and index not in data,
                f"{path}:{line}: inconsistent {variant} replica")
        config = key
        data[index] = (best, step, final)
    require(data and max(data) + 1 == len(data) and len(data) % config[1] == 0,
            f"{path}: empty or incomplete batches")
    return config, data


def eq(args):
    config, a = replicas(args.a, "c1")
    other, b = replicas(args.b, "c4")
    require(config == other and a.keys() == b.keys(), "different runs or replica indices")
    errors = [i for i in sorted(a) if a[i] != b[i]]
    detail = f" first={errors[0]} c1={a[errors[0]]} c4={b[errors[0]]}" if errors else ""
    print(f"EQ {config[0]} c1 c4 rows={len(a)} mismatches={len(errors)}{detail} "
          f"{'FAIL' if errors else 'PASS'}")
    return int(bool(errors))


def series(directory):
    groups, configs = {}, {}
    for path in sorted(directory.rglob("*.csv")):
        if path.name.endswith("_replicas.csv"):
            continue
        _, rows = st.read_csv(path, [st.RESULTS_COLUMNS_2], "results schema 2")
        require(rows, f"{path}: no runs")
        for line, row in rows:
            name, variant = row["instance"], row["variant"]
            threads, n, r, m, rep, first, seed = (
                int(row[k]) for k in ("threads", "n", "replicas", "steps", "rep",
                                      "first_replica", "seed"))
            ms = float(row["t_run_ms"])
            require(row["schema_version"] == "2" and row["algo"] == "dsb" and name
                    and variant in ("c1", "c4") and min(threads, n, r, m) > 0
                    and rep >= 0 and first == rep * r and seed >= 0
                    and math.isfinite(ms) and ms > 0, f"{path}:{line}: invalid dSB run")
            key = (name, threads)
            config = (n, r, m, seed, row["dt"], row["a0"], row["c0"], row["nnz"])
            require(configs.setdefault(key, config) == config,
                    f"{path}:{line}: mixed parameters for {key}")
            samples = groups.setdefault(key, {"c1": {}, "c4": {}})[variant]
            require(rep not in samples, f"{path}:{line}: duplicate repetition {rep}")
            samples[rep] = ms
    require(groups, f"{directory}: no results")
    for name, threads in sorted(groups, key=lambda k: (configs[k][0], *k)):
        pair = groups[name, threads]
        n, r, m = configs[name, threads][:3]
        require(pair["c1"].keys() == pair["c4"].keys() == set(range(len(pair["c1"]))),
                f"{name}, threads={threads}: missing runs or unpaired repetitions")
        median = {v: statistics.median(values.values()) for v, values in pair.items()}
        speedup = median["c1"] / median["c4"]
        for v, samples in pair.items():
            ms = median[v]
            times = list(samples.values())
            q1, _, q3 = statistics.quantiles(times, method="inclusive") if len(times) > 1 \
                else times * 3
            yield dict(instance=name, variant=v, threads=threads, n=n, replicas=r, steps=m,
                       repetitions=len(times), t_run_ms=ms, iqr_ms=q3-q1, ms_per_step=ms/m,
                       gops=2*n*n*r*m/(ms*1e6), speedup_c1_over_c4=speedup)


def plot(path, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(dict.fromkeys(x["instance"] for x in rows))
    threads = sorted({x["threads"] for x in rows})
    fig, ax = plt.subplots(figsize=(max(7, len(names) * 1.65), 4.5), layout="constrained")
    width = 0.8 / len(threads)
    for k, t in enumerate(threads):
        selected = [x for x in rows if x["threads"] == t and x["variant"] == "c4"]
        pos = [names.index(x["instance"]) + (k - (len(threads) - 1) / 2) * width
               for x in selected]
        bars = ax.bar(pos, [x["speedup_c1_over_c4"] for x in selected], width,
                      label=f"{t} thread" + ("s" if t != 1 else ""))
        ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.axhline(1, color="#333333", linestyle="--", linewidth=1)
    ax.set_xticks(range(len(names)), names)
    ax.set_ylabel("Speedup (median C1 time / median C4 time)")
    ax.set_title("Dense dSB on CPU")
    ax.margins(y=0.2)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def summary(args):
    rows = list(series(args.runs))
    plots = args.out / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    plot(plots / "c4_speedup.png", rows)
    with (args.out / "c4_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for x in rows:
        print("MEASURE {instance} {variant} threads={threads} R={replicas} M={steps} "
              "ms/step={ms_per_step:.4f} Gop/s={gops:.2f} speedup={speedup_c1_over_c4:.3f}"
              .format(**x))
    print(f"SUMMARY: INFO rows={len(rows)} output={args.out}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    compare = commands.add_parser("eq", help="compare C1 (--a) with C4 (--b)")
    compare.add_argument("--a", type=Path, required=True)
    compare.add_argument("--b", type=Path, required=True)
    compare.set_defaults(action=eq)
    report = commands.add_parser("summary")
    report.add_argument("--runs", type=Path, required=True)
    report.add_argument("--out", type=Path, required=True)
    report.set_defaults(action=summary)
    args = parser.parse_args()
    try:
        return args.action(args)
    except (OSError, ValueError, ImportError, csv.Error, st.DataError) as error:
        print(f"sbmc_c4: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
