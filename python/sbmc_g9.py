"""Compare G2, one-bit G4 and automatic or forced G9 on matched dSB batches.

Schema 2 stores times. Put sbmc_run stderr next to each CSV as <stem>.log.
The last N reports correspond to the N measured calls after warm-up. G9 reports
one candidate when forced. For pre-joined tables the extra columns are algorithm,
tuning_ms and optionally candidates. Without candidates use a named tile in the
filename to mark a forced run. Keep automatic choices together across repetitions.
"""

import argparse
import csv
import math
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sbmc_micro as micro  # noqa: E402
import sbmc_tts as st  # noqa: E402
from sbmc_c4 import replicas, require  # noqa: E402

TILES = ("k128_64x32", "k128_128x64", "k256_64x32", "k256_128x64")
REPORT = re.compile(r"sbmc_run: (g[249]) call=(\d+) replicas=(\d+) (?:product=(\S+) )?"
                    r"candidates=(\d+) chosen=(\d+) tuning_ms=(\S+) algorithm=(.+)")
COLUMNS = ("instance n replicas steps dt variant algorithm repetitions t_run_ms iqr_ms "
           "ms_per_step tops speedup_g9_over_g4 speedup_g9_over_g2 tuning_ms "
           "roof_tops roof_fraction").split()


def eq(args):
    require(len(args.files) >= 2, "at least two replica files are required")
    base = None
    errors = set()
    first = ""
    for path in args.files:
        _, rows = st.read_csv(path, [st.REPLICA_COLUMNS], "replica schema 1")
        require(rows and rows[0][1]["variant"] in ("g2", "g4", "g9"), f"{path}: bad variant")
        key, data = replicas(path, rows[0][1]["variant"])
        if base is None:
            base, reference = key, data
        require(key == base and data.keys() == reference.keys(), f"{path}: mismatched batches")
        for i in sorted(data):
            if reference[i] != data[i]:
                errors.add(i)
                if not first:
                    first = f" first={i} file={path.name} {reference[i]}!={data[i]}"
    print(f"EQ {base[0]} files={len(args.files)} rows={len(reference)} "
          f"mismatches={len(errors)}{first} {'FAIL' if errors else 'PASS'}")
    return int(bool(errors))


def reports(path):
    headers = [st.RESULTS_COLUMNS_2 + extra for extra in
               ([], ["algorithm", "tuning_ms"], ["algorithm", "tuning_ms", "candidates"])]
    joined, rows = st.read_csv(path, headers, "results schema 2")
    require(rows, f"{path}: empty file")
    log = path.with_suffix(".log")
    if not joined and log.exists():
        calls = [m.groups() for line in log.read_text(encoding="utf-8").splitlines()
                 if (m := REPORT.fullmatch(line))]
        require(len(calls) >= len(rows) and
                all(int(c[1]) == i for i, c in enumerate(calls, 1)), f"{log}: missing calls")
        for (_, row), call in zip(rows, calls[-len(rows):]):
            v, _, r, product, count, chosen, tuning, algorithm = call
            require((v, r) == (row["variant"], row["replicas"]) and
                    product == {"g2": None, "g4": "popc_b1", "g9": "bmma_b1"}[v],
                    f"{log}: unexpected product or run")
            if v == "g9":
                require(int(chosen) in range(4) and TILES[int(chosen)] == algorithm,
                        f"{log}: unexpected BMMA configuration")
            row.update(algorithm=algorithm, tuning_ms=tuning, candidates=count)
    for line, row in rows:
        v = row["variant"]
        algorithm = row.get("algorithm", "")
        tune = float(row["tuning_ms"]) if row.get("tuning_ms") else None
        require(tune is None or (math.isfinite(tune) and tune >= 0),
                f"{path}:{line}: invalid tuning time")
        if v == "g9":
            forced = next((name for name in TILES if name in path.stem), None)
            count = int(row.get("candidates", 1 if forced else 4))
            require(algorithm in TILES and count in (1, 2, 4) and tune is not None and
                    (not forced or (count == 1 and forced == algorithm)),
                    f"{path}:{line}: missing or inconsistent G9 report")
            if count == 1:
                v += "_" + algorithm
        yield line, row, v, algorithm, tune


def roofs(path):
    if path is None:
        return {}
    _, rows = st.read_csv(path, [micro.MICRO_COLUMNS], "micro schema 1")
    points = {}
    for line, row in rows:
        kernel = row["kernel"]
        if row["bench"] != "compute" or kernel not in ("bmma", "bmma256"):
            continue
        if kernel == "bmma256" and row["check"] == "SKIP":
            continue
        rate = float(row["gops"]) / 1000
        require(row["schema_version"] == "1" and row["check"] == "PASS" and
                math.isfinite(rate) and rate > 0, f"{path}:{line}: invalid BMMA roof")
        points.setdefault(kernel, []).append(rate)
    require("bmma" in points, f"{path}: no BMMA roof")
    return {k: statistics.median(v) for k, v in points.items()}


def series(directory, limits):
    groups, configs = {}, {}
    for path in sorted(directory.rglob("*.csv")):
        if path.name.endswith("_replicas.csv"):
            continue
        for line, row, v, algorithm, tune in reports(path):
            name = row["instance"]
            n, r, m, rep, start, seed = (int(row[k]) for k in
                                         ("n", "replicas", "steps", "rep", "first_replica", "seed"))
            ms = float(row["t_run_ms"])
            require(row["schema_version"] == "2" and row["algo"] == "dsb" and name
                    and row["variant"] in ("g2", "g4", "g9") and min(n, r, m) > 0 and rep >= 0
                    and start == rep*r and seed >= 0 and math.isfinite(ms) and ms > 0,
                    f"{path}:{line}: invalid run")
            key = name, r
            params = n, m, seed, row["dt"], row["a0"], row["c0"], row["nnz"]
            require(configs.setdefault(key, params) == params, f"{path}:{line}: mixed parameters")
            batch = groups.setdefault(key, {}).setdefault(v, {})
            require(rep not in batch, f"{path}:{line}: duplicate repetition")
            batch[rep] = ms, algorithm, tune
    require(groups, f"{directory}: no runs")
    for key in sorted(groups, key=lambda x: (configs[x][0], *x)):
        name, r = key
        n, m = configs[key][:2]
        group = groups[key]
        require("g4" in group and "g9" in group and ("g2" in group or n > 32768),
                f"{key}: incomplete comparison")
        indices = set(range(len(group["g4"])))
        require(all(batch.keys() == indices for batch in group.values()), f"{key}: unpaired runs")
        med = {v: statistics.median(x[0] for x in batch.values()) for v, batch in group.items()}
        for v, batch in sorted(group.items()):
            data = [batch[k] for k in sorted(batch)]
            times, choices, tuning = zip(*data)
            q1, _, q3 = statistics.quantiles(times, method="inclusive") if len(times) > 1 \
                else times * 3
            ms = med[v]
            tops = 2*n*n*r*m / (ms*1e9)
            denominator = ms if v.startswith("g9") else med["g9"]
            roof = fraction = ""
            if limits and v.startswith("g9"):
                # Match the roof to the form of the median run, averaging the two
                # middle roof times in the even case. Preserve all choices in order.
                ordered = sorted(data, key=lambda x: x[0])
                middle = ordered[(len(data)-1)//2:len(data)//2+1]
                keys = ["bmma256" if x[1].startswith("k256") else "bmma" for x in middle]
                require(all(k in limits for k in keys), f"{key}: unavailable roof for {v}")
                roof = statistics.harmonic_mean(limits[k] for k in keys)
                fraction = tops / roof
            yield dict(instance=name, n=n, replicas=r, steps=m, dt=configs[key][3], variant=v,
                       algorithm=choices[0] if len(set(choices)) == 1 else "|".join(choices),
                       repetitions=len(data), t_run_ms=ms, iqr_ms=q3-q1, ms_per_step=ms/m,
                       tops=tops, speedup_g9_over_g4=med["g4"]/denominator,
                       speedup_g9_over_g2=med["g2"]/denominator if "g2" in med else "",
                       tuning_ms=statistics.median(tuning) if None not in tuning else "",
                       roof_tops=roof, roof_fraction=fraction)


def plot(path, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(dict.fromkeys((x["instance"], x["replicas"]) for x in rows))
    variants = sorted({x["variant"] for x in rows if x["variant"].startswith("g9")})
    fig, axes = plt.subplots(2, 1, figsize=(max(8, len(labels)*1.6), 7), layout="constrained")
    width = 0.85 / len(variants)
    for ax, ref in zip(axes, ("g4", "g2")):
        for i, v in enumerate(variants):
            points = [x for x in rows if x["variant"] == v and x[f"speedup_g9_over_{ref}"]]
            pos = [labels.index((x["instance"], x["replicas"])) +
                   (i-(len(variants)-1)/2)*width for x in points]
            ax.bar(pos, [x[f"speedup_g9_over_{ref}"] for x in points], width,
                   label="auto" if v == "g9" else v[3:])
        ax.axhline(1, color="#333333", linestyle="--", linewidth=1)
        ax.set_xticks(range(len(labels)), [f"{s}\nR={r}" for s, r in labels])
        ax.set_ylabel(f"Speedup over {ref.upper()}")
    axes[0].legend(ncol=len(variants), loc="lower center", bbox_to_anchor=(0.5, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def summary(args):
    rows = list(series(args.runs, roofs(args.roofs)))
    plots = args.out / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    plot(plots / "g9_speedup.png", rows)
    with (args.out / "g9_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for x in rows:
        g2 = x["speedup_g9_over_g2"]
        label = f"{g2:.3f}" if g2 else "NA"
        print("MEASURE {instance} R={replicas} {variant} M={steps} ms/step={ms_per_step:.4f} "
              "Top/s={tops:.3f} g9/g4={speedup_g9_over_g4:.3f} ".format(**x)
              + f"g9/g2={label} algorithm={x['algorithm']}")
    print(f"SUMMARY: INFO rows={len(rows)} output={args.out}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    compare = commands.add_parser("eq")
    compare.add_argument("--files", type=Path, nargs="+", required=True)
    compare.set_defaults(action=eq)
    report = commands.add_parser("summary")
    report.add_argument("--runs", type=Path, required=True)
    report.add_argument("--out", type=Path, required=True)
    report.add_argument("--roofs", type=Path)
    report.set_defaults(action=summary)
    args = parser.parse_args()
    try:
        return args.action(args)
    except (OSError, ValueError, ImportError, csv.Error, st.DataError) as error:
        print(f"sbmc_g9: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
