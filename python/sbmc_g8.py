#!/usr/bin/env python3
"""Compare SA streams by global replica index and summarize F20 at the E2 targets.

T_batch is the median run time, with inclusive quartiles. Transform the Wilson endpoints
in reverse order for the TTS interval. Undefined TTS values and ratios use empty CSV fields.
"""

import argparse
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sbmc_campaign as sc  # noqa: E402
import sbmc_e2  # noqa: E402
import sbmc_tts as st  # noqa: E402

SERIES = ("c2_r1024", "g8_r1024", "g8_r8192")
TARGETS = {"G23": 13344, "G58": 19294, "G60": 14190, "G77": 9940, "K2000": 33337}
COLUMNS = ("instance series n replicas steps repetitions t_batch_ms iqr_ms proposals_s "
           "level_permille target successes p_s p_s_lo p_s_hi tts99_ms tts99_lo_ms "
           "tts99_hi_ms c2_over_g8").split()


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def files(directory):
    paths = {p.name.removesuffix("_replicas.csv"): p
             for p in directory.glob("*_replicas.csv")}
    require(paths, f"{directory}: no replica files")
    return paths


def replicas(path, name, limit):
    _, rows = st.read_csv(path, [st.REPLICA_COLUMNS], "replica schema 1")
    data = {}
    config = None
    for line, row in rows:
        size, steps, seed, rep, index, best, step, final = (
            int(row[key]) for key in ("replicas", "steps", "seed", "rep", "replica",
                                      "best_cut", "best_step", "final_cut"))
        key = (size, steps, seed, row["variant"])
        require(row["instance"] == name and row["schema_version"] == "1"
                and row["algo"] == "sa" and row["variant"] in ("c2", "g8")
                and config in (None, key) and size > 0 and steps > 0 and seed >= 0
                and 0 <= step <= steps and rep >= 0 and rep * size <= index < (rep + 1) * size
                and index not in data, f"{path}:{line}: inconsistent replica")
        config = key
        data[index] = (best, step, final)
    require(data and max(data) + 1 == len(data) and len(data) % config[0] == 0,
            f"{path}: empty or incomplete batches")
    if limit is not None:
        data = {i: x for i, x in data.items() if i < limit * config[0]}
    return data, config


def eq(args):
    a, b = files(args.a), files(args.b)
    common = sorted(a.keys() & b.keys())
    require(common, "no common instance")
    failed = False
    for name in common:
        left, lc = replicas(a[name], name, args.first_reps)
        right, rc = replicas(b[name], name, args.first_reps)
        require(lc[1:3] == rc[1:3], f"{name}: different sweep counts or seeds")
        # sbmc_run already writes the global index k * R + j, including across unequal R.
        count = min(len(left), len(right))
        errors = sum(left[i] != right[i] for i in range(count))
        print(f"EQ {name} {args.a.name} {args.b.name} rows={count} mismatches={errors} "
              f"{'FAIL' if errors else 'PASS'}")
        failed |= bool(errors)
    return int(failed)


def measure(path, name, series):
    data, (size, steps, _, variant) = replicas(path, name, None)
    schema, rows = st.read_results(path.with_name(name + ".csv"))
    target = TARGETS[name]
    level = 1000 if name == "G23" else 995
    require(schema.version == 2 and len(rows) * size == len(data)
            and series == f"{variant}_r{size}", f"{path}: inconsistent series")
    st.join_replicas(path, rows)
    n = int(rows[0].values["n"])
    params = ("seed", "beta0", "beta1", "steps", "n")
    identity = tuple(rows[0].values[c] for c in params)
    for k, row in enumerate(rows):
        v = row.values
        require(v["schema_version"] == "2" and row.rep == k and row.first_replica == k * size
                and tuple(v[c] for c in params) == identity and n > 0 and row.target == target
                and math.isfinite(row.t_batch) and row.t_batch > 0,
                f"{path}: invalid results for repetition {k}")
        st.cross_check(row, target)
    times = [r.t_batch for r in rows]
    batch = statistics.median(times)
    q1, _, q3 = statistics.quantiles(times, method="inclusive") if len(times) > 1 else times * 3
    hits = sum(st.is_success(best, level, target) for best, _, _ in data.values())
    p = hits / len(data)
    lo, hi = st.wilson(hits, len(data))
    return identity, dict(
        instance=name, series=series, n=n, replicas=size, steps=steps,
        repetitions=len(rows), t_batch_ms=batch, iqr_ms=q3 - q1,
        proposals_s=1000 * n * size * steps / batch, level_permille=level,
        target=st.target_value(level, target), successes=hits, p_s=p, p_s_lo=lo,
        p_s_hi=hi, tts99_ms=st.tts(p, batch, size), tts99_lo_ms=st.tts(hi, batch, size),
        tts99_hi_ms=st.tts(lo, batch, size), c2_over_g8=None)


def plot(out, names, records):
    plt = sbmc_e2.pyplot()
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for offset, series in enumerate(SERIES, -1):
        times = [records[name, series]["tts99_ms"] for name in names]
        x = [i + 0.26 * offset for i in range(len(names))]
        ax.bar(x, [v if v is not None else math.nan for v in times], 0.24, label=series)
        for pos, value in zip(x, times):
            if value is None:
                ax.text(pos, 0.05, "N/A", transform=ax.get_xaxis_transform(), ha="center")
    if not any(r["tts99_ms"] for r in records.values()):
        ax.set_ylim(1, 10)
    ax.set_yscale("log")
    ax.set_xticks(range(len(names)), names)
    ax.set_ylabel("TTS99 (ms, log scale)")
    ax.set_title("Simulated annealing at E2 targets")
    ax.legend()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "tts_g8.png", dpi=150)
    plt.close(fig)


def summary(args):
    paths = {s: files(args.runs / s) for s in SERIES}
    names = [name for name in TARGETS if name in paths[SERIES[0]]]
    require(all(set(names) == set(p) for p in paths.values()), "inconsistent instance sets")
    records = {}
    for name in names:
        configuration = None
        for series in SERIES:
            identity, row = measure(paths[series][name], name, series)
            require(configuration in (None, identity), f"{name}: inconsistent SA parameters")
            configuration = identity
            records[name, series] = row
            base = records[name, SERIES[0]]
            t = row["tts99_ms"]
            if series != SERIES[0] and t and base["tts99_ms"]:
                row["c2_over_g8"] = base["tts99_ms"] / t
            print(f"SUMMARY {name} {series} T_batch_ms={row['t_batch_ms']:.3f} "
                  f"P_s={row['p_s']:.7g} TTS99_ms={st.number(t) or 'NA'}")
    sc.write_csv(args.out / "g8_summary.csv", COLUMNS,
                 ([row[c] for c in COLUMNS] for row in records.values()))
    plot(args.out / "plots", names, records)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(required=True)
    compare = sub.add_parser("eq", allow_abbrev=False)
    compare.add_argument("--a", required=True, type=Path)
    compare.add_argument("--b", required=True, type=Path)
    compare.add_argument("--first-reps", type=int)
    compare.set_defaults(command=eq)
    report = sub.add_parser("summary", allow_abbrev=False)
    report.add_argument("--runs", required=True, type=Path)
    report.add_argument("--out", required=True, type=Path)
    report.set_defaults(command=summary)
    args = parser.parse_args()
    if args.command == eq and args.first_reps is not None and args.first_reps < 1:
        parser.error("--first-reps must be positive")
    try:
        return args.command(args)
    except (sc.DataError, st.DataError, OSError, ValueError, OverflowError) as error:
        print(f"sbmc_g8: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
