"""Analyze the phase 15 crossover and time to solution of sparse G5 against dense G2.

  python/sbmc_g5.py e7 --steps e7_steps.csv --real real_steps.csv --skipped e7_skipped.csv
                      --algorithms algorithms.txt --micro micro.csv --ncu ncu_raw.csv --out DIR
  python/sbmc_g5.py tts --g5 G5.toml --g2 G2.toml --e2 results/f11/e2 --out DIR
                       [--bootstrap 1000] [--seed 1]

The E7 inputs are schema 2 dSB runs of 20 steps with three measured repetitions per
invocation. The algorithm log includes the warm-up with call=1. The crossover is the
first crossing of G5/G2 above 1, interpolated in log probability and log time ratio.
Density is the empirical fraction of undirected edges; P is the generator probability.
Traffic per step includes 27 N_pad R bytes of solver state. The coupling terms are
N_pad^2 for G2 and 4 (N_pad + 1) + 10 edges for G5. Bandwidth and throughput use SI
GB/s and GOPS. The Nsight window ends at the second balance launch and starts just
after the first. Its optional edges column supplies the exact count for a profiled
density skipped by the timing campaign.

E7 writes g5_steps_summary.csv, g5_threshold.csv, g5_real.csv, g5_ncu.csv, analysis.txt
and four PNGs. TTS reads the complete campaigns relative to the repository root and
uses E2's instances, selections and summary to compare the same target at all three
levels. It writes g5_tts.csv and plots/tts_g5.png. Wilson bounds on P_s are transformed
to TTS99 using median batch time; SA/G5 uses the conservative ratio interval. The
bootstrap also resamples the measured batches. Undefined TTS and ratios use 'none'.
F15-R2b: E2 chose each method's configuration at one level (dsb_level, sa_level). A row
compares like with like only at dsb_level, against the best SA configuration of E2 at that
level (sa_best_*, ratio_sa_best_g5; the minimum TTS99 over the SA grid, earliest row on
ties). The columns *_sa keep the SA configuration chosen in E2 at every level. The plot
shows each instance at its dsb_level: G2, G5 and the best SA.

Checks cover schemas, series and instance names, complete groups, algorithm calls,
skips, ceilings, profiling windows, campaign identity and E2 references. Invalid
data exits 1 with a diagnostic; invalid command-line arguments exit 2.
"""

import argparse
import csv
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sbmc_campaign as sc  # noqa: E402
import sbmc_e2 as e2  # noqa: E402
import sbmc_micro as micro  # noqa: E402
import sbmc_tts as tts_stats  # noqa: E402
from sbmc_e3 import ratio_interval  # noqa: E402
from sbmc_g1 import DataError, numeric, quartiles, read_rows, write_csv  # noqa: E402
from sbmc_g3 import (BASE_UNITS, NCU_METRICS, UNITS, aggregate, base_name,  # noqa: E402
                     step_window)

STEPS = 20
REPEATS = 3
DENSE = re.compile(r"dense_n([1-9][0-9]*)_s1")
SPARSE = re.compile(r"sparse_n([1-9][0-9]*)_p(0\.[0-9]+|1(?:\.0+)?)_s1")
SKIP_COLUMNS = ["n", "replicas", "density", "reason"]
REPORT = re.compile(
    r"(\S+) (\S+) R=(\d+) sbmc_run: (g[25]) call=(\d+) replicas=(\d+) "
    r"(?:product=(\S+) )?candidates=(\d+) chosen=(\d+) tuning_ms=(\d+(?:\.\d+)?) "
    r"algorithm=(\S.*)"
)
ROOF_NAMES = {"dram_read", "imma"}
NCU_L2 = "lts__t_sectors_op_read.sum"
NCU_KEYS = ("series", "instance", "replicas")
NCU_COLUMNS = ("ID", "Kernel Name", *(col for col, _ in NCU_METRICS.values()), NCU_L2)
NCU_ROLES = ("product", "update", "balance")
NCU_VALUES = ("time_us", "dram_read_bytes", "dram_write_bytes", "l2_read_bytes")
STEP_FIELDS = ("instance", "n", "series", "replicas", "P", "edges", "density", "t_step_ms",
               "q1", "q3", "reps", "algorithm", "model_bytes", "gbs", "gops",
               "dram_read_fraction", "imma_fraction")
THRESHOLD_FIELDS = ("n", "replicas", "t_g2_ms", "densities", "ratios", "threshold", "status",
                    "g2_spread")
REAL_FIELDS = ("instance", "n", "replicas", "edges", "density", "t_g5", "t_g2",
               "ratio", "faster", "algorithm")
NCU_FIELDS = (*NCU_KEYS, "n", "P", "edges", "density",
              *(f"{role}_{col}" for role in NCU_ROLES for col in NCU_VALUES),
              "l2_read_bytes", "model_bytes", "measured_over_model")
TTS_FIELDS = ("instance", "level_permille", "config_id", "steps", "target", "equal_cuts",
              "speedup", "repro", "p_s_e2", "sa_config_id", "tts99_e2_ms", "tts99_e2_lo_ms",
              "tts99_e2_hi_ms",
              *(f"{col}_{v}" for v in ("g5", "g2") for col in
                ("successes", "replicas_total", "p_s", "p_s_lo", "p_s_hi", "t_batch_ms",
                 "tts99_ms", "tts99_lo_ms", "tts99_hi_ms", "tts99_boot_lo_ms", "tts99_boot_hi_ms")),
              "p_s_sa", "tts99_ms_sa", "tts99_lo_ms_sa", "tts99_hi_ms_sa",
              "ratio_sa_g5", "ratio_sa_g5_lo", "ratio_sa_g5_hi",
              "dsb_level", "sa_level", "sa_best_config_id", "p_s_sa_best", "tts99_ms_sa_best",
              "tts99_lo_ms_sa_best", "tts99_hi_ms_sa_best", "ratio_sa_best_g5",
              "ratio_sa_best_g5_lo", "ratio_sa_best_g5_hi")


def model_bytes(series, n, replicas, edges):
    """Bytes per step, including the coupling representation and the common state."""
    padded = ((n + 127) // 128) * 128
    coupling = 4 * (padded + 1) + 10 * edges if series == "g5" else padded * padded
    return coupling + 27 * padded * replicas


def ratio_of_medians(g5_times, g2_times):
    """Both the stopping rule and the crossover use a ratio of independent medians."""
    return statistics.median(g5_times) / statistics.median(g2_times)


def threshold(points):
    """The threshold estimate and status for (positive nominal density, positive ratio) pairs."""
    points = sorted(points)
    if points[0][1] > 1:
        return None, "below_min"
    for (low, r_low), (high, r_high) in zip(points, points[1:]):
        if r_low <= 1 < r_high:
            weight = -math.log(r_low) / math.log(r_high / r_low)
            return math.exp(math.log(low) + weight * math.log(high / low)), "interpolated"
    return None, "above_max"


def probability(name, n):
    match = DENSE.fullmatch(name) or SPARSE.fullmatch(name)
    if match is None or int(match[1]) != n:
        raise DataError(f"invalid synthetic instance {name!r} for n={n}")
    p = float(match[2]) if match.re is SPARSE else 1.0
    if not 0 < p <= 1:
        raise DataError(f"invalid density of {name!r}")
    return p


def groups_of(path, prefix):
    """Timed repetitions keyed by (instance, n, series, replicas)."""
    groups = defaultdict(list)
    for where, row in read_rows(path, tts_stats.RESULTS_COLUMNS_2):
        if row["schema_version"] != "2" or row["algo"] != "dsb" or not row["instance"]:
            raise DataError(f"{where}: expected schema 2, dsb and a nonempty instance")
        name, tag, series = row["instance"], row["run_tag"], row["variant"]
        if tag not in (f"{prefix}_g5", f"{prefix}_g2"):
            raise DataError(f"{where}: unexpected run_tag {tag!r}")
        if tag != f"{prefix}_{series}":
            raise DataError(f"{where}: run_tag {tag!r} disagrees with variant {series!r}")
        n, r, steps = (numeric(row, key, where, integer=True, positive=True)
                       for key in ("n", "replicas", "steps"))
        if steps != STEPS or n < 2:
            raise DataError(f"{where}: expected steps={STEPS} and n >= 2")
        edges = numeric(row, "nnz", where, integer=True, nonnegative=True)
        if edges > n * (n - 1) // 2:
            raise DataError(f"{where}: nnz exceeds the undirected edge count of a complete graph")
        p = None
        if prefix == "e7":
            p = probability(name, n)
            if DENSE.fullmatch(name) and (series != "g2" or edges != n * (n - 1) // 2):
                raise DataError(f"{where}: expected G2 on a complete dense instance")
        ms = numeric(row, "t_run_ms", where, positive=True) / steps
        rep = numeric(row, "rep", where, integer=True, nonnegative=True)
        group = groups[(name, n, series, r)]
        if rep != len(group) % REPEATS:
            raise DataError(f"{where}: expected rep={len(group) % REPEATS}, found {rep}")
        group.append((ms, edges, p))
    edge_counts(groups)
    return groups


def edge_counts(groups):
    counts = {}
    for (name, n, _, _), points in groups.items():
        for _, edges, _ in points:
            if counts.setdefault(name, (n, edges)) != (n, edges):
                raise DataError(f"{name}: inconsistent n or edge counts")
    return counts


def times(group):
    return [point[0] for point in group]


def step_ratio(path, n, replicas, p):
    """The ratio of the two measured points read by the laptop stopping rule."""
    groups = groups_of(path, "e7")
    dense = groups[(f"dense_n{n}_s1", n, "g2", replicas)]
    sparse = groups[(f"sparse_n{n}_p{p}_s1", n, "g5", replicas)]
    if not dense or not sparse or any(len(g) % REPEATS for g in (dense, sparse)):
        raise DataError(f"missing or incomplete timing for n={n}, R={replicas}, P={p}")
    return ratio_of_medians(times(sparse), times(dense))


def read_reports(path, e7, real):
    expected = {(prefix + "_" + v, name, r): len(points)
                for prefix, groups in (("e7", e7), ("real", real))
                for (name, _, v, r), points in groups.items()}
    reports = defaultdict(list)
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        m = REPORT.fullmatch(line)
        if not m:
            raise DataError(f"{path}:{line_no}: malformed algorithm report")
        tag, name, r, v, call, replicas, product, count, chosen, _, alg = m.groups()
        key = (tag, name, int(r))
        if (key not in expected or not tag.endswith("_" + v) or r != replicas
                or int(call) != len(reports[key]) % (REPEATS + 1) + 1):
            raise DataError(f"{path}:{line_no}: unexpected algorithm group or call number")
        if v == "g5":
            if (product != "spmm_int8" or not 1 <= int(count) <= 3 or not 0 <= int(chosen) <= 2
                    or alg != f"ALG{int(chosen) + 1}"):
                raise DataError(f"{path}:{line_no}: inconsistent G5 algorithm report")
        elif product is not None or not 0 <= int(chosen) < int(count):
            raise DataError(f"{path}:{line_no}: inconsistent G2 algorithm report")
        reports[key].append(alg)
    result = {}
    for key, size in expected.items():
        group = reports[key]
        if size % REPEATS or len(group) != size // REPEATS * (REPEATS + 1):
            raise DataError(f"{path}: wrong number of algorithm reports for {key}")
        measured = {alg for k, alg in enumerate(group) if k % (REPEATS + 1)}
        result[key] = measured.pop() if len(measured) == 1 else "mixed"
    return result


def read_roofs(path):
    rows = micro.read_rows(path, micro.MICRO_COLUMNS, "micro schema 1")
    table = micro.ROOFS
    micro.ROOFS = [row for row in table if row[0] in ROOF_NAMES]
    try:
        roofs = {roof.name: roof.value for roof in micro.roofs_of(rows)}
    finally:
        micro.ROOFS = table
    for name in ROOF_NAMES:
        if not math.isfinite(roofs[name]) or roofs[name] <= 0:
            raise DataError(f"{path}: invalid roof {name}")
    return roofs


def step_summary(groups, prefix, reports, roofs):
    result = {}
    for key, points in sorted(groups.items()):
        name, n, v, r = key
        ms, q1, q3 = quartiles(times(points))
        _, edges, p = points[0]
        size = model_bytes(v, n, r, edges)
        gbs = size / (ms * 1e6)
        gops = 2 * (2 * edges if v == "g5" else n * n) * r / (ms * 1e6)
        result[key] = dict(instance=name, n=n, series=v, replicas=r, P=p, edges=edges,
                           density=edges / (n * (n - 1) / 2), t_step_ms=ms, q1=q1, q3=q3,
                           reps=len(points), algorithm=reports[(f"{prefix}_{v}", name, r)],
                           model_bytes=size, gbs=gbs, gops=gops,
                           dram_read_fraction=gbs / roofs["dram_read"],
                           imma_fraction=gops / roofs["imma"])
    return result


def read_skipped(path):
    skipped = set()
    for where, row in read_rows(path, SKIP_COLUMNS, allow_empty=True):
        n = numeric(row, "n", where, integer=True, positive=True)
        r = numeric(row, "replicas", where, integer=True, positive=True)
        p = numeric(row, "density", where, positive=True)
        key = n, r, p
        if key in skipped or p > 1 or row["reason"] != "stop_rule":
            raise DataError(f"{where}: invalid or repeated skip for {key}")
        skipped.add(key)
    return skipped


def crossovers(groups, skipped):
    pairs = defaultdict(dict)
    controls = defaultdict(list)
    for (name, n, series, r), group in groups.items():
        p = group[0][2]
        if series == "g2":
            controls[n, r].append(statistics.median(times(group)))
            pairs[n, r]
        elif p in pairs[n, r]:
            raise DataError(f"n={n} R={r}: duplicate G5 probability {p}")
        else:
            pairs[n, r][p] = group
    for n, r, p in skipped:
        if (n, r) not in pairs:
            raise DataError(f"skip without measured group n={n} R={r}")
        if p in pairs[n, r]:
            raise DataError(f"measured G5 row for skipped density {p} at n={n} R={r}")
    out = []
    for (n, r), samples in sorted(pairs.items()):
        dense_key = f"dense_n{n}_s1", n, "g2", r
        if dense_key not in groups:
            raise DataError(f"missing dense G2 for n={n} R={r}")
        if not samples:
            raise DataError(f"missing G5 point for n={n} R={r}")
        reference = times(groups[dense_key])
        points = [(p, ratio_of_medians(times(g), reference)) for p, g in sorted(samples.items())]
        estimate, status = threshold(points)
        spread = max(controls[n, r]) / min(controls[n, r])
        out.append(dict(n=n, replicas=r, t_g2_ms=statistics.median(reference),
                        densities=" ".join(str(p) for p, _ in points),
                        ratios=" ".join(str(ratio) for _, ratio in points),
                        threshold=estimate, status=status, g2_spread=spread))
    return out


def real_summary(steps):
    rows = []
    for name, n, r in sorted({(name, n, r) for name, n, _, r in steps}):
        g5 = steps.get((name, n, "g5", r))
        g2 = steps.get((name, n, "g2", r))
        if g5 is None or g2 is None:
            raise DataError(f"missing real counterpart for {name} R={r}")
        ratio = g5["t_step_ms"] / g2["t_step_ms"]
        rows.append(dict(instance=name, n=n, replicas=r, edges=g5["edges"],
                         density=g5["density"], t_g5=g5["t_step_ms"], t_g2=g2["t_step_ms"],
                         ratio=ratio, faster="g5" if ratio < 1 else "g2",
                         algorithm=g5["algorithm"]))
    return rows


def ncu_profiles(path):
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source, strict=True)
        header = next(reader, [])
        if len(set(header)) != len(header):
            raise DataError(f"{path}: repeated Nsight column")
        for column in (*NCU_KEYS, *NCU_COLUMNS):
            if column not in header:
                raise DataError(f"{path}: Nsight Compute raw page lacks column {column!r}")
        records = []
        for values in reader:
            if len(values) != len(header):
                raise DataError(f"{path}:{reader.line_num}: incorrect number of columns")
            records.append((f"{path}:{reader.line_num}", dict(zip(header, values))))
    units = records.pop(0)[1] if records and records[0][1]["ID"].strip() == "" else {}
    metrics = [*NCU_METRICS.values(), (NCU_L2, "sectors")]
    scale = {}
    for column, kind in metrics:
        unit = units.get(column, "").strip() or BASE_UNITS[kind]
        if unit not in UNITS[kind]:
            raise DataError(f"{path}: unknown unit {unit!r} for {column}")
        scale[column] = UNITS[kind][unit] * (32 if kind == "sectors" else 1)
    profiles = defaultdict(list)
    for where, row in records:
        r = numeric(row, "replicas", where, integer=True, positive=True)
        row["id"] = numeric(dict(row, ID=row["ID"].replace(",", "")), "ID", where,
                            integer=True, nonnegative=True)
        row["base"] = base_name(row["Kernel Name"])
        if not row["base"]:
            raise DataError(f"{where}: empty kernel name")
        profiles[row["series"], row["instance"], r].append((where, row))
    if not profiles:
        raise DataError(f"{path}: no profile launches")
    return profiles, scale


def profile_instance(series, name, entries, counts):
    dense = DENSE.fullmatch(name)
    sparse = SPARSE.fullmatch(name)
    if dense and series == "g2":
        n = int(dense[1])
    elif sparse and series == f"g5_p{sparse[2]}":
        n = int(sparse[1])
    else:
        raise DataError(f"inconsistent profile series {series!r} and instance {name!r}")
    p = probability(name, n)
    expected = counts.get(name)
    edges = set()
    for where, row in entries:
        if row.get("edges"):
            edges.add(numeric(row, "edges", where, integer=True, nonnegative=True))
    if expected is not None:
        edges.add(expected[1])
    if len(edges) != 1:
        raise DataError(f"missing or inconsistent edge count of profiled instance {name}")
    m = edges.pop()
    maximum = n * (n - 1) // 2
    if n < 2 or m > maximum or (dense and m != maximum):
        raise DataError(f"invalid edge count {m} of profiled instance {name}")
    return n, p, m


def summarize_ncu(path, counts):
    profiles, scale = ncu_profiles(path)
    rows = []
    for key, entries in sorted(profiles.items()):
        series, name, r = key
        n, p, edges = profile_instance(series, name, entries, counts)
        variant = "g2" if series == "g2" else "g5"
        if len({row["id"] for _, row in entries}) != len(entries):
            raise DataError(f"{path}: duplicate launch ID for {key}")
        window = step_window(path, key, entries)
        buckets = defaultdict(list)
        for where, row in window:
            kernel = row["base"]
            step = "step_kernel" if variant == "g2" else "sb_rows_kernel"
            role = ("balance" if kernel == "balance_kernel" else
                    "update" if step in kernel else "product")
            buckets[role].append((where, row))
        row = dict(series=series, instance=name, replicas=r, n=n, P=p, edges=edges,
                   density=edges / (n * (n - 1) / 2))
        for role in NCU_ROLES:
            if not buckets[role]:
                raise DataError(f"{path}: profile {key} has no {role} kernel in the step window")
            summary = aggregate(buckets[role], scale, NCU_L2)
            row.update({f"{role}_{col}": summary[col] for col in NCU_VALUES})
        size = model_bytes(variant, n, r, edges)
        measured = sum(row[f"{role}_dram_{way}_bytes"]
                       for role in NCU_ROLES for way in ("read", "write"))
        row.update(model_bytes=size, measured_over_model=measured / size,
                   l2_read_bytes=sum(row[f"{role}_l2_read_bytes"] for role in NCU_ROLES))
        rows.append(row)
    return rows


def threshold_label(row):
    if row["threshold"] is not None:
        return f'{row["threshold"]:.8g}'
    observed = row["densities"].split()
    return "<" + observed[0] if row["status"] == "below_min" else ">" + observed[-1]


def save_png(plt, fig, plots, name):
    plots.mkdir(parents=True, exist_ok=True)
    fig.savefig(plots / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def e7_plots(steps, cross, real, skipped, out):
    plt = e2.pyplot()
    plots = out / "plots"
    for n in sorted({row["n"] for row in cross}):
        fig, ax = plt.subplots(figsize=(8, 5))
        for row in cross:
            if row["n"] != n:
                continue
            r = row["replicas"]
            points = sorted((s["P"], s["t_step_ms"]) for s in steps.values()
                            if (s["n"], s["replicas"], s["series"]) == (n, r, "g5"))
            color, = ax.plot(*zip(*points), marker="o", label=f"R={r}")
            ref = row["t_g2_ms"]
            ax.axhline(ref, color=color.get_color(), linestyle="--", alpha=0.65)
            missing = sorted(p for ns, rs, p in skipped if (ns, rs) == (n, r))
            if missing:
                ax.scatter(missing, [ref] * len(missing), marker="x", color=color.get_color())
        ax.set(xscale="log", yscale="log", xlabel="Nominal edge probability P",
               ylabel="Median time per step (ms)", title=f"E7, N={n}")
        ax.legend(title="Dashed: dense G2 · ×: skipped G5")
        save_png(plt, fig, plots, f"steps_n{n}")

    fig, ax = plt.subplots()
    for n in sorted({row["n"] for row in cross}):
        rows = [row for row in cross if row["n"] == n]
        x = [row["replicas"] for row in rows]
        y = [float(threshold_label(row).lstrip("<>")) for row in rows]
        line, = ax.plot(x, y, label=f"N={n}", alpha=0.65)
        for point, bound, row in zip(x, y, rows):
            shape = {"interpolated": "o", "below_min": "v", "above_max": "^"}[row["status"]]
            ax.scatter(point, bound, marker=shape, color=line.get_color())
    ax.set(xscale="log", yscale="log", xlabel="Replicas", ylabel="Crossover probability",
           title="G5/G2 crossover (▼ below range, ▲ above range)")
    ax.legend()
    save_png(plt, fig, plots, "threshold")

    fig, ax = plt.subplots()
    for r in sorted({row["replicas"] for row in real}):
        points = [(row["density"], row["ratio"]) for row in real
                  if row["replicas"] == r and row["density"] > 0]
        if points:
            ax.scatter(*zip(*points), label=f"R={r}")
    ax.axhline(1, color="0.35", linestyle="--")
    ax.set(xscale="log", yscale="log", xlabel="Measured edge density", ylabel="G5 time / G2 time",
           title="G-set and K2000")
    ax.legend()
    save_png(plt, fig, plots, "real")


def analyze_e7(args):
    groups = groups_of(args.steps, "e7")
    real_groups = groups_of(args.real, "real")
    skipped = read_skipped(args.skipped)
    cross = crossovers(groups, skipped)
    reports = read_reports(args.algorithms, groups, real_groups)
    roofs = read_roofs(args.micro)
    steps = step_summary(groups, "e7", reports, roofs)
    real_steps = step_summary(real_groups, "real", reports, roofs)
    real = real_summary(real_steps)
    ncu = summarize_ncu(args.ncu, edge_counts(groups))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, fields, rows in (
        ("g5_steps_summary", STEP_FIELDS, [*steps.values(), *real_steps.values()]),
        ("g5_threshold", THRESHOLD_FIELDS, cross),
        ("g5_real", REAL_FIELDS, real),
        ("g5_ncu", NCU_FIELDS, ncu),
    ):
        write_csv(args.out / f"{name}.csv", fields, rows)
    e7_plots(steps, cross, real, skipped, args.out)
    notes = [
        f"Roofs: DRAM read {roofs['dram_read']:.3g} GB/s, IMMA {roofs['imma']:.3g} GOPS",
        f"Timing points: E7 {len(steps)}, skipped G5 {len(skipped)}, real pairs {len(real)}",
        f"G5 faster on {sum(row['faster'] == 'g5' for row in real)}/{len(real)} real pairs",
        f"Nsight profiles: {len(ncu)}, totals over step m=1, including its balance kernel",
        "Crossover uses the first crossing above 1 in log P and log ratio.",
    ]
    for row in cross:
        text = f'E7 n={row["n"]} R={row["replicas"]} threshold={threshold_label(row)}'
        notes.append(f'{text} {row["status"]} G2 spread={row["g2_spread"]:.4g}')
        print(text)
    (args.out / "analysis.txt").write_text("\n".join(notes[:30]) + "\n", encoding="utf-8")
    print("E7_DONE")


def selected_columns(path):
    """The columns of a selected.csv of E2: those of phase 11 (results/f11/e2, without grid_edge)
    or the current ones."""
    try:
        with path.open(encoding="utf-8", newline="") as source:
            header = next(csv.reader(source), [])
    except (OSError, UnicodeError, csv.Error):
        return e2.SELECTED_COLUMNS  # read_rows reports the error
    return e2.SELECTED_COLUMNS_F11 if header == e2.SELECTED_COLUMNS_F11 else e2.SELECTED_COLUMNS


def e2_references(path, instances):
    targets = {}
    for where, row in read_rows(path / "instances.csv", sc.INSTANCE_COLUMNS):
        name = row["instance"]
        if name in instances:
            if name in targets:
                raise DataError(f"{where}: repeated E2 instance {name}")
            targets[name] = numeric(row, "target", where, integer=True, positive=True)

    selected = defaultdict(list)
    for where, row in read_rows(path / "selected.csv", selected_columns(path / "selected.csv")):
        key = row["tuning_instance"], row["method"]
        if key[0] in instances:
            selected[key].append((where, row))
    wanted = {}
    levels = {}
    for name in instances:
        if name not in targets:
            raise DataError(f"{path}: missing E2 instance {name}")
        for method in ("dsb", "sa"):
            found = selected[name, method]
            if len(found) != 1 or found[0][1]["config_id"] in ("", "none"):
                raise DataError(f"{path}: expected one E2 {method.upper()} selection for {name}")
            where, row = found[0]
            target = numeric(row, "target", where, integer=True, positive=True)
            if targets[name] != target:
                raise DataError(f"{where}: inconsistent E2 target for {name}")
            wanted[name, method] = row["config_id"]
            level = numeric(row, "level_permille", where, integer=True, positive=True)
            if level not in e2.LEVELS:
                raise DataError(f"{where}: E2 selection level {level} is not one of {e2.LEVELS}")
            levels[name, method] = level

    summary = {}
    best_sa = {}
    for where, row in read_rows(path / "e2_summary.csv", e2.SUMMARY_COLUMNS):
        key = row["instance"], row["method"]
        if (key[0] in instances and key[1] == "sa" and row["tts99_ms"]
                and numeric(row, "target", where, integer=True, positive=True)
                == targets[key[0]]):
            level = numeric(row, "level_permille", where, integer=True, positive=True)
            time = numeric(row, "tts99_ms", where, positive=True)
            if (key[0], level) not in best_sa or time < best_sa[key[0], level][0]:
                best_sa[key[0], level] = (time, (where, row))
        if key not in wanted or wanted[key] != row["config_id"]:
            continue
        level = numeric(row, "level_permille", where, integer=True, positive=True)
        full = (*key, level)
        if full in summary:
            raise DataError(f"{where}: duplicate E2 summary for {full}")
        if numeric(row, "target", where, integer=True, positive=True) != targets[key[0]]:
            raise DataError(f"{where}: inconsistent E2 summary target for {key[0]}")
        summary[full] = (where, row)

    for (name, method), config_id in wanted.items():
        for level in e2.LEVELS:
            if (name, method, level) not in summary:
                raise DataError(f"{path}/e2_summary.csv: missing {method.upper()} row for "
                                f"{name} {config_id} level={level}")
    best = {key: entry for key, (_, entry) in best_sa.items()}
    return wanted, targets, summary, levels, best


def campaign_configs(path, root, variant):
    campaign = sc.load_campaign(path)
    configs = sc.expand_configs(campaign, root)
    by_name = {}
    for c in configs:
        if c.method != "dsb" or c.variant != variant or c.instance.id in by_name:
            raise DataError(f"{path}: expected one {variant} dSB configuration per instance")
        by_name[c.instance.id] = c
    if not by_name or set(by_name) != {i.id for i in campaign.instances}:
        raise DataError(f"{path}: missing {variant} configuration")
    return campaign, by_name


def load_tts_rows(config, campaign, root, target):
    rows = sorted(e2.load_rows(config, campaign, root), key=lambda row: row.rep)
    for k, row in enumerate(rows):
        if (row.rep != k or row.first_replica != k * campaign.replicas
                or row.replicas != campaign.replicas or row.t_batch <= 0
                or row.values["schema_version"] != "2" or row.values["algo"] != "dsb"
                or row.values["steps"] != str(config.steps)
                or row.values["instance"] != config.instance.id
                or row.values["variant"] != config.variant or row.target != target
                or row.values["seed"] != str(campaign.seed)):
            raise DataError(f"{config.results_path(campaign)}:{row.line}: inconsistent batch")
    return rows


def optional_time(row, column, where):
    return numeric(row, column, where, positive=True) if row[column] else None


def reference_stats(entry):
    where, row = entry
    p = numeric(row, "p_s", where, nonnegative=True)
    values = tuple(optional_time(row, field, where)
                   for field in ("tts99_ms", "tts99_lo_ms", "tts99_hi_ms"))
    mid, lo, hi = values
    if p > 1 or (p > 0 and (mid is None or lo is None)) or (p == 0 and mid is not None):
        raise DataError(f"{where}: inconsistent E2 P_s and TTS99")
    if mid is not None and (lo > mid or (hi is not None and hi < mid)):
        raise DataError(f"{where}: inconsistent E2 Wilson interval")
    return p, values


def show_number(value):
    return "none" if value is None else value


def tts_row(name, steps, target, ids, level, g5, g2, equal, e2_row, sa_row, chosen, best_row):
    p_e2, (mid_e2, lo_e2, hi_e2) = reference_stats(e2_row)
    p_sa, sa = reference_stats(sa_row)
    ratio, lo, hi = ratio_interval(sa, (g5.tts99, g5.tts99_lo, g5.tts99_hi))
    best_id, p_best, best = None, None, (None, None, None)
    if best_row is not None:
        best_id = best_row[1]["config_id"]
        p_best, best = reference_stats(best_row)
    ratio_best, lo_best, hi_best = ratio_interval(best, (g5.tts99, g5.tts99_lo, g5.tts99_hi))
    row = dict(instance=name, level_permille=level, config_id=ids[0], steps=steps, target=target,
               equal_cuts=int(equal), speedup=g2.t_batch / g5.t_batch,
               repro=int(g2.p_s == p_e2), p_s_e2=p_e2, sa_config_id=ids[1],
               tts99_e2_ms=mid_e2, tts99_e2_lo_ms=lo_e2, tts99_e2_hi_ms=hi_e2, p_s_sa=p_sa,
               tts99_ms_sa=sa[0], tts99_lo_ms_sa=sa[1], tts99_hi_ms_sa=sa[2],
               ratio_sa_g5=ratio, ratio_sa_g5_lo=lo, ratio_sa_g5_hi=hi,
               dsb_level=chosen[0], sa_level=chosen[1], sa_best_config_id=best_id,
               p_s_sa_best=p_best, tts99_ms_sa_best=best[0], tts99_lo_ms_sa_best=best[1],
               tts99_hi_ms_sa_best=best[2], ratio_sa_best_g5=ratio_best,
               ratio_sa_best_g5_lo=lo_best, ratio_sa_best_g5_hi=hi_best)
    for variant, stats in (("g5", g5), ("g2", g2)):
        values = (stats.successes, stats.total, stats.p_s, stats.p_s_lo, stats.p_s_hi,
                  stats.t_batch, stats.tts99, stats.tts99_lo, stats.tts99_hi,
                  stats.boot_lo, stats.boot_hi)
        fields = ("successes", "replicas_total", "p_s", "p_s_lo", "p_s_hi", "t_batch_ms",
                  "tts99_ms", "tts99_lo_ms", "tts99_hi_ms", "tts99_boot_lo_ms", "tts99_boot_hi_ms")
        row.update({f"{k}_{variant}": val for k, val in zip(fields, values)})
    return {key: show_number(value) for key, value in row.items()}


def tts_plot(out, rows):
    plt = e2.pyplot()
    fig, ax = plt.subplots(figsize=(8, 5))
    points = [row for row in rows if row["level_permille"] == row["dsb_level"]]
    positive = [row[f"tts99_lo_ms_{m}"] for row in points for m in ("g2", "g5", "sa_best")
                if isinstance(row[f"tts99_lo_ms_{m}"], (int, float))]
    floor = min(positive, default=1.0) / 2
    width = 0.24
    for i, method in enumerate(("g2", "g5", "sa_best")):
        values = [row[f"tts99_ms_{method}"] for row in points]
        loc = [k + width * (i - 1) for k in range(len(points))]
        ax.bar(loc, [y - floor if y != "none" else 0 for y in values],
               bottom=floor, width=width, label=method.replace("_best", " (best)").upper())
        for x, y, row in zip(loc, values, points):
            if y == "none":
                ax.text(x, floor, "n/a", ha="center", va="bottom", fontsize=7)
                continue
            lo, hi = (row[f"tts99_{end}_ms_{method}"] for end in ("lo", "hi"))
            ax.errorbar(x, y, yerr=[[max(0, y - lo)], [max(0, hi - y) if hi != "none" else 0]],
                        color="black", capsize=3)
            if hi == "none":
                ax.annotate("↑", (x, y), ha="center", va="bottom")
    ax.set_xticks(range(len(points)),
                  [f'{row["instance"]} ({row["level_permille"]}‰)' for row in points])
    ax.set(yscale="log", ylabel="TTS99 (ms)",
           title="Level chosen for dSB in E2 · best SA of E2 at that level · 95% Wilson bounds")
    ax.legend()
    save_png(plt, fig, out / "plots", "tts_g5")


def analyze_tts(args):
    root = Path.cwd()
    c5, g5 = campaign_configs(args.g5, root, "g5")
    c2, g2 = campaign_configs(args.g2, root, "g2")
    if set(g5) != set(g2):
        raise DataError("G5 and G2 have different instance sets")
    if (c5.replicas, c5.seed) != (c2.replicas, c2.seed):
        raise DataError("G5 and G2 disagree on replicas or seed")
    for name, point in g5.items():
        other = g2[name]
        if (point.id, point.steps, point.reps) != (other.id, other.steps, other.reps):
            raise DataError(f"{name}: G5 and G2 disagree on config_id, steps or reps")

    selected, targets, baseline, levels, best_sa = e2_references(args.e2, g5)
    result = []
    for pos, name in enumerate(sorted(g5)):
        config = g5[name]
        ids = selected[name, "dsb"], selected[name, "sa"]
        if config.id != ids[0]:
            raise DataError(f"{name}: campaign config_id {config.id} differs from E2 {ids[0]}")
        target = targets[name]
        fast = load_tts_rows(config, c5, root, target)
        ref = load_tts_rows(g2[name], c2, root, target)
        equal = all(a.replica_cuts == b.replica_cuts for a, b in zip(fast, ref))
        for k, level in enumerate(e2.LEVELS):
            seed = [args.seed, pos, k]
            a = e2.level_statistics(fast, target, level, args.bootstrap, seed)
            b = e2.level_statistics(ref, target, level, args.bootstrap, seed)
            result.append(tts_row(name, config.steps, target, ids, level, a, b, equal,
                                  baseline[name, "dsb", level], baseline[name, "sa", level],
                                  (levels[name, "dsb"], levels[name, "sa"]),
                                  best_sa.get((name, level))))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "g5_tts.csv", TTS_FIELDS, result)
    tts_plot(args.out, result)
    for row in result:
        print("TTS {instance} level={level_permille} g2_ms={tts99_ms_g2} "
              "g5_ms={tts99_ms_g5} sa_ms={tts99_ms_sa} ratio_sa_g5={ratio_sa_g5} "
              "equal_cuts={equal_cuts} dsb_level={dsb_level} sa_best_ms={tts99_ms_sa_best} "
              "ratio_sa_best_g5={ratio_sa_best_g5}".format(**row))
    print("TTS_DONE")


def arguments(argv):
    parser = argparse.ArgumentParser(prog="sbmc_g5", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    e7 = commands.add_parser("e7", help="analyze crossover, real points and profiles")
    for name in ("steps", "real", "skipped", "algorithms", "micro", "ncu", "out"):
        e7.add_argument("--" + name, type=Path, required=True)
    tts = commands.add_parser("tts", help="compare G5 and G2 with the E2 selections")
    for name in ("g5", "g2", "e2", "out"):
        tts.add_argument("--" + name, type=Path, required=True)
    tts.add_argument("--bootstrap", type=int, default=1000)
    tts.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    if args.command == "tts" and (args.bootstrap < 0 or args.seed < 0):
        parser.error("--bootstrap and --seed must be nonnegative")
    return args


def main(argv=None):
    args = arguments(argv)
    try:
        if args.command == "e7":
            analyze_e7(args)
        else:
            analyze_tts(args)
    except (DataError, OSError, csv.Error, UnicodeError, sc.DataError, micro.DataError,
            tts_stats.DataError, sc.UsageError) as error:
        print(f"sbmc_g5: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
