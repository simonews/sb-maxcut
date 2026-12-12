"""Analyze a G3b/G3bc WMMA campaign against cuBLASLt and an optional Tile baseline.

Usage: sbmc_g3b.py analyze --steps steps.csv --configs configs.csv --micro micro.csv
       --algorithms algorithms.txt --ncu ncu_raw.csv --out DIR [--prefix P] [--baseline FILE]

Run tags use P (default f14r2) followed by _g2, _g3bc, _g3b or _cfg_<shape>. Forced
configurations run the fused step. The reports include warm-ups; auto selection uses the
recorded repetitions. Step times are medians, with quartiles. In the Nsight window between
successive balance launches, wmma_kernel supplies a field for g3bc and a fused step otherwise.
With padded size D and Q = D times replicas, traffic is D^2 + 27 Q bytes for g2/g3bc and
D^2 + 22 Q for fused configurations. The read model subtracts 13 Q or 10 Q respectively.
The microbenchmark supplies bandwidth and compute roofs. The optional G3 steps summary
supplies same-point g2, g3c and g3 times for noise, product and fused comparisons.

Outputs: g3b_steps_summary.csv, g3b_compare.csv, g3b_configs.csv (including paired panel
gains), g3b_ncu.csv, analysis.txt and four plots in plots/. Ratios above one favour the
denominator. Missing baseline points have empty ratio fields.
"""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

# Also usable with python -I -B, as in the repository's Python tests.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sbmc_g3 as tile  # noqa: E402
import sbmc_g4  # noqa: E402
import sbmc_micro  # noqa: E402
from sbmc_g1 import DataError, numeric, quartiles, write_csv  # noqa: E402

from sbmc_g3 import (BASE_UNITS, NCU_FIELDS, NCU_ID, NCU_KERNEL, NCU_KEYS,  # noqa: E402
                     NCU_L2_READ, NCU_METRICS, PREFIX, REPORT_R, ROLES, ROOF_NAMES, SECTOR_BYTES,
                     STEP_FIELDS, UNITS, aggregate, bands, base_name, crossover, dense_instances,
                     label_of, ncu_values, read_roofs, roof_text, step_window)

FORMS = ("64x64x64s3", "64x64x128s2", "128x64x64s3", "64x128x64s3", "128x16x128s3")
CONFIGS = FORMS + tuple(f + "p" for f in FORMS)
SERIES = ("g2", "g3bc", "g3b")
NCU_SERIES = SERIES + tuple("cfg_" + c for c in CONFIGS)
PRODUCTS = {"g3b": "wmma_fused", "g3bc": "wmma_int8"}
COMPARE = ["instance", "n", "R", "t_g2", "t_g3bc", "t_g3b", "fusion", "total"]
BASE_FIELDS = ["t_g2_base", "t_g3c_base", "t_g3_base", "noise_g2", "vs_tile_product",
               "vs_tile_fused"]
REPORT = re.compile(r"(\S+) (\S+) R=(\d+) sbmc_run: (g3b|g3bc) call=(\d+) replicas=(\d+) "
                    r"product=(\S+) candidates=(\d+) chosen=(\d+) tuning_ms=(\d+\.\d{3}) "
                    r"algorithm=(\S+)")


def tags_of(prefix):
    """The run_tag of every series of --steps and of --configs: {tag: (series, variant)}."""
    steps = {f"{prefix}_{series}": (series, series) for series in SERIES}
    configs = {f"{prefix}_cfg_{name}": (f"cfg_{name}", "g3b") for name in CONFIGS}
    return steps, configs


def bytes_model(series, n, r):
    return tile.bytes_model({"g3bc": "g3c", "g3b": "g3"}.get(series, series), n, r)


def reads_model(series, n, r):
    return tile.reads_model({"g3bc": "g3c", "g3b": "g3"}.get(series, series), n, r)


def summarize_steps(path, groups):
    result = {}
    for key, entries in sorted(groups.items()):
        name, n, series, r = key
        med, q1, q3 = quartiles([row["t_step_us"] for _, row in entries])
        traffic = bytes_model(series, n, r)
        ops = 2 * n * n * r
        result[key] = dict(instance=name, n=n, series=series, replicas=r, reps=len(entries),
                           t_step_us=med, t_step_q1_us=q1, t_step_q3_us=q3,
                           gops=ops / (1000 * med), bytes_model=traffic,
                           intensity=ops / traffic, ratio_g2="")
    for name, n, r in sorted({(i, m, r) for (i, m, _, r) in groups}):
        for series in SERIES:
            if (name, n, series, r) not in groups:
                raise DataError(f"{path}:1: missing series {series} for {name} R={r}")
    for key, row in result.items():
        name, n, series, r = key
        if series != "g2":
            other = (name, n, "g2", r)
            sbmc_g4.paired(groups, key, groups, other)
            row["ratio_g2"] = result[other]["t_step_us"] / row["t_step_us"]
    return result


def compare_rows(steps, baseline):
    rows = []
    for name, n, r in sorted({(name, n, r) for name, n, _, r in steps}):
        g2, product, fused = [steps[name, n, s, r]["t_step_us"] for s in SERIES]
        row = dict(instance=name, n=n, R=r, t_g2=g2, t_g3bc=product, t_g3b=fused,
                   fusion=product / fused, total=g2 / fused)
        if baseline is not None:
            for series, denominator, ratio in zip(tile.SERIES, (g2, product, fused),
                                                  BASE_FIELDS[3:]):
                old = baseline.get((name, series, r))
                if old and old[0] != n:
                    raise DataError(f"baseline: inconsistent n for {name} R={r}")
                row[f"t_{series}_base"] = old[1] if old else ""
                row[ratio] = old[1] / denominator if old else ""
        rows.append(row)
    return rows


def read_reports(path, steps_groups, config_groups, tags):
    """{(series, instance, R): [chosen configurations]} of the g3b and g3bc reports, checked; tags
    is {run_tag: (series, variant)} of --steps and --configs."""
    expected = {(s, i, r): entries for groups in (steps_groups, config_groups)
                for (i, _, s, r), entries in groups.items() if s != "g2"}
    reports = defaultdict(list)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise DataError(f"{path}:1: {exc}") from exc
    for number, line in enumerate(lines, 1):
        where = f"{path}:{number}"
        match = REPORT.fullmatch(line)
        if match is None:
            raise DataError(f"{where}: malformed g3b or g3bc report")
        tag, name, variant, product, shape = (match.group(k) for k in (1, 2, 4, 7, 11))
        r, call, replicas, candidates, chosen = (int(match.group(k)) for k in (3, 5, 6, 8, 9))
        series, tag_variant = tags.get(tag, ("g2", "g2"))
        if series == "g2":
            raise DataError(f"{where}: {tag!r} is not a g3b or g3bc series")
        if variant != tag_variant:
            raise DataError(f"{where}: report of {variant}, but {tag} is variant {tag_variant}")
        key = (series, name, r)
        if key not in expected:
            raise DataError(f"{where}: no rows of {tag} {name} R={r}")
        if replicas != r or call != len(reports[key]) + 1:
            raise DataError(f"{where}: replicas or call out of order")
        if product != PRODUCTS[variant]:
            raise DataError(f"{where}: product {product} differs from {PRODUCTS[variant]} of "
                            f"{tag}")
        if not 0 <= chosen < len(CONFIGS) or shape != CONFIGS[chosen]:
            raise DataError(f"{where}: chosen {chosen} and algorithm {shape} disagree")
        if series.startswith("cfg_") and (shape != series[4:] or candidates != 1):
            raise DataError(f"{where}: chosen {shape} (candidates {candidates}) differs from "
                            f"the forced configuration {series[4:]}")
        if not series.startswith("cfg_") and candidates != len(CONFIGS):
            raise DataError(f"{where}: expected {len(CONFIGS)} candidates")
        reports[key].append(shape)
    for key, entries in expected.items():
        if len(reports.get(key, [])) < len(entries):
            raise DataError(f"{path}:1: {len(reports.get(key, []))} reports for {key}, "
                            f"{len(entries)} repetitions")
    return reports


def summarize_configs(path, config_groups, steps_groups, reports):
    """The rows of g3b_configs.csv and the configurations compared: those present in --configs,
    in the order of CONFIGS."""
    present = {series[4:] for (_, _, series, _) in config_groups}
    shapes = [config for config in CONFIGS if config in present]
    if not shapes:
        raise DataError(f"{path}:1: no forced configuration")
    times = {key: quartiles([row["t_step_us"] for _, row in entries])[0]
             for key, entries in config_groups.items()}
    rows = []
    for name, n, r in sorted({(i, m, r) for (i, m, _, r) in config_groups}):
        row = dict(instance=name, n=n, replicas=r)
        for config in shapes:
            key = (name, n, f"cfg_{config}", r)
            if key not in times:
                raise DataError(f"{path}:1: missing configuration {config} for {name} R={r}")
            row[f"t_{config}_us"] = times[key]
            sbmc_g4.paired(config_groups, key, steps_groups, (name, n, "g3b", r))
        fastest = min(shapes, key=lambda c: (row[f"t_{c}_us"], CONFIGS.index(c)))
        reps = len(steps_groups[(name, n, "g3b", r)])
        chosen = set(reports[("g3b", name, r)][-reps:])
        auto = chosen.pop() if len(chosen) == 1 else "mixed"
        row.update(fastest=fastest, auto=auto, match=1 if auto == fastest else 0)
        for form in FORMS:
            if form in shapes and form + "p" in shapes:
                row[f"panel_gain_{form}"] = row[f"t_{form}_us"] / row[f"t_{form}p_us"]
        rows.append(row)
    return rows, shapes


def read_ncu(path):
    """The launches of every profile: {(series, instance, R): [(where, row)]}, the scale of every
    numeric column read, and the L2 read column (or None)."""
    try:
        with path.open(encoding="utf-8", newline="") as source:
            reader = csv.reader(source, strict=True)
            header = next(reader, None)
            if header is None:
                raise DataError(f"{path}:1: empty file")
            records = [(reader.line_num, values) for values in reader]
    except (OSError, UnicodeError, csv.Error) as exc:
        raise DataError(f"{path}:1: {exc}") from exc
    needed = [*NCU_KEYS, NCU_ID, NCU_KERNEL, *(column for column, _ in NCU_METRICS.values())]
    for column in needed:
        if column not in header:
            raise DataError(f"{path}:1: Nsight Compute raw page lacks column {column!r}")
    l2 = next((column for column in NCU_L2_READ if column in header), None)
    units = {}
    if records and records[0][1][header.index(NCU_ID)].strip() == "":
        line, values = records.pop(0)
        if len(values) != len(header):
            raise DataError(f"{path}:{line}: {len(values)} fields instead of {len(header)}")
        units = dict(zip(header, (value.strip() for value in values)))
    scale = {}
    kinds = [(column, kind) for column, kind in NCU_METRICS.values()]
    if l2 is not None:
        kinds.append((l2, "sectors"))
    for column, kind in kinds:
        unit = units.get(column) or BASE_UNITS[kind]
        if unit not in UNITS[kind]:
            raise DataError(f"{path}:2: unit {unit!r} of {column} is not one of "
                            f"{', '.join(UNITS[kind])}")
        scale[column] = UNITS[kind][unit] * (SECTOR_BYTES if kind == "sectors" else 1)
    profiles = defaultdict(list)
    for line, values in records:
        where = f"{path}:{line}"
        if len(values) != len(header):
            raise DataError(f"{where}: {len(values)} fields instead of {len(header)}")
        row = dict(zip(header, values))
        if row["series"] not in NCU_SERIES:
            raise DataError(f"{where}: series {row['series']!r} is not one of "
                            f"{', '.join(NCU_SERIES)}")
        replicas = numeric(row, "replicas", where, integer=True, positive=True)
        row["id"] = numeric(row, NCU_ID, where, integer=True, nonnegative=True)
        row["base"] = base_name(row[NCU_KERNEL])
        if not row["base"] or not row["instance"]:
            raise DataError(f"{where}: empty kernel name or instance")
        profiles[(row["series"], row["instance"], replicas)].append((where, row))
    if not profiles:
        raise DataError(f"{path}:2: no launches")
    return profiles, scale, l2


def kernel_role(series, name):
    if name == "wmma_kernel":
        return "product" if series == "g3bc" else "step"
    return tile.role_of(name)


def summarize_ncu(path, steps):
    """Return WMMA campaign metrics by role and the slowest kernel per profile."""
    sizes = defaultdict(set)
    for name, n, _, _ in steps:
        sizes[name].add(n)
    profiles, scale, l2 = read_ncu(path)
    rows, main = [], {}
    order = {s: k for k, s in enumerate(NCU_SERIES)}
    for key in sorted(profiles, key=lambda k: (order[k[0]], k[1], k[2])):
        series, name, r = key
        if len(sizes.get(name, ())) != 1:
            raise DataError(f"{profiles[key][0][0]}: instance {name} is not in --steps")
        n = next(iter(sizes[name]))
        window = step_window(path, key, profiles[key])
        for role in ROLES:
            members = [(w, row) for w, row in window if kernel_role(series, row["base"]) == role]
            if members:
                rows.append(dict(series=series, instance=name, replicas=r, role=role,
                                 **aggregate(members, scale, l2), reread="", reads_model="",
                                 reread_l2=""))
        total = aggregate(window, scale, l2)
        total["reread"] = ((total["dram_read_bytes"] + total["dram_write_bytes"])
                           / bytes_model(series, n, r))
        total["reads_model"] = reads_model(series, n, r)
        total["reread_l2"] = ("" if total["l2_read_bytes"] == ""
                              else total["l2_read_bytes"] / total["reads_model"])
        rows.append(dict(series=series, instance=name, replicas=r, role="step_total", **total))
        kernels = defaultdict(list)
        for where, row in window:
            kernels[label_of(row)].append((where, row))
        times = {k: aggregate(v, scale, l2) for k, v in kernels.items()}
        kernel = max(times, key=lambda k: (times[k]["time_us"], k))
        main[key] = (kernel, times[kernel]["sm_pct"], total)
    return rows, main


def analysis_lines(steps, fusion, configs, roofs, ncu_main, dense, gains=()):
    lines = ["ROOFS " + " ".join(roof_text(roofs, name) for name in ROOF_NAMES)]
    instances = sorted({(row["instance"], row["n"]) for row in steps.values()})
    for name, n in instances:
        parts = []
        for r in REPORT_R:
            items = []
            for series in SERIES:
                row = steps.get((name, n, series, r))
                if row is not None:
                    ratio = f" (x{row['ratio_g2']:.3g})" if series != "g2" else ""
                    items.append(f"{series}={row['t_step_us']:.6g} us{ratio}")
            parts.append(f"R={r} " + (" ".join(items) or "n/a"))
        lines.append(f"STEP {name} N={n}: " + "; ".join(parts))
    for name, n in instances:
        wins, cross, monotone = crossover(steps, name, n, "g3b")
        lines.append(f"CROSS {name} N={n}: g3b r_faster={';'.join(map(str, wins)) or 'none'} "
                     f"r_cross={cross or 'none'} monotone={monotone}")
    parts = []
    for name, n in instances:
        rows = [row for row in fusion if (row["instance"], row["n"]) == (name, n)]
        items = []
        for field in ("fusion",):
            low = min(rows, key=lambda row: row[field])
            high = max(rows, key=lambda row: row[field])
            items.append(f"{field} {low[field]:.3g} (R={low['R']})..{high[field]:.3g} "
                         f"(R={high['R']})")
        parts.append(f"{name} " + " ".join(items))
    lines.append("FUSION " + "; ".join(parts))
    if dense:
        n, name = max((n, name) for name, n in dense)
        items = []
        for series in SERIES:
            row = steps.get((name, n, series, 2048))
            items.append(f"{series}/imma=" + (f"{row['gops'] / roofs['imma'].value:.4g}"
                                              if row else "n/a"))
        lines.append(f"FRACTION {name} R=2048: " + " ".join(items))
    lines += gains
    for form in FORMS:
        field = f"panel_gain_{form}"
        values = [row for row in configs if field in row]
        if values:
            low = min(values, key=lambda row: row[field])
            high = max(values, key=lambda row: row[field])
            lines.append(f"LAYOUT {form}: {low[field]:.4g} (R={low['replicas']}).."
                         f"{high[field]:.4g} (R={high['replicas']})")
    for series in SERIES:
        keys = sorted(key for key in ncu_main if key[0] == series)
        for name in sorted({key[1] for key in keys}):
            parts = []
            for key in (k for k in keys if k[1] == name):
                kernel, sm_pct, total = ncu_main[key]
                sm = f"{sm_pct:.3g}%" if sm_pct != "" else "n/a"
                parts.append(f"R={key[2]} step={total['time_us']:.6g} us {ncu_values(total)} "
                             f"sm={sm} {kernel}")
            lines.append(f"NCU {series} {name}: " + "; ".join(parts))
    forced = {(key[1], key[2]) for key in ncu_main if key[0].startswith("cfg_")}
    for name, r in sorted(forced):  # F13-R5: one line per instance and R
        parts = []
        for config in CONFIGS:
            if (f"cfg_{config}", name, r) not in ncu_main:
                continue
            kernel, sm_pct, total = ncu_main[(f"cfg_{config}", name, r)]
            sm = f"{sm_pct:.3g}%" if sm_pct != "" else "n/a"
            main = "" if kernel == "wmma_kernel" else f" {kernel}"
            parts.append(f"{config} step={total['time_us']:.6g} us {ncu_values(total)} sm={sm}"
                         f"{main}")
        lines.append(f"NCU cfg {name} R={r}: " + "; ".join(parts))
    for name in sorted({row["instance"] for row in configs}):
        rows = [row for row in configs if row["instance"] == name]
        lines.append(f"CONFIGS {name}: match {sum(row['match'] for row in rows)}/{len(rows)} R; "
                     f"fastest {bands(rows, 'fastest')}; auto {bands(rows, 'auto')}")
    if len(lines) > 24:
        lines = lines[:24 - 1] + ["; ".join(lines[24 - 1:])]
    return lines


def tile_lines(compare):
    lines = []
    for name in sorted({row["instance"] for row in compare}):
        points = []
        for row in compare:
            if row["instance"] == name and row["R"] in REPORT_R:
                values = " ".join(f"{key}={row[key]:.4g}" if row[key] != "" else f"{key}=n/a"
                                  for key in BASE_FIELDS[3:])
                points.append(f"R={row['R']} {values}")
        lines.append(f"TILE {name}: " + "; ".join(points))
    return lines


def plots(out, steps, fusion, configs, shapes, ncu_rows, baseline):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    instances = sorted({(row["instance"], row["n"]) for row in steps.values()})

    def series_points(name, n, series, field="t_step_us"):
        points = sorted((r, row[field]) for (i, m, s, r), row in steps.items()
                        if (i, m, s) == (name, n, series))
        return [p[0] for p in points], [p[1] for p in points]

    def finish(fig, axes, filename):
        for axis in axes if isinstance(axes, (list, tuple)) else [axes]:
            axis.grid(True, which="both", alpha=.25, linewidth=.5)
            axis.legend(fontsize="small")
        fig.tight_layout()
        fig.savefig(out / filename, dpi=150)
        plt.close(fig)

    def style(series):
        return dict(color=tile.COLORS[tile.SERIES[SERIES.index(series)]],
                    marker="o", markersize=4, linewidth=1.5)

    fig, axes = plt.subplots(1, len(instances), figsize=(5 * len(instances), 4.2), squeeze=False)
    for ax, (name, n) in zip(axes[0], instances):
        for series in SERIES:
            x, y = series_points(name, n, series)
            ax.loglog(x, y, label=series, **style(series))
        for series in ("g3c", "g3"):
            points = sorted((r, t) for (i, s, r), (m, t) in (baseline or {}).items()
                            if (i, m, s) == (name, n, series))
            if points:
                ax.loglog(*zip(*points), "--", label=f"{series} baseline")
        ax.set(title=f"{name} (N={n})", xlabel="Replicas R", ylabel="Step time (us)")
    finish(fig, list(axes[0]), "steps_vs_r.png")

    fig, axes = plt.subplots(1, len(instances), figsize=(5 * len(instances), 4.2), squeeze=False)
    for ax, (name, n) in zip(axes[0], instances):
        for series in SERIES[1:]:
            x, y = series_points(name, n, series, "ratio_g2")
            ax.semilogx(x, y, label=f"{series}", **style(series))
        ax.axhline(1.0, color="#666666", linewidth=1)
        ax.set(title=f"{name} (N={n})", xlabel="Replicas R",
               ylabel="t_step G2 / t_step (> 1: faster than G2)")
    finish(fig, list(axes[0]), "ratio_vs_r.png")

    names = sorted({row["instance"] for row in configs})
    fig, axes = plt.subplots(1, len(names), figsize=(6 * len(names), 4.5), squeeze=False)
    for ax, name in zip(axes[0], names):
        rows = sorted((v for v in configs if v["instance"] == name), key=lambda v: v["replicas"])
        for shape in shapes:
            form = shape.rstrip("p")
            ax.loglog([v["replicas"] for v in rows], [v[f"t_{shape}_us"] for v in rows],
                      "--" if shape.endswith("p") else "-", color=f"C{FORMS.index(form)}",
                      marker="o", label=shape)
        ax.set(title=name, xlabel="Replicas R", ylabel="Step time (us)")
    finish(fig, list(axes[0]), "configs_vs_r.png")

    totals = [row for row in ncu_rows if row["role"] == "step_total"]
    fig, ax = plt.subplots(figsize=(max(6.4, 0.8 * len(totals) + 2), 4.8))
    l2 = bool(totals) and all(row["l2_read_bytes"] != "" for row in totals)
    sizes = {i: m for (i, m, _, _) in steps}
    x = list(range(len(totals)))
    width = 0.8 / (3 if l2 else 2)
    dram = 2 * width if l2 else 0  # the position of the DRAM bars
    if l2:
        ax.bar(x, [row["l2_read_bytes"] for row in totals], width=width, color="#00b894",
               label="L2 read (measured)", edgecolor="white", linewidth=1)
        ax.bar([p + width for p in x], [row["reads_model"] for row in totals], width=width,
               color="#9c9c9c", label="reads_model", edgecolor="white", linewidth=1)
    reads = [row["dram_read_bytes"] for row in totals]
    ax.bar([p + dram for p in x], reads, width=width, color="#257de0",
           label="DRAM read (counter)" if l2 else "DRAM read (measured)", edgecolor="white",
           linewidth=1)
    ax.bar([p + dram for p in x], [row["dram_write_bytes"] for row in totals], width=width,
           bottom=reads, color="#f47230",
           label="DRAM write (counter)" if l2 else "DRAM write (measured)", edgecolor="white",
           linewidth=1)
    if not l2:
        ax.bar([p + width for p in x],
               [bytes_model(row["series"], sizes[row["instance"]], row["replicas"])
                for row in totals], width=width, color="#9c9c9c", label="bytes_model",
               edgecolor="white", linewidth=1)
    ax.set_yscale("log")
    values = [v for row in totals
              for v in (row["dram_read_bytes"], row["l2_read_bytes"], row["reads_model"])
              if v not in ("", 0)]
    if values:
        ax.set_ylim(bottom=min(values) / 2)  # every bar visible on the log axis
    ax.set_xticks([p + width * (1 if l2 else 0.5) for p in x])
    ax.set_xticklabels([f"{row['series']}\nR={row['replicas']}" for row in totals],
                       fontsize="small", rotation=90 if len(totals) > 12 else 0)
    if l2:
        ax.set(ylabel="Bytes of step m = 1",
               title="Nsight Compute: L2 reads of one step against reads_model "
                     "(DRAM counters for reference)")
    else:
        ax.set(ylabel="Bytes of step m = 1",
               title="Nsight Compute: DRAM bytes of one step against bytes_model")
    finish(fig, ax, "ncu_bytes.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    analyze = parser.add_subparsers(dest="command", required=True).add_parser("analyze")
    for flag in ("steps", "configs", "micro", "algorithms", "ncu", "out"):
        analyze.add_argument(f"--{flag}", required=True, type=Path)
    analyze.add_argument("--prefix", default="f14r2",
                         help="prefix of the run tags (letters and digits, default f14r2)")
    analyze.add_argument("--baseline", type=Path,
                         help="g3_steps_summary.csv from the Tile campaign")
    args = parser.parse_args()
    if not PREFIX.fullmatch(args.prefix):
        analyze.error(f"--prefix {args.prefix!r}: letters and digits only")
    step_tags, config_tags = tags_of(args.prefix)
    try:
        steps_groups = sbmc_g4.grouped(args.steps, step_tags)
        config_groups = sbmc_g4.grouped(args.configs, config_tags)
        dense = dense_instances(args.steps, steps_groups)
        roofs = read_roofs(args.micro)
        steps = summarize_steps(args.steps, steps_groups)
        reports = read_reports(args.algorithms, steps_groups, config_groups,
                               {**step_tags, **config_tags})
        baseline = tile.read_baseline(args.baseline) if args.baseline else None
        fusion = compare_rows(steps, baseline)
        configs, shapes = summarize_configs(args.configs, config_groups, steps_groups, reports)
        ncu_rows, ncu_main = summarize_ncu(args.ncu, steps)
        gains = tile_lines(fusion) if baseline is not None else []
        (args.out / "plots").mkdir(parents=True, exist_ok=True)
        plots(args.out / "plots", steps, fusion, configs, shapes, ncu_rows, baseline)
        write_csv(args.out / "g3b_steps_summary.csv", STEP_FIELDS, list(steps.values()))
        write_csv(args.out / "g3b_compare.csv",
                  COMPARE + (BASE_FIELDS if args.baseline else []), fusion)
        fields = tile.config_fields(shapes)
        fields.extend(f"panel_gain_{f}" for f in FORMS if f in shapes and f + "p" in shapes)
        write_csv(args.out / "g3b_configs.csv", fields, configs)
        write_csv(args.out / "g3b_ncu.csv", NCU_FIELDS, ncu_rows)
        (args.out / "analysis.txt").write_text(
            "\n".join(analysis_lines(steps, fusion, configs, roofs, ncu_main, dense, gains))
            + "\n", encoding="utf-8")
    except (DataError, sbmc_micro.DataError, OSError, ImportError) as exc:
        print(f"sbmc_g3b: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
