#!/usr/bin/env python3
"""Phase 12 (E6, reference document, section 14.2): G4 against G2 as a function of R.

Usage:
  python3 python/sbmc_g4.py analyze --steps CSV --configs CSV --micro CSV --algorithms TXT
                                    --out DIR

--steps and --configs are results schema 2 files of sbmc_run; the series come from run_tag, and
variant must agree with it: f12r2_g2 (variant g2), f12r2_g4b1 (g4, the encoding with one bit per
coupling) and f12r2_g4b2 (g4, two bits) in --steps; f12r2_cfg_<warp_rows|tile_small|tile_large>
(g4, one bit, the configuration forced with --bit-config) in --configs. A group is (instance, n,
series, replicas); dt, c0 and steps are equal in a group and between the groups of the same
instance and R that are compared; threads is a positive integer in every row but is not compared,
since for G2 and G4 it is the host team of the final check, min(T, the 1 to 3 replicas checked on
the host with --gpu-check device), which can change between repetitions. --micro is the micro
schema 1 file of sbmc_bench bandwidth and compute of the same campaign: the roofs dram_read and
l2_read (GB/s), popc and imma (GOPS, with the SM clock measured in the kernels), read with
read_rows and roofs_of of sbmc_micro.py. popc
counts 64 equivalent operations per 32-bit word (32 products of +-1 and their sum), so it is
comparable with the 2 n^2 R operations of a step. --algorithms has the lines
"<tag> <instance> R=<R> sbmc_run: g4 call=<k> replicas=<R> product=<p> candidates=<c>
chosen=<i> tuning_ms=<t> algorithm=<name>" of every g4 invocation (warm-ups first, then the
recorded repetitions): the product agrees with the series (popc_b1 for g4b1 and cfg_*, popc_b2 for
g4b2), a forced configuration is the chosen one (with candidates 1), and every g4 group has a
report for each of its repetitions.

Traffic model per step (bytes_model), with P = N_pad = n rounded up to a multiple of 128 (as the
engine) and Q = P R:
  g2   = P^2 + 27 Q: the product reads J (P^2, INT8) and the signs (Q) and writes F (4 Q); the
         update reads F, x, y and the signs (13 Q) and writes x, y and the signs (9 Q):
         1 + 4 + 13 + 9 = 27 bytes per element;
  g4b1 = P^2 / 8 + 27.25 Q: J with one bit per coupling (P^2 / 8); pack reads the INT8 signs (Q)
         and writes the words (Q / 8); the field reads the words (Q / 8) and writes F (4 Q); the
         update as G2 (22 Q): 1 + 0.125 + 0.125 + 4 + 22 = 27.25 bytes per element;
  g4b2 = P^2 / 4 + 4 P + 27.25 Q: the value and mask bits (P^2 / 4) and the INT32 degrees (4 P).
The energy and the copy of the best signs are neglected. Work: 2 n^2 R operations; gops = work /
t_step; intensity = work / bytes_model.

Outputs in DIR:
  g4_steps_summary.csv  instance, n, series, replicas, reps, t_step_us (median), t_step_q1_us,
                        t_step_q3_us, gops, bytes_model, intensity, ratio_g2 = t_step of g2 /
                        t_step of the series (empty for g2);
  g4_crossover.csv      instance, n, series (g4b1, g4b2), r_faster (the R where the series is
                        faster than g2, separated by ";"), r_cross (the first R of the grid from
                        which g2 is faster or equal at that R and at every larger one; empty when
                        there is none), monotone (1 when the R where G4 wins are a prefix of the
                        grid);
  g4_configs.csv        instance, n, replicas, t_warp_rows_us, t_tile_small_us, t_tile_large_us
                        (medians; warp_rows only with R <= 32), fastest (the smallest index on
                        ties), auto (the configuration chosen in the recorded repetitions of
                        f12r2_g4b1, or "mixed"), match (1 when auto is the fastest);
  plots/steps_vs_r.png, ratio_vs_r.png, roofline.png, configs_vs_r.png (Agg backend);
  analysis.txt          at most 16 lines: ROOFS, CROSS and STEP per instance, FRACTION (R 2048
                        on the dense instance with the largest n: g4b1 against popc, g2 against
                        imma), CONFIGS (match and the fastest configuration per band of R).
Exit status: 0 success; 1 missing or inconsistent data (with file and line), NumPy or matplotlib
missing; 2 error of the command line. No PASS/FAIL threshold on the performance.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

# Also usable with python -I -B, as in the repository's Python tests.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sbmc_micro  # noqa: E402
from sbmc_g1 import DataError, numeric, quartiles, write_csv  # noqa: E402
from sbmc_g1 import read_rows as read_results  # noqa: E402
from sbmc_tts import RESULTS_COLUMNS_2  # noqa: E402

CONFIGS = ("warp_rows", "tile_small", "tile_large")  # kSbBitsConfigs, src/gpu/sb_bits.hpp
WARP_ROWS_MAX_REPLICAS = 32
PAD = 128  # kSbFp32PadMultiple of the engine
STEP_TAGS = {"f12r2_g2": ("g2", "g2"), "f12r2_g4b1": ("g4b1", "g4"),
             "f12r2_g4b2": ("g4b2", "g4")}
CONFIG_TAGS = {f"f12r2_cfg_{name}": (f"cfg_{name}", "g4") for name in CONFIGS}
PRODUCTS = {"g4b1": "popc_b1", "g4b2": "popc_b2", **{f"cfg_{c}": "popc_b1" for c in CONFIGS}}
G4_SERIES = ("g4b1", "g4b2")
ROOF_NAMES = ("dram_read", "l2_read", "popc", "imma")
REPORT_R = (1, 64, 2048)
STEP_FIELDS = ["instance", "n", "series", "replicas", "reps", "t_step_us", "t_step_q1_us",
               "t_step_q3_us", "gops", "bytes_model", "intensity", "ratio_g2"]
CROSS_FIELDS = ["instance", "n", "series", "r_faster", "r_cross", "monotone"]
CONFIG_FIELDS = ["instance", "n", "replicas", *(f"t_{c}_us" for c in CONFIGS), "fastest",
                 "auto", "match"]
REPORT = re.compile(r"(\S+) (\S+) R=(\d+) sbmc_run: g4 call=(\d+) replicas=(\d+) product=(\S+) "
                    r"candidates=(\d+) chosen=(\d+) tuning_ms=(\d+\.\d{3}) algorithm=(\S+)")


def bytes_model(series, n, r):
    p = (n + PAD - 1) // PAD * PAD
    if series == "g2":
        return p * p + 27 * p * r
    if series == "g4b2":
        return p * p / 4 + 4 * p + 27.25 * p * r
    return p * p / 8 + 27.25 * p * r  # g4b1 and the forced configurations (one bit)


def grouped(path, tags):
    """{(instance, n, series, R): [(where, row)]} of a results file with the series of `tags`."""
    groups = defaultdict(list)
    for where, row in read_results(path, RESULTS_COLUMNS_2):
        if row["schema_version"] != "2" or row["algo"] != "dsb" or not row["instance"]:
            raise DataError(f"{where}: expected schema 2, dsb and a nonempty instance")
        if row["run_tag"] not in tags:
            raise DataError(f"{where}: unexpected run_tag {row['run_tag']!r}")
        series, variant = tags[row["run_tag"]]
        if row["variant"] != variant:
            raise DataError(f"{where}: run_tag {row['run_tag']} needs variant {variant}, "
                            f"not {row['variant']!r}")
        for field in ("n", "replicas", "steps", "threads"):
            row[field] = numeric(row, field, where, integer=True, positive=True)
        for field in ("dt", "c0", "t_step_us"):
            row[field] = numeric(row, field, where, positive=True)
        key = (row["instance"], row["n"], series, row["replicas"])
        if groups[key]:
            first = groups[key][0][1]
            for field in ("dt", "c0", "steps"):  # not threads: see the docstring
                if row[field] != first[field]:
                    raise DataError(f"{where}: inconsistent {field} in group {key}")
        groups[key].append((where, row))
    return groups


def paired(groups, key, other_groups, other):
    """The parameters of two compared groups (dt, c0 and steps) must be equal."""
    if other not in other_groups:
        raise DataError(f"{groups[key][0][0]}: missing paired group {other}")
    where, row = groups[key][0]
    for field in ("dt", "c0", "steps"):
        if row[field] != other_groups[other][0][1][field]:
            raise DataError(f"{where}: inconsistent paired {field} (with "
                            f"{other_groups[other][0][0]})")


def summarize_steps(groups):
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
    for key, row in result.items():
        name, n, series, r = key
        if series != "g2":
            other = (name, n, "g2", r)
            paired(groups, key, groups, other)
            row["ratio_g2"] = result[other]["t_step_us"] / row["t_step_us"]
    return result


def crossovers(steps):
    rows = []
    instances = sorted({(row["instance"], row["n"]) for row in steps.values()})
    for name, n in instances:
        for series in G4_SERIES:
            grid = sorted(r for (i, m, s, r) in steps if (i, m, s) == (name, n, series))
            if not grid:
                continue
            t = {r: steps[(name, n, series, r)]["t_step_us"] for r in grid}
            g2 = {r: steps[(name, n, "g2", r)]["t_step_us"] for r in grid}
            wins = [r for r in grid if t[r] < g2[r]]
            cross = ""
            for k in range(len(grid) - 1, -1, -1):
                if t[grid[k]] < g2[grid[k]]:
                    break
                cross = grid[k]
            rows.append(dict(instance=name, n=n, series=series,
                             r_faster=";".join(str(r) for r in wins), r_cross=cross,
                             monotone=1 if wins == grid[:len(wins)] else 0))
    return rows


def read_reports(path, steps_groups, config_groups):
    """{(series, instance, R): [chosen configuration names]} of the g4 reports, checked."""
    tags = {**STEP_TAGS, **CONFIG_TAGS}
    g4 = {(s, i, r): entries for groups in (steps_groups, config_groups)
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
            raise DataError(f"{where}: malformed g4 report")
        tag, name = match.group(1), match.group(2)
        r, call, replicas, candidates, chosen = (int(match.group(k)) for k in (3, 4, 5, 7, 8))
        series = tags.get(tag, ("", ""))[0]
        if series not in PRODUCTS:
            raise DataError(f"{where}: {tag!r} is not a g4 series")
        key = (series, name, r)
        if key not in g4:
            raise DataError(f"{where}: no rows of {tag} {name} R={r}")
        if replicas != r or call != len(reports[key]) + 1:
            raise DataError(f"{where}: replicas or call out of order")
        if match.group(6) != PRODUCTS[series]:
            raise DataError(f"{where}: product {match.group(6)} differs from {PRODUCTS[series]} "
                            f"of {tag}")
        if not 0 <= chosen < len(CONFIGS) or match.group(10) != CONFIGS[chosen]:
            raise DataError(f"{where}: chosen {chosen} and algorithm {match.group(10)} disagree")
        if series.startswith("cfg_") and (CONFIGS[chosen] != series[4:] or candidates != 1):
            raise DataError(f"{where}: chosen {CONFIGS[chosen]} (candidates {candidates}) "
                            f"differs from the forced configuration {series[4:]}")
        reports[key].append(CONFIGS[chosen])
    for key, entries in g4.items():
        if len(reports.get(key, [])) < len(entries):
            raise DataError(f"{path}:1: {len(reports.get(key, []))} reports for {key}, "
                            f"{len(entries)} repetitions")
    return reports


def summarize_configs(path, config_groups, steps_groups, reports):
    times = {key: quartiles([row["t_step_us"] for _, row in entries])[0]
             for key, entries in config_groups.items()}
    rows = []
    for name, n, r in sorted({(i, m, r) for (i, m, _, r) in config_groups}):
        row = dict(instance=name, n=n, replicas=r)
        present = {}
        for config in CONFIGS:
            key = (name, n, f"cfg_{config}", r)
            row[f"t_{config}_us"] = times.get(key, "")
            if key in times:
                present[config] = times[key]
                paired(config_groups, key, steps_groups, (name, n, "g4b1", r))
            elif config != "warp_rows" or r <= WARP_ROWS_MAX_REPLICAS:
                raise DataError(f"{path}:1: missing configuration {config} for {name} R={r}")
        if "warp_rows" in present and r > WARP_ROWS_MAX_REPLICAS:
            where = config_groups[(name, n, "cfg_warp_rows", r)][0][0]
            raise DataError(f"{where}: warp_rows with R={r} > {WARP_ROWS_MAX_REPLICAS}")
        fastest = min(present, key=lambda c: (present[c], CONFIGS.index(c)))
        reps = len(steps_groups[(name, n, "g4b1", r)])
        chosen = set(reports[("g4b1", name, r)][-reps:])
        auto = chosen.pop() if len(chosen) == 1 else "mixed"
        row.update(fastest=fastest, auto=auto, match=1 if auto == fastest else 0)
        rows.append(row)
    return rows


def read_roofs(path):
    """The roofs of ROOF_NAMES with roofs_of of sbmc_micro (its table restricted to them: the
    campaign runs only bandwidth and compute, without pcie and launch)."""
    rows = sbmc_micro.read_rows(path, sbmc_micro.MICRO_COLUMNS, "micro schema 1")
    table = sbmc_micro.ROOFS
    sbmc_micro.ROOFS = [roof for roof in table if roof[0] in ROOF_NAMES]
    try:
        roofs = sbmc_micro.roofs_of(rows)
    except sbmc_micro.DataError as exc:
        raise DataError(f"{path}: {exc}") from exc
    finally:
        sbmc_micro.ROOFS = table
    return {roof.name: roof for roof in roofs}


def bands(rows):
    """The fastest configuration per band of consecutive R: 'name R=a-b' items."""
    result = []
    for row in rows:
        if result and result[-1][0] == row["fastest"]:
            result[-1][2] = row["replicas"]
        else:
            result.append([row["fastest"], row["replicas"], row["replicas"]])
    return ", ".join(f"{name} R={a}" + (f"-{b}" if b != a else "") for name, a, b in result)


def analysis_lines(steps, cross, configs, roofs):
    def roof(name):
        value = roofs[name]
        text = f"{name}={value.value:.6g} {value.unit}"
        return text + (f" at {value.mhz:.6g} MHz" if value.mhz else "")

    lines = ["ROOFS " + " ".join(roof(name) for name in ROOF_NAMES)]
    instances = sorted({(row["instance"], row["n"]) for row in steps.values()})
    for name, n in instances:
        parts = [f"{c['series']} r_faster={c['r_faster'] or 'none'} "
                 f"r_cross={c['r_cross'] or 'none'} monotone={c['monotone']}"
                 for c in cross if (c["instance"], c["n"]) == (name, n)]
        lines.append(f"CROSS {name} N={n}: " + ("; ".join(parts) or "no g4 series"))
    for name, n in instances:
        parts = []
        for r in REPORT_R:
            items = []
            for series in ("g2", *G4_SERIES):
                row = steps.get((name, n, series, r))
                if row is not None:
                    ratio = f" (x{row['ratio_g2']:.3g})" if series != "g2" else ""
                    items.append(f"{series}={row['t_step_us']:.6g} us{ratio}")
            parts.append(f"R={r} " + (" ".join(items) or "n/a"))
        lines.append(f"STEP {name} N={n}: " + "; ".join(parts))
    dense = [(n, name) for name, n in instances
             if any(key[:3] == (name, n, "g4b1") for key in steps)]
    if dense:
        n, name = max(dense)
        g4b1, g2 = steps.get((name, n, "g4b1", 2048)), steps.get((name, n, "g2", 2048))
        lines.append(f"FRACTION {name} R=2048: g4b1/popc="
                     + (f"{g4b1['gops'] / roofs['popc'].value:.4g}" if g4b1 else "n/a")
                     + " g2/imma="
                     + (f"{g2['gops'] / roofs['imma'].value:.4g}" if g2 else "n/a"))
    for name in sorted({row["instance"] for row in configs}):
        rows = [row for row in configs if row["instance"] == name]
        lines.append(f"CONFIGS {name}: match {sum(row['match'] for row in rows)}/{len(rows)} R; "
                     f"fastest {bands(rows)}")
    return lines if len(lines) <= 16 else lines[:15] + ["; ".join(lines[15:])]


def plots(out, steps, configs, roofs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    instances = sorted({(row["instance"], row["n"]) for row in steps.values()})

    def series_points(name, n, series, field="t_step_us"):
        points = sorted((r, row[field]) for (i, m, s, r), row in steps.items()
                        if (i, m, s) == (name, n, series))
        return [p[0] for p in points], [p[1] for p in points]

    def finish(fig, ax, filename, legend=True):
        for axis in ax if isinstance(ax, (list, tuple)) else [ax]:
            axis.grid(True, which="both", alpha=.25)
            if legend:
                axis.legend(fontsize="small")
        fig.tight_layout()
        fig.savefig(out / filename, dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(1, len(instances), figsize=(5 * len(instances), 4.2), squeeze=False)
    for ax, (name, n) in zip(axes[0], instances):
        for series in ("g2", *G4_SERIES):
            x, y = series_points(name, n, series)
            if x:
                ax.loglog(x, y, marker="o", label=series)
        ax.set(title=f"{name} (N={n})", xlabel="Replicas R", ylabel="Step time (us)")
    finish(fig, list(axes[0]), "steps_vs_r.png")

    fig, ax = plt.subplots()
    for name, n in instances:
        for series in G4_SERIES:
            x, y = series_points(name, n, series, "ratio_g2")
            if x:
                ax.semilogx(x, y, marker="o", label=f"{name} {series}")
    ax.axhline(1.0, color="black", linewidth=1)
    ax.set(xlabel="Replicas R", ylabel="t_step G2 / t_step G4 (> 1: G4 faster)")
    finish(fig, ax, "ratio_vs_r.png")

    fig, ax = plt.subplots()
    dense = [(name, n) for name, n in instances
             if any(key[:3] == (name, n, "g4b1") for key in steps)]
    intensities = []
    for name, n in dense:
        for series in ("g2", *G4_SERIES):
            rows = sorted((row for (i, m, s, _), row in steps.items() if (i, m, s) ==
                           (name, n, series)), key=lambda row: row["replicas"])
            if rows:
                intensities += [row["intensity"] for row in rows]
                ax.loglog([row["intensity"] for row in rows], [row["gops"] for row in rows],
                          "o-", markersize=3, label=f"{name} {series}")
    if intensities:
        x = [min(intensities) / 2, max(intensities) * 2]
        for name, style in (("dram_read", "--"), ("l2_read", "-.")):
            ax.loglog(x, [roofs[name].value * i for i in x], style, label=f"{name} roof")
        for name, color in (("popc", "tab:olive"), ("imma", "tab:gray")):
            ax.axhline(roofs[name].value, linestyle=":", color=color, label=f"{name} roof")
    ax.set(xlabel="Arithmetic intensity (op/byte)", ylabel="Throughput (Gop/s)")
    finish(fig, ax, "roofline.png")

    names = sorted({(row["instance"], row["n"]) for row in configs})
    fig, axes = plt.subplots(1, max(1, len(names)), figsize=(5.5 * max(1, len(names)), 4.2),
                             squeeze=False)
    for ax, (name, n) in zip(axes[0], names):
        rows = [row for row in configs if (row["instance"], row["n"]) == (name, n)]
        for config in CONFIGS:
            points = [(row["replicas"], row[f"t_{config}_us"]) for row in rows
                      if row[f"t_{config}_us"] != ""]
            if points:
                ax.loglog(*zip(*points), marker="o", label=f"{config} (forced)")
        x, y = series_points(name, n, "g4b1")
        if x:
            ax.loglog(x, y, "k--", marker="x", label="auto (g4b1)")
        ax.set(title=f"{name} (N={n})", xlabel="Replicas R", ylabel="Step time (us)")
    finish(fig, list(axes[0]), "configs_vs_r.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    analyze = parser.add_subparsers(dest="command", required=True).add_parser("analyze")
    for flag in ("steps", "configs", "micro", "algorithms", "out"):
        analyze.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    try:
        steps_groups = grouped(args.steps, STEP_TAGS)
        config_groups = grouped(args.configs, CONFIG_TAGS)
        roofs = read_roofs(args.micro)
        reports = read_reports(args.algorithms, steps_groups, config_groups)
        steps = summarize_steps(steps_groups)
        cross = crossovers(steps)
        configs = summarize_configs(args.configs, config_groups, steps_groups, reports)
        (args.out / "plots").mkdir(parents=True, exist_ok=True)
        plots(args.out / "plots", steps, configs, roofs)
        write_csv(args.out / "g4_steps_summary.csv", STEP_FIELDS, list(steps.values()))
        write_csv(args.out / "g4_crossover.csv", CROSS_FIELDS, cross)
        write_csv(args.out / "g4_configs.csv", CONFIG_FIELDS, configs)
        (args.out / "analysis.txt").write_text(
            "\n".join(analysis_lines(steps, cross, configs, roofs)) + "\n", encoding="utf-8")
    except (DataError, sbmc_micro.DataError, OSError, ImportError) as exc:
        print(f"sbmc_g4: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
