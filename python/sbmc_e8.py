#!/usr/bin/env python3
"""sbmc_e8: the analysis of E8, do reduced precisions worsen bSB? (reference document, 8.4, 14.2).

Usage (from the repository root, or with --root):
  python3 python/sbmc_e8.py analyze [--root R] [--bootstrap B] [--seed S]

Inputs, fixed paths: the four evaluation campaigns bench/configs/f18_e8_<p>.toml (p = fp32,
tf32, fp16, bf16; G6 with K = eval_every = 50 on G22, G63 and G55, with the relative parameters
chosen in FP32 on G23, G58 and G60 by python/sbmc_e2.py, results/f18/e8/tune/selected.csv), that
selection, the one of phase 11 (results/f11/e2/selected.csv: dSB with G2 and SA with C2) and the
dense timings results/f18/e8/timing/timing.csv written by scripts/laptop/f18r2.sh.

Statistics: those of python/sbmc_e2.py for every instance, precision and level f in {1000, 995,
990} (successes from the replica files, P_s with Wilson, T_batch, TTS99 with Wilson and
bootstrap), plus the time per step (median of t_run_ms / steps). Against FP32 (the precision
under test first): the difference of P_s with the hybrid Newcombe interval from the two Wilson
intervals; the ratio of TTS99 with ratio_interval of python/sbmc_e3.py; z and the two-sample
Kolmogorov-Smirnov D with D_crit of python/sbmc_dwave.py on the best cuts of all replicas;
speedup = FP32 time per step / time per step. common_level = 1 in the row of the most severe
level where all four precisions have P_s > 0; the plots use it. An evaluation instance whose
tuning instance has no selection ("none") is left out, with a line on stdout. Dense timings:
the median ms per step, 2 N_pad^2 R / t operations per second (N_pad = n rounded up to 128) and,
with R = 1, the bytes of J (4, 2 or 1 per element) per second.

Files in results/f18/e8: e8_summary.csv (the columns of e2_summary.csv plus precision,
eval_every, ms_per_step), e8_compare.csv, e8_bsb_dsb.csv (the selected rows of bSB, dSB and SA on
each tuning instance side by side: G6 FP32 against G2 INT8, same R and repetitions), e8_timing.csv
and plots/p_s, plots/tts99, plots/timing (PDF and PNG). Lines on stdout: "E8 <instance>
<precision> level=<f> p_s=<x> tts99_ms=<x> ms_per_step=<x> ratio_vs_fp32=<x>" at the common level
("none" without one), then "E8_DONE". Exit status: 0 success; 1 error in the data; 2 error of
the command line. Standard library, NumPy and matplotlib; pure functions newcombe, ops_per_s and
bandwidth.
"""
from __future__ import annotations

import csv
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sbmc_campaign as sc  # noqa: E402
import sbmc_dwave as dw  # noqa: E402
import sbmc_e2 as e2  # noqa: E402
from sbmc_e3 import ratio_interval  # noqa: E402

OUTPUT = Path("results/f18/e8")
PRECISIONS = ("fp32", "tf32", "fp16", "bf16")
WIDTH = {"g6-fp32": 4, "g6-tf32": 4, "g6-fp16": 2, "g6-bf16": 2, "g1": 4, "g2": 1}
COMPARE = ["instance", "precision", "level_permille", "common_level", "delta_p_s",
           "delta_p_s_lo", "delta_p_s_hi", "tts99_ratio", "tts99_ratio_lo", "tts99_ratio_hi",
           "z", "D", "D_crit", "speedup_vs_fp32"]
FIELDS = ["level_permille", "config_id", "p_s", "p_s_lo", "p_s_hi", "tts99_ms",
          "tts99_lo_ms", "tts99_hi_ms", "tts99_boot_lo_ms", "tts99_boot_hi_ms"]
TIMING = ["n", "variant", "R", "ms_per_step", "algorithm", "n_pad", "ops_per_s", "bandwidth_B_s"]


def newcombe(p1, l1, u1, p2, l2, u2):
    """Difference and hybrid Newcombe limits from two Wilson intervals."""
    d = p1 - p2
    return d, d - math.hypot(p1 - l1, u2 - p2), d + math.hypot(u1 - p1, p2 - l2)


def padded(n):
    return (n + 127) // 128 * 128


def ops_per_s(n, r, ms_per_step):
    return 2 * padded(n) ** 2 * r * 1000 / ms_per_step


def bandwidth(n, variant, ms_per_step):
    """J bytes per second for R=1, including the zero padding."""
    return WIDTH[variant] * padded(n) ** 2 * 1000 / ms_per_step


def timings(path):
    groups = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            n, v, r = int(row["n"]), row["variant"], int(row["R"])
            ms = float(row["ms_per_step"])
            if v not in WIDTH or min(n, r) < 1 or not math.isfinite(ms) or ms <= 0:
                raise sc.DataError(f"{path}: invalid timing for {n} {v} R={r}")
            groups.setdefault((n, v, r), []).append((ms, row["algorithm"]))
    if not groups:
        raise sc.DataError(f"{path}: missing dense timings")
    out = []
    for (n, v, r), runs in sorted(groups.items()):
        ms = statistics.median(t for t, _ in runs)
        out.append([n, v, r, ms, runs[0][1], padded(n), ops_per_s(n, r, ms),
                    bandwidth(n, v, ms) if r == 1 else ""])
    return out


def selections(root):
    """Compare the original selected rows at their own levels, including 'none'."""
    selected = sc.read_selection(root / OUTPUT / "tune/selected.csv")
    old = sc.read_selection(root / "results/f11/e2/selected.csv")
    columns = ["tuning_instance", "evaluation_instance"]
    columns += [f"{m}_{f}" for m in ("bsb", "dsb", "sa") for f in FIELDS] + ["note"]
    rows = []
    for b in selected:
        if b["method"] != "bsb":
            continue
        instance = b["tuning_instance"]
        pair = [instance, b["evaluation_instance"]]
        for method in ("bsb", "dsb", "sa"):
            source = selected if method == "bsb" else old
            matches = [r for r in source if r["method"] == method
                       and r["tuning_instance"] == instance]
            if len(matches) != 1 or matches[0]["evaluation_instance"] != b["evaluation_instance"]:
                raise sc.DataError(f"{instance}: missing or inconsistent selection for {method}")
            pair.extend(matches[0][key] for key in FIELDS)
        rows.append(pair + ["dSB: G2 INT8; bSB: G6 FP32; stessa R, stesse ripetizioni"])
    if not rows:
        raise sc.DataError("no bSB tuning rows")
    return columns, rows


def step(m):
    return statistics.median(row.t_batch / m.config.steps for row in m.rows)


def read_campaigns(root, bootstrap, seed):
    points, summary = {}, []
    for precision in PRECISIONS:
        campaign = sc.load_campaign(root / f"bench/configs/f18_e8_{precision}.toml")
        configs = sc.expand_configs(campaign, root)
        targets = e2.campaign_targets(campaign, configs, root, "E8")
        if len(configs) != len(campaign.instances) and precision == PRECISIONS[0]:
            seen = {c.instance.id for c in configs}
            for missing in (i.id for i in campaign.instances if i.id not in seen):
                print(f"E8 {missing} all level=none (no tuning selection, left out)")
        for m in e2.measure(configs, campaign, root, targets, bootstrap, seed):
            c = m.config
            name = c.instance.id
            if (c.method != "bsb" or c.variant != "g6-" + precision or c.eval_every != 50
                    or any(row.values["variant"] != c.variant or row.values["algo"] != "bsb"
                           or row.values["instance"] != name or row.values["eval_every"] != "50"
                           or int(row.values["steps"]) != c.steps for row in m.rows)):
                raise sc.DataError(f"{name} {precision}: unexpected campaign or result metadata")
            if precision in points.setdefault(name, {}):
                raise sc.DataError(f"{name} {precision}: duplicate configuration")
            points[name][precision] = m
            for row in e2.summary_rows([m], targets):
                summary.append(row + [precision, c.eval_every, sc.number(step(m))])
    if not points:
        raise sc.DataError("no selected bSB configurations for evaluation")
    return points, summary


def common_level(group):
    return next((k for k in e2.LEVELS if all(m.levels[k].p_s > 0 for m in group.values())), None)


def compare(points):
    rows = []
    for name, group in points.items():
        if set(group) != set(PRECISIONS):
            raise sc.DataError(f"{name}: expected four precisions")
        ref = group["fp32"]
        key = common_level(group)
        samples = {p: [cut for row in m.rows for cut in row.replica_cuts]
                   for p, m in group.items()}
        y = samples["fp32"]
        for p, m in group.items():
            x = samples[p]
            if (m.config.id != ref.config.id or len(x) != len(y) or len(x) < 2
                    or not math.isfinite(step(m)) or step(m) <= 0
                    or m.levels[1000].value != ref.levels[1000].value
                    or m.first("replicas") != ref.first("replicas")
                    or m.first("seed") != ref.first("seed")):
                raise sc.DataError(f"{name}: incompatible runs or invalid times")
            stats = dw.z_score(x, y), dw.ks_statistic(x, y), dw.ks_critical(len(x), len(y))
            for k in e2.LEVELS:
                a, b = m.levels[k], ref.levels[k]
                delta = newcombe(a.p_s, a.p_s_lo, a.p_s_hi, b.p_s, b.p_s_lo, b.p_s_hi)
                ratio = ratio_interval((a.tts99, a.tts99_lo, a.tts99_hi),
                                       (b.tts99, b.tts99_lo, b.tts99_hi))
                values = (*delta, *ratio, *stats, step(ref) / step(m))
                rows.append([name, p, k, int(k == key), *map(sc.number, values)])
                if k == key:
                    print(f"E8 {name} {p} level={k} p_s={a.p_s:.8g} tts99_ms={a.tts99:.8g} "
                          f"ms_per_step={step(m):.8g} ratio_vs_fp32={ratio[0]:.8g}")
            if key is None:
                print(f"E8 {name} {p} level=none p_s=none tts99_ms=none "
                      f"ms_per_step={step(m):.8g} ratio_vs_fp32=none")
    return rows


def quality_plots(folder, points):
    plt = e2.pyplot()
    for metric, label in (("p_s", "Success probability"), ("tts99", "TTS99 (ms)")):
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ticks, any_data = [], False
        for i, (name, group) in enumerate(points.items()):
            k = common_level(group)
            ticks.append(f"{name}\n{k / 10:g}%" if k else f"{name}\nNo common level")
            if k is None:
                continue
            for j, p in enumerate(PRECISIONS):
                level = group[p].levels[k]
                value = getattr(level, metric)
                lo, hi = getattr(level, metric + "_lo"), getattr(level, metric + "_hi")
                ax.errorbar(i + (j - 1.5) * 0.15, value,
                            yerr=[[max(0, value - lo)], [max(0, (hi or value) - value)]],
                            fmt="o", capsize=4, color=f"C{j}",
                            label=None if any_data else p.upper())
            any_data = True
        if any_data:
            ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1))
        if metric == "tts99":
            ax.set_yscale("log")
            if not any_data:
                ax.set_ylim(1, 10)
        else:
            # A fixed [0, 1] scale can hide the entire interval on difficult graphs.
            if any_data:
                ax.set_ylim(bottom=0, top=min(1.02, ax.get_ylim()[1]))
            else:
                ax.set_ylim(0, 1)
        ax.set_xticks(range(len(ticks)), ticks)
        ax.set_xlim(-0.5, len(ticks) - 0.5)
        ax.set_ylabel(label)
        ax.set_xlabel("G-set instance and strictest common target level (K = 50)")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        e2.save_figure(fig, folder / metric)


def timing_plot(folder, table):
    plt = e2.pyplot()
    sizes = sorted({row[0] for row in table})
    fig, axes = plt.subplots(1, len(sizes), figsize=(5.6 * len(sizes), 4.5), squeeze=False)
    for n, ax in zip(sizes, axes[0]):
        for i, v in enumerate(WIDTH):
            data = [(r, t) for size, variant, r, t, *_ in table if size == n and variant == v]
            if data:
                ax.loglog(*zip(*data), marker="o", label=v, color=f"C{i}")
        ax.set_title(f"Dense n = {n}")
        ax.set_xlabel("Replicas")
        ax.set_ylabel("Median ms per step")
        ax.grid(True, which="both", alpha=0.2)
        ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    e2.save_figure(fig, folder / "timing")


def analyze(root, bootstrap, seed):
    out = root / OUTPUT
    columns, tuning = selections(root)
    table = timings(out / "timing/timing.csv")
    points, summary = read_campaigns(root, bootstrap, seed)
    comparisons = compare(points)
    fields = e2.SUMMARY_COLUMNS + ["precision", "eval_every", "ms_per_step"]
    sc.write_csv(out / "e8_summary.csv", fields, summary)
    sc.write_csv(out / "e8_compare.csv", COMPARE, comparisons)
    sc.write_csv(out / "e8_bsb_dsb.csv", columns, tuning)
    sc.write_csv(out / "e8_timing.csv", TIMING, table)
    quality_plots(out / "plots", points)
    timing_plot(out / "plots", table)
    print("E8_DONE")
    return sc.EXIT_OK


def main(argv=None):
    parser = e2.Parser(prog="sbmc_e8", description="Analyze the E8 precision campaigns.")
    parser.add_argument("--root", type=Path, default=Path("."))
    sub = parser.add_subparsers(dest="command", required=True).add_parser("analyze")
    sub.add_argument("--root", dest="analysis_root", type=Path)
    sub.add_argument("--bootstrap", type=int, default=1000)
    sub.add_argument("--seed", type=int, default=1)
    try:
        args = parser.parse_args(argv)
        if args.bootstrap != 0 and args.bootstrap < 1000:
            raise sc.UsageError("--bootstrap must be 0 or at least 1000")
        if args.seed < 0:
            raise sc.UsageError("--seed must be nonnegative")
        return analyze((args.analysis_root or args.root).resolve(), args.bootstrap, args.seed)
    except sc.UsageError as error:
        print(f"sbmc_e8: {error}", file=sys.stderr)
        return sc.EXIT_USAGE
    except (sc.DataError, OSError, ValueError, KeyError, TypeError, ImportError) as error:
        print(f"sbmc_e8: {error}", file=sys.stderr)
        return sc.EXIT_DATA


if __name__ == "__main__":
    sys.exit(main())
