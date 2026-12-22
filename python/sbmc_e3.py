#!/usr/bin/env python3
"""sbmc_e3: the analysis of E3 (reference document, 14.2): on the CPU, dSB (C1) against SA (C2)
(phase 07) and, from phase 21, on the CPU and the GPU with several methods per algorithm.

Usage (from the repository root, or with --root):
  python3 python/sbmc_e3.py analyze CONFIG [--bootstrap B] [--seed S]

Two kinds of campaign (is_pair_campaign): the methods sa and dsb alone, none of the keys of
F21-C2 (bench/configs/f07_e3.toml): the analysis below, with its files and lines unchanged; any
other campaign (bench/configs/f21_e3.toml): the analysis of "Several methods per algorithm" at
the end of this text.

CONFIG is the campaign of E3 (bench/configs/f07_e3.toml): on every evaluation instance, each
method with the relative parameters chosen by E2 on the tuning instance of its family (the
selection of the campaign, results/f07/e2/selected.csv) and the steps of the grid of E2 of the
family.
The statistics of a configuration are those of python/sbmc_e2.py (the functions of
python/sbmc_tts.py), with the same seeds of the bootstrap ([S, index of the configuration in the
campaign, index of the level]). Files, in the output folder of the campaign:

- e3_summary.csv: as e2_summary.csv, one row per instance, method, steps and level;
- e3_tts.csv, the main table, one row per instance and level f in {1000, 995, 990}: for each
  method (prefix sb_ for dSB, sa_ for SA) the TTS99 at the configuration with the steps chosen in
  E2 (transfer, without tuning on the evaluation instance), its Wilson and bootstrap intervals,
  and the minimum over the steps with the steps that give it; the ratio SA/SB of the TTS99
  at the transferred configuration with the conservative interval [lo_SA / hi_SB, hi_SA / lo_SB]
  from the Wilson bounds of TTS99; common_level = 1 in the row of the most severe level where
  both methods, at the transferred configuration, have P_s > 0; note: the note of the instance in
  the campaign (for K2000 "preliminary target (one source)") and the methods without a selection;
- quality_equal_time.csv: per instance and method the points of the steps ("point": median
  of t_run_ms over the repetitions, median of the mean cuts, median of the best cuts); the
  budgets B of the intersection of the time ranges of the two methods, [max of the minima, min of
  the maxima], its ends and their geometric mean ("budget": the mean cut and the best cut of each
  method interpolated linearly in ln t between the two consecutive points that contain B, no
  extrapolation); an empty intersection gives one row "no_overlap" for the instance;
- plots/tts_bars_<f>.pdf and .png, for every level (plot 1 of section 14.5: bars per instance and
  method, log y, Wilson error bars, undefined values marked), and plots/quality_time_<instance>
  (plot 2: mean cut and best cut against the median of t_run_ms, log x, the two methods, the
  target as a horizontal line).

Lines on stdout: "E3 <instance> level=<f> tts_sb_ms=<x> tts_sa_ms=<x> ratio_sa_sb=<x>" for every
row of e3_tts.csv ("none" when undefined), then "E3_DONE". Exit status: 0 success; 1 error in the
data; 2 error of the command line or of the configuration. Messages on stderr start with
"sbmc_e3: ". Standard library, NumPy and matplotlib (Agg backend); importable as a module (pure
functions: interpolate, budgets, ratio_interval, common_level).

Several methods per algorithm (F21-C2). The methods are those of the campaign (the key id is free,
the algorithm is the key algo), all with a selection of E2 (the transferred configuration: the
relative parameters and the steps of the selected row of its file). The role of a method follows
from its keys: reference = a table of steps (a grid) and an integer replicas; variant = steps
"selected" and an integer replicas; tts_r = an array replicas (steps "selected"). The platform is
cpu for the variants c1, c2, c4 and gpu for g*. The key compare gives, on every instance, the
method whose replicas are compared (the indicated one, or the only one of the list with
configurations there; two of them is an error). The steps of the selection must be among those of
the grid of a reference, else the analysis stops. Files, in the output folder of the campaign:

- e3_summary.csv: the columns of e2_summary.csv, one row per configuration and level, all methods
  (method is the id of the method);
- e3_tts.csv: one row per instance, level and method (reference or variant) at the transferred
  configuration: the instance, its tuning instance, the level, the target; method, algo, variant,
  platform, role, compare_with, config_id, steps, replicas; P_s with its Wilson interval, T_batch,
  TTS99 with its Wilson and bootstrap intervals; for a reference min_tts99_ms and min_steps (the
  minimum over its grid); note (the note of the instance and the methods without a selection);
- e3_ratios.csv: one row per instance and level with four groups: dsb_gpu (the smallest TTS99 at
  the transferred configuration among the dSB methods on the GPU, references and variants),
  dsb_cpu (c1, c4), sa_cpu (c2), sa_gpu (g8); of each: the method, its steps, TTS99 and its Wilson
  limits; the ratios sa_cpu/dsb_gpu, sa_gpu/dsb_gpu, sa_cpu/dsb_cpu and sa_best/dsb_best (best: the
  smaller of the two groups of the algorithm) with the conservative interval of ratio_interval;
  the same columns with the prefix min_ on the minima of the grids of the references alone; and
  common_level = 1 in the row of the most severe level where sa_best and dsb_best are defined;
- e3_variants.csv: one row per instance and method with compare: the compared method, the
  configurations in common (the same id without the suffix _R<R>), at the transferred
  configuration the batch times of the two, their ratio (speedup = compared / method) and the
  ratio per replica (the batches have the replicas of their own R); the replicas compared (the
  global indices present in both replica files, over all the common configurations), the number
  of those with another best_cut, best_step or final_cut (mismatches), equal (1 when there is at
  least one replica compared and no mismatch), the first index and configuration that differ;
- e3_tts_r.csv: one row per instance, method with an array of replicas, R and level: P_s with its
  Wilson interval, T_batch, TTS99 and its intervals;
- quality_equal_time.csv: per instance the points of every reference method ("point": median of
  t_run_ms, of the mean cuts and of the best cuts of the steps), the budgets of the intersection
  of their time ranges, [max of the minima, min of the maxima], its ends and geometric mean
  ("budget" min, geomean, max; "no_overlap" when it is empty), and the fixed budget of phase 11,
  60000 ms ("fixed"): for each method the mean and best cut interpolated in ln t (empty outside
  its range) and p1000, p995, p990, the probability of success within the budget B, the maximum
  over the configurations with T_batch <= B of 1 - (1 - P_s)^(R * floor(B / T_batch));
- plots/tts_bars_<f> (the four groups per instance, log y, Wilson error bars),
  plots/quality_time_<instance> (mean and best cut of the references against time) and
  plots/tts_r_<instance> (TTS99 against R, one panel per level), for the instances that have them.

Lines on stdout: "E3 <instance> level=<f> dsb_gpu=<ms|none> dsb_cpu=<..> sa_cpu=<..> sa_gpu=<..>
sa_cpu/dsb_gpu=<x|none> common=<0|1>" for every row of e3_ratios.csv, "E3_EQUAL <instance>
<method> compare=<method> configs=<n> replicas=<n> equal=<0|1>" for every row of e3_variants.csv
with a compared method, then "E3_DONE". The statistics and the seeds of the bootstrap are those of
python/sbmc_e2.py.
"""

from __future__ import annotations

import csv
import math
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:  # the sibling modules, also under python -I
    sys.path.insert(0, _HERE)

import sbmc_campaign as sc  # noqa: E402
import sbmc_e2  # noqa: E402

PROG = "sbmc_e3"
LEVELS = sbmc_e2.LEVELS
METHOD_PREFIX = {"dsb": "sb", "sa": "sa"}
TTS_COLUMNS = ["instance", "tuning_instance", "level_permille", "level_value", "target",
               "target_source"]
for _prefix in ("sb", "sa"):
    TTS_COLUMNS += [f"{_prefix}_{c}" for c in (
        "config_id", "steps", "p_s", "p_s_lo", "p_s_hi", "t_batch_ms", "tts99_ms", "tts99_lo_ms",
        "tts99_hi_ms", "tts99_boot_lo_ms", "tts99_boot_hi_ms", "min_tts99_ms", "min_steps")]
TTS_COLUMNS += ["ratio_sa_sb", "ratio_sa_sb_lo", "ratio_sa_sb_hi", "common_level", "note"]
QUALITY_COLUMNS = ["instance", "kind", "method", "steps", "budget", "t_ms", "mean_cut",
                   "best_cut", "note"]


# --- Pure functions -------------------------------------------------------------------------


def interpolate(points: Sequence[tuple[float, float]], t: float) -> float | None:
    """The value at t, linear in ln t between the two consecutive points (sorted by time) that
    contain t; None outside [first time, last time] (no extrapolation)."""
    pts = sorted(points)
    if not pts or t < pts[0][0] or t > pts[-1][0]:
        return None
    for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
        if t0 <= t <= t1:
            if t1 == t0:
                return v0
            x = (math.log(t) - math.log(t0)) / (math.log(t1) - math.log(t0))
            return v0 + x * (v1 - v0)
    return pts[0][1]  # a single point, t equal to its time


def budgets(times_a: Sequence[float], times_b: Sequence[float]) -> tuple[float, float,
                                                                         float] | None:
    """The ends of [max of the minima, min of the maxima] and their geometric mean; None when the
    intersection of the two time ranges is empty."""
    if not times_a or not times_b:
        return None
    lo, hi = max(min(times_a), min(times_b)), min(max(times_a), max(times_b))
    if lo > hi:
        return None
    return lo, math.sqrt(lo * hi), hi


def ratio_interval(sa: tuple[float | None, float | None, float | None],
                   sb: tuple[float | None, float | None, float | None]
                   ) -> tuple[float | None, float | None, float | None]:
    """The ratio SA/SB of two TTS99 and its conservative interval [lo_SA / hi_SB, hi_SA / lo_SB].

    Each argument is (TTS99, lower bound, upper bound), None for an undefined TTS99 or an
    infinite upper bound; the ratio is undefined when one of the TTS99 is.
    """
    tts_sa, lo_sa, hi_sa = sa
    tts_sb, lo_sb, hi_sb = sb
    if tts_sa is None or tts_sb is None:
        return None, None, None
    assert lo_sa is not None and lo_sb is not None
    low = 0.0 if hi_sb is None else lo_sa / hi_sb
    high = math.inf if hi_sa is None else hi_sa / lo_sb
    return tts_sa / tts_sb, low, high


def common_level(p_s: dict[int, tuple[float | None, float | None]]) -> int | None:
    """The most severe level where both methods have P_s > 0 (p_s: level -> (P_s of SB, P_s of
    SA), None for a method without configuration)."""
    for permille in LEVELS:
        sb, sa = p_s.get(permille, (None, None))
        if sb is not None and sa is not None and sb > 0 and sa > 0:
            return permille
    return None


# --- Analysis -------------------------------------------------------------------------------


Transfer = dict[tuple[str, str], tuple[str, int]]
Points = dict[str, dict[str, list[tuple[float, float, float]]]]


def transferred_steps(campaign: sc.Campaign, root: Path) -> Transfer:
    """(instance, method id) -> (tuning instance, steps of the configuration chosen in E2), for the
    methods with a selection (the rows of their algorithm, in one file or in one of several:
    sc.selected_row) on the instances where they run; "none" gives no entry."""
    out = {}
    cache: dict[str, list[dict[str, str]]] = {}
    for method in campaign.methods:
        if not method.selection:
            continue
        for instance in campaign.instances:
            if not method.runs_on(instance.id):
                continue
            row, _ = sc.selected_row(method, instance.id, root, cache)
            if row["config_id"] != "none":
                out[(instance.id, method.id)] = (row["tuning_instance"], int(row["steps"]))
    return out


def tts_rows(campaign: sc.Campaign, measured: list[sbmc_e2.Measured],
             targets: dict[str, sbmc_e2.Target], transfer: Transfer,
             skipped: list[sc.Skipped]) -> list[dict[str, str]]:
    num = sc.number
    rows = []
    for instance in campaign.instances:
        target = targets[instance.id]
        per_method = {m: [x for x in measured if x.config.instance.id == instance.id
                          and x.config.method == m] for m in METHOD_PREFIX}
        chosen: dict[str, sbmc_e2.Measured | None] = {}
        tuning = ""
        for method in METHOD_PREFIX:
            entry = transfer.get((instance.id, method))
            chosen[method] = None
            if entry is not None:
                tuning = entry[0]
                matches = [x for x in per_method[method] if x.config.steps == entry[1]]
                if len(matches) != 1:
                    raise sc.DataError(f"instance {instance.id}, method {method}: the steps "
                                       f"{entry[1]} chosen in E2 are not among the steps of the "
                                       "campaign")
                chosen[method] = matches[0]
        notes = [instance.note] if instance.note else []
        notes += [f"{s.method}: {s.reason}" for s in skipped if s.instance == instance.id]
        p_s = {}
        for permille in LEVELS:
            p_s[permille] = tuple(None if chosen[m] is None else chosen[m].levels[permille].p_s
                                  for m in ("dsb", "sa"))
        common = common_level(p_s)  # type: ignore[arg-type]
        for permille in LEVELS:
            row = {"instance": instance.id, "tuning_instance": tuning,
                   "level_permille": str(permille),
                   "level_value": str(sc_target_value(permille, target.value)),
                   "target": str(target.value), "target_source": target.source}
            bounds = {}
            for method, prefix in METHOD_PREFIX.items():
                m = chosen[method]
                fields = {c: "" for c in TTS_COLUMNS if c.startswith(prefix + "_")}
                if m is not None:
                    s = m.levels[permille]
                    values = {
                        "config_id": m.config.id, "steps": str(m.config.steps), "p_s": num(s.p_s),
                        "p_s_lo": num(s.p_s_lo), "p_s_hi": num(s.p_s_hi),
                        "t_batch_ms": num(s.t_batch), "tts99_ms": num(s.tts99),
                        "tts99_lo_ms": num(s.tts99_lo), "tts99_hi_ms": num(s.tts99_hi),
                        "tts99_boot_lo_ms": num(s.boot_lo), "tts99_boot_hi_ms": num(s.boot_hi)}
                    fields.update({f"{prefix}_{k}": v for k, v in values.items()})
                    defined = [x for x in per_method[method]
                               if x.levels[permille].tts99 is not None]
                    if defined:
                        best = min(defined, key=lambda x: (x.levels[permille].tts99,
                                                           x.config.index))
                        fields[f"{prefix}_min_tts99_ms"] = num(best.levels[permille].tts99)
                        fields[f"{prefix}_min_steps"] = str(best.config.steps)
                    bounds[method] = (s.tts99, s.tts99_lo, s.tts99_hi)
                else:
                    bounds[method] = (None, None, None)
                row.update(fields)
            ratio, low, high = ratio_interval(bounds["sa"], bounds["dsb"])
            row.update({"ratio_sa_sb": num(ratio), "ratio_sa_sb_lo": num(low),
                        "ratio_sa_sb_hi": num(high),
                        "common_level": "1" if common == permille else "0",
                        "note": "; ".join(notes)})
            rows.append(row)
    return rows


def sc_target_value(permille: int, target: int) -> int:
    return sbmc_e2.sbmc_tts.target_value(permille, target)


def quality_rows(campaign: sc.Campaign,
                 measured: list[sbmc_e2.Measured]) -> tuple[list[list[str]], Points]:
    """The rows of quality_equal_time.csv and the points per instance and method."""
    num = sc.number
    rows: list[list[str]] = []
    points: Points = {}
    for instance in campaign.instances:
        points[instance.id] = {}
        for method in METHOD_PREFIX:
            members = sorted((x for x in measured if x.config.instance.id == instance.id
                              and x.config.method == method), key=lambda x: x.config.steps)
            series = []
            for x in members:
                t = x.median_t_run()
                mean = statistics.median(float(r.mean_cut) for r in x.rows)
                best = statistics.median(r.best_cut for r in x.rows)
                series.append((t, mean, float(best)))
                rows.append([instance.id, "point", method, str(x.config.steps), "", num(t),
                             num(mean), num(best), ""])
            if series:
                points[instance.id][method] = series
        both = points[instance.id]
        span = None
        if len(both) == 2:
            span = budgets([p[0] for p in both["dsb"]], [p[0] for p in both["sa"]])
        if span is None:
            reason = "no overlap" if len(both) == 2 else "no overlap (one method has no points)"
            rows.append([instance.id, "no_overlap", "", "", "", "", "", "", reason])
            continue
        for label, budget in zip(("min", "geomean", "max"), span):
            for method in METHOD_PREFIX:
                series = both[method]
                mean = interpolate([(p[0], p[1]) for p in series], budget)
                best = interpolate([(p[0], p[2]) for p in series], budget)
                rows.append([instance.id, "budget", method, "", label, num(budget), num(mean),
                             num(best), ""])
    return rows, points


def plot_tts_bars(stem: Path, permille: int, rows: list[dict[str, str]]) -> None:
    """Plot 1 of section 14.5: TTS99 per instance and method at one level."""
    plt = sbmc_e2.pyplot()
    fig, ax = plt.subplots(figsize=sbmc_e2.FIGURE_SIZE)
    level_rows = [r for r in rows if r["level_permille"] == str(permille)]
    width = 0.38
    labeled: set[str] = set()
    for j, (method, prefix) in enumerate(METHOD_PREFIX.items()):
        for k, row in enumerate(level_rows):
            x = k + (j - 0.5) * width
            value = row[f"{prefix}_tts99_ms"]
            if value == "":
                ax.text(x, 0.02, f"{method}: undefined", ha="center", va="bottom", fontsize=7,
                        rotation=90, transform=ax.get_xaxis_transform())
                continue
            tts = float(value)
            low = tts - float(row[f"{prefix}_tts99_lo_ms"])
            high_text = row[f"{prefix}_tts99_hi_ms"]
            high = float(high_text) - tts if high_text not in ("", "inf") else 0.0
            ax.bar(x, tts, width, color=f"C{j}", yerr=[[low], [high]], capsize=3,
                   label=None if method in labeled else sbmc_e2.METHOD_LABELS[method])
            labeled.add(method)
            if high_text in ("", "inf"):
                ax.text(x, tts, "upper bound inf", ha="center", va="bottom", fontsize=6)
    if labeled:
        ax.legend()
        ax.set_yscale("log")
    ax.set_xticks(range(len(level_rows)))
    ax.set_xticklabels([r["instance"] for r in level_rows])
    ax.set_ylabel("TTS99 (ms)")
    ax.set_title(f"E3 on the CPU: TTS99 at {permille}/1000 of the target")
    ax.grid(True, axis="y", which="both", alpha=0.3)
    fig.tight_layout()
    sbmc_e2.save_figure(fig, stem)


def plot_quality(stem: Path, instance: str, series: dict[str, list[tuple[float, float, float]]],
                 target: int) -> None:
    """Plot 2 of section 14.5: mean and best cut against the median of t_run_ms."""
    plt = sbmc_e2.pyplot()
    fig, ax = plt.subplots(figsize=sbmc_e2.FIGURE_SIZE)
    for j, method in enumerate(METHOD_PREFIX):
        if method not in series:
            continue
        pts = series[method]
        label = sbmc_e2.METHOD_LABELS[method]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", color=f"C{j}",
                label=f"{label}: mean cut")
        ax.plot([p[0] for p in pts], [p[2] for p in pts], marker="s", linestyle="--",
                color=f"C{j}", label=f"{label}: best cut")
    ax.axhline(target, color="black", linewidth=1, linestyle=":", label=f"target {target}")
    ax.set_xscale("log")
    ax.set_xlabel("median of t_run_ms over the repetitions (ms)")
    ax.set_ylabel("cut")
    ax.set_title(f"E3 on the CPU: quality against time, {instance}")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    sbmc_e2.save_figure(fig, stem)


def analyze_pair(campaign: sc.Campaign, root: Path, bootstrap: int, seed: int) -> int:
    """The campaign of two methods, sa and dsb (phase 07)."""
    skipped: list[sc.Skipped] = []
    configs = sc.expand_configs(campaign, root, skipped)
    targets = sbmc_e2.campaign_targets(campaign, configs, root, "E3")
    measured = sbmc_e2.measure(configs, campaign, root, targets, bootstrap, seed)
    output = root / campaign.output
    sc.write_csv(output / "e3_summary.csv", sbmc_e2.SUMMARY_COLUMNS,
                 sbmc_e2.summary_rows(measured, targets))
    transfer = transferred_steps(campaign, root)
    rows = tts_rows(campaign, measured, targets, transfer, skipped)
    sc.write_csv(output / "e3_tts.csv", TTS_COLUMNS, [[r[c] for c in TTS_COLUMNS] for r in rows])
    quality, points = quality_rows(campaign, measured)
    sc.write_csv(output / "quality_equal_time.csv", QUALITY_COLUMNS, quality)
    for permille in LEVELS:
        plot_tts_bars(output / "plots" / f"tts_bars_{permille}", permille, rows)
    for instance in campaign.instances:
        plot_quality(output / "plots" / f"quality_time_{instance.id}", instance.id,
                     points[instance.id], targets[instance.id].value)
    for r in rows:
        print(f"E3 {r['instance']} level={r['level_permille']} "
              f"tts_sb_ms={r['sb_tts99_ms'] or 'none'} tts_sa_ms={r['sa_tts99_ms'] or 'none'} "
              f"ratio_sa_sb={r['ratio_sa_sb'] or 'none'}")
    print("E3_DONE")
    return sc.EXIT_OK


# --- Several methods of the same algorithm (F21-C2) -----------------------------------------

REFERENCE, VARIANT, TTS_R = "reference", "variant", "tts_r"
GROUPS = (("dsb_gpu", "dsb", "gpu"), ("dsb_cpu", "dsb", "cpu"), ("sa_cpu", "sa", "cpu"),
          ("sa_gpu", "sa", "gpu"))
BEST_GROUPS = (("sa_best", ("sa_cpu", "sa_gpu")), ("dsb_best", ("dsb_gpu", "dsb_cpu")))
RATIOS = (("sa_cpu", "dsb_gpu"), ("sa_gpu", "dsb_gpu"), ("sa_cpu", "dsb_cpu"),
          ("sa_best", "dsb_best"))
GROUP_LABELS = {"dsb_gpu": "dSB GPU", "dsb_cpu": "dSB CPU", "sa_cpu": "SA CPU", "sa_gpu": "SA GPU"}
FIXED_BUDGET_MS = 60000.0  # the budget of phase 11 (D2), in ms
SUFFIX_RE = re.compile(r"_R[0-9]+\Z")
LEVEL_COLUMNS = ["tts99_ms", "tts99_lo_ms", "tts99_hi_ms", "tts99_boot_lo_ms", "tts99_boot_hi_ms"]
TTS_ROW_COLUMNS = [
    "instance", "tuning_instance", "level_permille", "level_value", "target", "target_source",
    "method", "algo", "variant", "platform", "role", "compare_with", "config_id", "steps",
    "replicas", "p_s", "p_s_lo", "p_s_hi", "t_batch_ms", *LEVEL_COLUMNS, "min_tts99_ms",
    "min_steps", "note"]
RATIO_COLUMNS = ["instance", "level_permille", "level_value", "target", "target_source"]
for _prefix in ("", "min_"):
    for _group in [g[0] for g in GROUPS] + [b[0] for b in BEST_GROUPS]:
        RATIO_COLUMNS += [f"{_prefix}{_group}_{c}" for c in (
            "method", "steps", "tts99_ms", "tts99_lo_ms", "tts99_hi_ms")]
    for _a, _b in RATIOS:
        RATIO_COLUMNS += [f"{_prefix}ratio_{_a}_{_b}{_s}" for _s in ("", "_lo", "_hi")]
RATIO_COLUMNS += ["common_level", "note"]
VARIANT_COLUMNS = [
    "instance", "method", "algo", "variant", "role", "compare_with", "compare_variant",
    "common_configs", "config_id", "replicas", "replicas_compare", "t_batch_ms",
    "t_batch_compare_ms", "speedup", "speedup_per_replica", "replicas_compared", "mismatches",
    "equal",
    "first_diff_index", "first_diff_config", "note"]
TTS_R_COLUMNS = [
    "instance", "tuning_instance", "method", "algo", "variant", "platform", "compare_with",
    "config_id", "steps", "replicas", "level_permille", "level_value", "target", "target_source",
    "p_s", "p_s_lo", "p_s_hi", "t_batch_ms", *LEVEL_COLUMNS]
QUALITY_ROW_COLUMNS = ["instance", "kind", "method", "steps", "budget", "t_ms", "mean_cut",
                       "best_cut", "p1000", "p995", "p990", "note"]

Grouped = dict[tuple[str, str], list[sbmc_e2.Measured]]  # (method id, instance id) -> grid order
Pick = tuple[str, int, float, float | None, float | None]  # method, steps, TTS99, lower, upper


@dataclass(frozen=True)
class Role:
    """A method of the campaign and what it is in E3 (inferred from its keys)."""

    method: sc.Method
    role: str  # REFERENCE (a grid of steps), VARIANT (the transferred steps) or TTS_R (R array)
    platform: str  # "cpu" for the variants c*, "gpu" for g*


def method_roles(campaign: sc.Campaign) -> dict[str, Role]:
    roles = {}
    for method in campaign.methods:
        if not method.selection:
            raise sc.DataError(f"method {method.id}: E3 needs a selection, the transferred "
                               "configuration")
        if method.replicas_array:
            if method.steps is not None:
                raise sc.DataError(f"method {method.id}: an array of replicas goes with "
                                   "steps = \"selected\" (role tts_r)")
            role = TTS_R
        else:
            role = REFERENCE if method.steps is not None else VARIANT
        roles[method.id] = Role(method, role, "cpu" if method.variant.startswith("c") else "gpu")
    return roles


def is_pair_campaign(campaign: sc.Campaign) -> bool:
    """The campaign of phase 07: the methods sa and dsb alone, one selection each, none of the
    keys of F21-C2 (its files are those of the analysis of two methods)."""
    return all(m.id == m.algo and len(m.selection) <= 1 and not m.compare
               and not m.replicas_array and not m.replicas and m.reps is None
               and m.warmup is None and m.instances is None for m in campaign.methods)


def group_measured(measured: list[sbmc_e2.Measured]) -> Grouped:
    grouped: Grouped = {}
    for x in measured:
        grouped.setdefault((x.config.method, x.config.instance.id), []).append(x)
    return grouped


def transferred_configs(role: Role, instance: str, transfer: Transfer,
                        grouped: Grouped) -> list[sbmc_e2.Measured]:
    """The configurations of the method on the instance with the steps chosen in E2: one, or one
    for each value of replicas with an array (in the order of the array); none when the method
    has no configuration there."""
    members = grouped.get((role.method.id, instance), [])
    entry = transfer.get((instance, role.method.id))
    if not members or entry is None:
        return []
    matches = [x for x in members if x.config.steps == entry[1]]
    expected = len(role.method.replicas) if role.role == TTS_R else 1
    if len(matches) != expected:
        raise sc.DataError(f"instance {instance}, method {role.method.id}: the steps {entry[1]} "
                           "chosen in E2 are not among the steps of the campaign")
    return matches


def compare_partner(role: Role, instance: str, grouped: Grouped) -> str | None:
    """The method of compare whose replicas are compared on the instance: the only one of the
    list with configurations there; None when there is none."""
    found = [other for other in role.method.compare if grouped.get((other, instance))]
    if len(found) > 1:
        raise sc.DataError(f"instance {instance}, method {role.method.id}: {len(found)} methods "
                           f"of compare have configurations ({', '.join(found)}), one expected")
    return found[0] if found else None


def budget_range(times: Sequence[Sequence[float]]) -> tuple[float, float, float] | None:
    """[max of the minima, min of the maxima] of the time ranges of N methods, with its
    geometric mean in the middle; None when it is empty or there is no method."""
    if not times or any(not t for t in times):
        return None
    lo, hi = max(min(t) for t in times), min(max(t) for t in times)
    if lo > hi:
        return None
    return lo, math.sqrt(lo * hi), hi


def success_within(members: Sequence[sbmc_e2.Measured], budget: float, permille: int
                   ) -> float | None:
    """The probability of at least one success within a time budget B: the maximum over the
    configurations with T_batch <= B of 1 - (1 - P_s)^(R * floor(B / T_batch)), the batches being
    repeated; None when no configuration fits in B."""
    best = None
    for x in members:
        level = x.levels[permille]
        if level.t_batch > budget:
            continue
        n = x.config.replicas * math.floor(budget / level.t_batch)
        value = 1.0 if level.p_s >= 1 else -math.expm1(n * math.log1p(-level.p_s))
        best = value if best is None else max(best, value)
    return best


def level_fields(x: sbmc_e2.Measured, permille: int) -> dict[str, str]:
    s = x.levels[permille]
    num = sc.number
    return {"p_s": num(s.p_s), "p_s_lo": num(s.p_s_lo), "p_s_hi": num(s.p_s_hi),
            "t_batch_ms": num(s.t_batch), "tts99_ms": num(s.tts99), "tts99_lo_ms": num(s.tts99_lo),
            "tts99_hi_ms": num(s.tts99_hi), "tts99_boot_lo_ms": num(s.boot_lo),
            "tts99_boot_hi_ms": num(s.boot_hi)}


def instance_note(instance: sc.Instance, skipped: list[sc.Skipped]) -> str:
    notes = [instance.note] if instance.note else []
    notes += [f"{s.method}: {s.reason}" for s in skipped if s.instance == instance.id]
    return "; ".join(notes)


def target_fields(instance: sc.Instance, permille: int,
                  targets: dict[str, sbmc_e2.Target]) -> dict[str, str]:
    target = targets[instance.id]
    return {"instance": instance.id, "level_permille": str(permille),
            "level_value": str(sc_target_value(permille, target.value)),
            "target": str(target.value), "target_source": target.source}


def tts_row_table(campaign: sc.Campaign, roles: dict[str, Role], grouped: Grouped,
                  targets: dict[str, sbmc_e2.Target], transfer: Transfer,
                  skipped: list[sc.Skipped]) -> list[dict[str, str]]:
    """e3_tts.csv: one row per instance, level and method (reference or variant) at the
    configuration transferred from E2."""
    rows = []
    for instance in campaign.instances:
        note = instance_note(instance, skipped)
        chosen = {}
        for role in roles.values():
            if role.role != TTS_R:
                found = transferred_configs(role, instance.id, transfer, grouped)
                if found:
                    chosen[role.method.id] = found[0]
        for permille in LEVELS:
            for method_id, x in chosen.items():
                role = roles[method_id]
                min_tts = min_steps = ""
                if role.role == REFERENCE:
                    defined = [m for m in grouped[(method_id, instance.id)]
                               if m.levels[permille].tts99 is not None]
                    if defined:
                        best = min(defined, key=lambda m: (m.levels[permille].tts99,
                                                           m.config.index))
                        min_tts = sc.number(best.levels[permille].tts99)
                        min_steps = str(best.config.steps)
                partner = compare_partner(role, instance.id, grouped) if role.method.compare \
                    else None
                rows.append({
                    **target_fields(instance, permille, targets),
                    "tuning_instance": transfer[(instance.id, method_id)][0],
                    "method": method_id, "algo": role.method.algo, "variant": role.method.variant,
                    "platform": role.platform, "role": role.role, "compare_with": partner or "",
                    "config_id": x.config.id, "steps": str(x.config.steps),
                    "replicas": str(x.config.replicas), **level_fields(x, permille),
                    "min_tts99_ms": min_tts, "min_steps": min_steps, "note": note})
    return rows


def pick_of(method: str, x: sbmc_e2.Measured, permille: int) -> Pick | None:
    s = x.levels[permille]
    return None if s.tts99 is None else (method, x.config.steps, s.tts99, s.tts99_lo, s.tts99_hi)


def smallest(picks: Sequence[Pick | None]) -> Pick | None:
    """The pick with the smallest TTS99 (the first of the sequence on a tie)."""
    defined = [p for p in picks if p is not None]
    return min(defined, key=lambda p: p[2]) if defined else None


def ratio_table(campaign: sc.Campaign, roles: dict[str, Role], grouped: Grouped,
                targets: dict[str, sbmc_e2.Target], transfer: Transfer,
                skipped: list[sc.Skipped]) -> list[dict[str, str]]:
    """e3_ratios.csv: per instance and level, the four groups at the transferred configuration
    (dsb_gpu, dsb_cpu, sa_cpu, sa_gpu: the smallest TTS99 of the reference and variant methods of
    the group), the ratios, and the same on the minima of the grids of the references."""
    num = sc.number
    rows = []
    for instance in campaign.instances:
        note = instance_note(instance, skipped)
        chosen = {r.method.id: transferred_configs(r, instance.id, transfer, grouped)
                  for r in roles.values() if r.role != TTS_R}
        instance_rows = []
        for permille in LEVELS:
            row = dict(target_fields(instance, permille, targets), note=note)
            for prefix in ("", "min_"):
                picks: dict[str, Pick | None] = {}
                for name, algo, platform in GROUPS:
                    candidates: list[Pick | None] = []
                    for role in roles.values():
                        found = chosen.get(role.method.id)
                        if (role.role == TTS_R or not found or role.method.algo != algo
                                or role.platform != platform):
                            continue
                        if prefix == "":
                            candidates.append(pick_of(role.method.id, found[0], permille))
                        elif role.role == REFERENCE:
                            members = grouped[(role.method.id, instance.id)]
                            defined = [m for m in members if m.levels[permille].tts99 is not None]
                            if defined:
                                best = min(defined, key=lambda m: (m.levels[permille].tts99,
                                                                   m.config.index))
                                candidates.append(pick_of(role.method.id, best, permille))
                    picks[name] = smallest(candidates)
                for name, parts in BEST_GROUPS:
                    picks[name] = smallest([picks[p] for p in parts])
                for name, pick in picks.items():
                    row.update({f"{prefix}{name}_{c}": "" for c in (
                        "method", "steps", "tts99_ms", "tts99_lo_ms", "tts99_hi_ms")})
                    if pick is not None:
                        row.update({f"{prefix}{name}_method": pick[0],
                                    f"{prefix}{name}_steps": str(pick[1]),
                                    f"{prefix}{name}_tts99_ms": num(pick[2]),
                                    f"{prefix}{name}_tts99_lo_ms": num(pick[3]),
                                    f"{prefix}{name}_tts99_hi_ms": num(pick[4])})
                for a, b in RATIOS:
                    sa = (None, None, None) if picks[a] is None else picks[a][2:]
                    sb = (None, None, None) if picks[b] is None else picks[b][2:]
                    ratio, low, high = ratio_interval(sa, sb)
                    row.update({f"{prefix}ratio_{a}_{b}": num(ratio),
                                f"{prefix}ratio_{a}_{b}_lo": num(low),
                                f"{prefix}ratio_{a}_{b}_hi": num(high)})
                if prefix == "":
                    row["_best"] = picks["sa_best"] is not None and picks["dsb_best"] is not None
            instance_rows.append(row)
        common = next((r["level_permille"] for r in instance_rows if r["_best"]), None)
        for row in instance_rows:
            row["common_level"] = "1" if row["level_permille"] == common else "0"
            del row["_best"]
        rows.extend(instance_rows)
    return rows


def replica_map(path: Path) -> dict[int, tuple[int, int, int]]:
    """A replica file: global replica index -> (best_cut, best_step, final_cut)."""
    out: dict[int, tuple[int, int, int]] = {}
    try:
        with open(path, newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if header != sc.REPLICA_COLUMNS:
                raise sc.DataError(f"{path}: not a replica file (schema 1)")
            at = [header.index(c) for c in ("replica", "best_cut", "best_step", "final_cut")]
            for line in reader:
                if len(line) != len(header):
                    raise sc.DataError(f"{path}: a row with another number of fields")
                index = int(line[at[0]])
                if index in out:
                    raise sc.DataError(f"{path}: replica {index} repeated")
                out[index] = (int(line[at[1]]), int(line[at[2]]), int(line[at[3]]))
    except (OSError, UnicodeDecodeError, csv.Error, ValueError) as error:
        raise sc.DataError(f"cannot read {path}: {error}") from error
    return out


def base_id(config_id: str) -> str:
    """The id of a configuration without the suffix _R<R> of an array of replicas."""
    return SUFFIX_RE.sub("", config_id)


def variant_table(campaign: sc.Campaign, root: Path, roles: dict[str, Role], grouped: Grouped,
                  transfer: Transfer) -> list[dict[str, str]]:
    """e3_variants.csv: one row per instance and method with the key compare: the configurations
    in common with the compared method (the same id without _R<R>), the time and speedup at the
    transferred configuration and the comparison of the replicas by global index."""
    rows = []
    for instance in campaign.instances:
        for role in roles.values():
            members = grouped.get((role.method.id, instance.id), [])
            if not role.method.compare or not members:
                continue
            row = {c: "" for c in VARIANT_COLUMNS}
            row.update({"instance": instance.id, "method": role.method.id,
                        "algo": role.method.algo, "variant": role.method.variant,
                        "role": role.role})
            partner = compare_partner(role, instance.id, grouped)
            if partner is None:
                row["note"] = "no method of compare has configurations on this instance"
                rows.append(row)
                continue
            others = grouped[(partner, instance.id)]
            by_base = {base_id(y.config.id): y for y in others}
            pairs = [(x, by_base[base_id(x.config.id)]) for x in members
                     if base_id(x.config.id) in by_base]
            row.update({"compare_with": partner, "compare_variant": others[0].config.variant,
                        "common_configs": str(len(pairs))})
            maps: dict[str, dict[int, tuple[int, int, int]]] = {}
            compared = mismatches = 0
            first: tuple[int, str] | None = None
            for x, y in pairs:
                left = replica_map(root / x.config.replica_path(campaign))
                key = str(y.config.replica_path(campaign))
                if key not in maps:
                    maps[key] = replica_map(root / y.config.replica_path(campaign))
                right = maps[key]
                common = sorted(left.keys() & right.keys())
                differing = [i for i in common if left[i] != right[i]]
                compared += len(common)
                mismatches += len(differing)
                if differing and first is None:
                    first = (differing[0], x.config.id)
            row.update({"replicas_compared": str(compared), "mismatches": str(mismatches),
                        "equal": "1" if pairs and compared > 0 and mismatches == 0 else "0"})
            if first is not None:
                row.update({"first_diff_index": str(first[0]), "first_diff_config": first[1]})
            if not pairs:
                row["note"] = "no configuration in common with the compared method"
            # The time at the transferred configuration, when it is one of the common ones (with
            # an array of replicas: the one with the replicas of the compared configuration).
            matches = [(x, by_base[base_id(x.config.id)])
                       for x in transferred_configs(role, instance.id, transfer, grouped)
                       if base_id(x.config.id) in by_base]
            if role.role == TTS_R:
                matches = [(x, y) for x, y in matches if x.config.replicas == y.config.replicas]
            if len(matches) == 1:
                x, y = matches[0]
                t_x, t_y = x.levels[LEVELS[0]].t_batch, y.levels[LEVELS[0]].t_batch
                row.update({"config_id": x.config.id, "replicas": str(x.config.replicas),
                            "replicas_compare": str(y.config.replicas),
                            "t_batch_ms": sc.number(t_x), "t_batch_compare_ms": sc.number(t_y),
                            "speedup": sc.number(t_y / t_x),
                            "speedup_per_replica": sc.number(
                                (t_y / y.config.replicas) / (t_x / x.config.replicas))})
            rows.append(row)
    return rows


def tts_r_table(campaign: sc.Campaign, roles: dict[str, Role], grouped: Grouped,
                targets: dict[str, sbmc_e2.Target], transfer: Transfer) -> list[dict[str, str]]:
    """e3_tts_r.csv: the TTS99 of the methods with an array of replicas, per instance, method, R
    and level."""
    rows = []
    for instance in campaign.instances:
        for role in roles.values():
            if role.role != TTS_R:
                continue
            partner = compare_partner(role, instance.id, grouped) if role.method.compare \
                else None
            for x in transferred_configs(role, instance.id, transfer, grouped):
                for permille in LEVELS:
                    rows.append({
                        **target_fields(instance, permille, targets),
                        "tuning_instance": transfer[(instance.id, role.method.id)][0],
                        "method": role.method.id, "algo": role.method.algo,
                        "variant": role.method.variant, "platform": role.platform,
                        "compare_with": partner or "", "config_id": x.config.id,
                        "steps": str(x.config.steps), "replicas": str(x.config.replicas),
                        **level_fields(x, permille)})
    return rows


Series = dict[str, list[tuple[float, float, float]]]  # method -> (t, mean cut, best cut) by steps


def quality_table(campaign: sc.Campaign, roles: dict[str, Role],
                  grouped: Grouped) -> tuple[list[list[str]], dict[str, Series]]:
    """quality_equal_time.csv: the points of every reference method, the budgets of the
    intersection of their time ranges (its ends and geometric mean) and the fixed budget of phase
    11, with the cuts interpolated and the probability of success within the budget."""
    num = sc.number
    rows: list[list[str]] = []
    points: dict[str, Series] = {}
    for instance in campaign.instances:
        series: Series = {}
        members_of: dict[str, list[sbmc_e2.Measured]] = {}
        for role in roles.values():
            if role.role != REFERENCE:
                continue
            members = sorted(grouped.get((role.method.id, instance.id), []),
                             key=lambda x: x.config.steps)
            if not members:
                continue
            members_of[role.method.id] = members
            series[role.method.id] = []
            for x in members:
                t = x.median_t_run()
                mean = statistics.median(float(r.mean_cut) for r in x.rows)
                best = statistics.median(r.best_cut for r in x.rows)
                series[role.method.id].append((t, mean, float(best)))
                rows.append([instance.id, "point", role.method.id, str(x.config.steps), "",
                             num(t), num(mean), num(best), "", "", "", ""])
        points[instance.id] = series
        span = budget_range([[p[0] for p in pts] for pts in series.values()])
        budgets_list: list[tuple[str, float]] = []
        if span is None:
            rows.append([instance.id, "no_overlap", "", "", "", "", "", "", "", "", "",
                         "no overlap" if series else "no reference method"])
        else:
            budgets_list = list(zip(("min", "geomean", "max"), span))
        budgets_list.append(("fixed", FIXED_BUDGET_MS))
        for label, budget in budgets_list:
            for method_id, pts in series.items():
                mean = interpolate([(p[0], p[1]) for p in pts], budget)
                best = interpolate([(p[0], p[2]) for p in pts], budget)
                within = [success_within(members_of[method_id], budget, permille)
                          for permille in LEVELS]
                rows.append([instance.id, "budget", method_id, "", label, num(budget), num(mean),
                             num(best), *(num(w) for w in within), ""])
    return rows, points


def plot_group_bars(stem: Path, permille: int, rows: list[dict[str, str]]) -> None:
    """tts_bars_<f>: per instance the TTS99 of the four groups at the transferred configuration,
    log y, Wilson error bars, undefined values marked."""
    plt = sbmc_e2.pyplot()
    fig, ax = plt.subplots(figsize=sbmc_e2.WIDE_FIGURE_SIZE)
    level_rows = [r for r in rows if r["level_permille"] == str(permille)]
    width = 0.8 / len(GROUPS)
    drawn = False
    for j, (name, _, _) in enumerate(GROUPS):
        for k, row in enumerate(level_rows):
            x = k + (j - (len(GROUPS) - 1) / 2) * width
            value = row[f"{name}_tts99_ms"]
            if value == "":
                ax.text(x, 0.02, "undefined", ha="center", va="bottom", fontsize=6, rotation=90,
                        transform=ax.get_xaxis_transform())
                continue
            tts = float(value)
            low = tts - float(row[f"{name}_tts99_lo_ms"])
            high_text = row[f"{name}_tts99_hi_ms"]
            high = float(high_text) - tts if high_text not in ("", "inf") else 0.0
            ax.bar(x, tts, width, color=f"C{j}", yerr=[[low], [high]], capsize=2,
                   label=GROUP_LABELS[name] if k == 0 or not drawn else None)
            drawn = True
            if high_text in ("", "inf"):
                ax.text(x, tts, "upper bound inf", ha="center", va="bottom", fontsize=5)
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    if unique:
        ax.legend(unique.values(), unique.keys())
        ax.set_yscale("log")
    names = [r["instance"] for r in level_rows]
    ax.set_xticks(range(len(level_rows)))
    ax.set_xticklabels(names, rotation=sbmc_e2.tick_rotation(names))
    ax.set_xlim(-0.5, len(level_rows) - 0.5)
    ax.set_ylabel("TTS99 (ms)")
    ax.set_title(f"E3: TTS99 at {permille}/1000 of the target, configuration transferred from E2")
    ax.grid(True, axis="y", which="both", alpha=0.3)
    fig.tight_layout()
    sbmc_e2.save_figure(fig, stem)


def plot_quality_methods(stem: Path, instance: str, series: Series, target: int) -> None:
    """quality_time_<instance>: mean and best cut of every reference method against the median
    of t_run_ms."""
    plt = sbmc_e2.pyplot()
    fig, ax = plt.subplots(figsize=sbmc_e2.FIGURE_SIZE)
    for j, (method, pts) in enumerate(series.items()):
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", color=f"C{j}",
                label=f"{method}: mean cut")
        ax.plot([p[0] for p in pts], [p[2] for p in pts], marker="s", linestyle="--",
                color=f"C{j}", label=f"{method}: best cut")
    ax.axhline(target, color="black", linewidth=1, linestyle=":", label=f"target {target}")
    ax.set_xscale("log")
    ax.set_xlabel("median of t_run_ms over the repetitions (ms)")
    ax.set_ylabel("cut")
    ax.set_title(f"E3: quality against time, {instance}")
    ax.legend(fontsize=6, ncol=2)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    sbmc_e2.save_figure(fig, stem)


def plot_tts_r(stem: Path, instance: str, rows: list[dict[str, str]]) -> None:
    """tts_r_<instance>: TTS99 against the number of replicas R of the methods with an array of
    replicas, one panel per level, Wilson error bars."""
    plt = sbmc_e2.pyplot()
    fig, axes = plt.subplots(1, len(LEVELS), figsize=sbmc_e2.WIDE_FIGURE_SIZE)
    methods = list(dict.fromkeys(r["method"] for r in rows))
    for ax, permille in zip(axes, LEVELS):
        drawn = False
        for j, method in enumerate(methods):
            mine = [r for r in rows if r["method"] == method
                    and r["level_permille"] == str(permille) and r["tts99_ms"] != ""]
            if not mine:
                continue
            tts = [float(r["tts99_ms"]) for r in mine]
            low = [t - float(r["tts99_lo_ms"]) for t, r in zip(tts, mine)]
            high = [float(r["tts99_hi_ms"]) - t if r["tts99_hi_ms"] not in ("", "inf") else 0.0
                    for t, r in zip(tts, mine)]
            ax.errorbar([int(r["replicas"]) for r in mine], tts, yerr=[low, high], marker="o",
                        capsize=3, color=f"C{j}", label=method)
            drawn = True
        if drawn:
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.legend(fontsize=6)
        else:
            ax.text(0.5, 0.5, "TTS99 undefined", ha="center", va="center",
                    transform=ax.transAxes)
        ax.set_title(f"{permille}/1000 of the target", fontsize=9)
        ax.set_xlabel("replicas R")
        ax.set_ylabel("TTS99 (ms)")
        ax.grid(True, which="both", alpha=0.3)
    fig.suptitle(f"E3: TTS99 against R, {instance}")
    fig.tight_layout()
    sbmc_e2.save_figure(fig, stem)


def write_dict_csv(path: Path, columns: Sequence[str], rows: list[dict[str, str]]) -> None:
    sc.write_csv(path, columns, [[r[c] for c in columns] for r in rows])


def analyze_methods(campaign: sc.Campaign, root: Path, bootstrap: int, seed: int) -> int:
    """The campaign with several methods per algorithm (F21-C2)."""
    skipped: list[sc.Skipped] = []
    configs = sc.expand_configs(campaign, root, skipped)
    targets = sbmc_e2.campaign_targets(campaign, configs, root, "E3")
    measured = sbmc_e2.measure(configs, campaign, root, targets, bootstrap, seed)
    roles = method_roles(campaign)
    grouped = group_measured(measured)
    transfer = transferred_steps(campaign, root)
    output = root / campaign.output
    sc.write_csv(output / "e3_summary.csv", sbmc_e2.SUMMARY_COLUMNS,
                 sbmc_e2.summary_rows(measured, targets))
    tts_rows_ = tts_row_table(campaign, roles, grouped, targets, transfer, skipped)
    write_dict_csv(output / "e3_tts.csv", TTS_ROW_COLUMNS, tts_rows_)
    ratios = ratio_table(campaign, roles, grouped, targets, transfer, skipped)
    write_dict_csv(output / "e3_ratios.csv", RATIO_COLUMNS, ratios)
    variants = variant_table(campaign, root, roles, grouped, transfer)
    write_dict_csv(output / "e3_variants.csv", VARIANT_COLUMNS, variants)
    tts_r = tts_r_table(campaign, roles, grouped, targets, transfer)
    write_dict_csv(output / "e3_tts_r.csv", TTS_R_COLUMNS, tts_r)
    quality, points = quality_table(campaign, roles, grouped)
    sc.write_csv(output / "quality_equal_time.csv", QUALITY_ROW_COLUMNS, quality)
    for permille in LEVELS:
        plot_group_bars(output / "plots" / f"tts_bars_{permille}", permille, ratios)
    for instance in campaign.instances:
        if points[instance.id]:
            plot_quality_methods(output / "plots" / f"quality_time_{instance.id}", instance.id,
                                 points[instance.id], targets[instance.id].value)
        mine = [r for r in tts_r if r["instance"] == instance.id]
        if mine:
            plot_tts_r(output / "plots" / f"tts_r_{instance.id}", instance.id, mine)
    for r in ratios:
        print(f"E3 {r['instance']} level={r['level_permille']} "
              f"dsb_gpu={r['dsb_gpu_tts99_ms'] or 'none'} "
              f"dsb_cpu={r['dsb_cpu_tts99_ms'] or 'none'} "
              f"sa_cpu={r['sa_cpu_tts99_ms'] or 'none'} sa_gpu={r['sa_gpu_tts99_ms'] or 'none'} "
              f"sa_cpu/dsb_gpu={r['ratio_sa_cpu_dsb_gpu'] or 'none'} common={r['common_level']}")
    for v in variants:
        if v["compare_with"]:
            print(f"E3_EQUAL {v['instance']} {v['method']} compare={v['compare_with']} "
                  f"configs={v['common_configs']} replicas={v['replicas_compared']} "
                  f"equal={v['equal']}")
    print("E3_DONE")
    return sc.EXIT_OK


def analyze(campaign: sc.Campaign, root: Path, bootstrap: int, seed: int) -> int:
    if is_pair_campaign(campaign):
        return analyze_pair(campaign, root, bootstrap, seed)
    return analyze_methods(campaign, root, bootstrap, seed)


def main(argv: Sequence[str] | None = None) -> int:
    return sbmc_e2.run_tool(argv, PROG, "E3 on the CPU", analyze)


if __name__ == "__main__":
    sys.exit(main())
