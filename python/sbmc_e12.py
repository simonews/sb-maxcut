#!/usr/bin/env python3
"""E12: when does INT8 computation hide the out-of-core transfer?

python3 python/sbmc_e12.py analyze [--root R]
Read results/f19/e12/e12.csv produced by f19r2.sh (one row per configuration, including
memory skips). Measured calls exclude warm-up. Times and IQR are in ms per step, copy_ms
and panel_ms in ms per full panel, sm_clock in MHz and cuts in repetition order as JSON.
Write e12_summary.csv and plots/e12_{a,b,s}.{pdf,png} under the same directory.
A: estimate B in GB/s from the median full-panel bandwidth, interpolate the first crossing
in log-log space, find the first sampled R within 10 percent and estimate P in TOP/s at
the last available auto point. The model uses P/(2B) in consistent units. S: divide by
the 256 MiB two-slot time. B: compare zero residence, auto and G4. C: show actual placement.
Empty summary cells and NA denote unavailable values. No extrapolation of measured R*.
Print E12A, E12_RSTAR, E12B, E12C and E12_DONE. Exit 0 on success, 1 for invalid data,
2 for command line errors.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from statistics import median
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sbmc_campaign as sc  # noqa: E402
from sbmc_e2 import pyplot, save_figure  # noqa: E402

OUTPUT = Path("results/f19/e12")
COLUMNS = ("group n variant resident panel_bytes buffers replicas status reason ms_per_step "
           "iqr panels panel_rows resident_panels pinned_bytes copy_ms panel_ms algorithm "
           "sm_clock best_cut mean_cut").split()
SUMMARY = ("group n replicas panel_bytes buffers t_g2 t_zero t_auto t_copy overlap "
           "rstar r10 model B_GBs P_TOPs ratio_base t_g4 gain g4_over_auto resident_panels "
           "panels pinned_mib").split()


def crossing(points, target):
    """First crossing of a positive log-linear series, including exact grid hits."""
    prev = None
    for r, t in sorted(points):
        if t == target:
            return r
        if prev is not None:
            x, y = prev
            if min(y, t) < target < max(y, t):
                return x * (r / x) ** (math.log(target / y) / math.log(t / y))
        prev = r, t
    return None


def positive(value):
    x = float(value)
    if not math.isfinite(x) or x <= 0:
        raise ValueError(f"invalid positive measurement {value}")
    return x


def ratio(a, b):
    return a / b if a and b else None


def summarize(rows):
    groups = {k: {} for k in "ASBC"}
    rates, sizes = [], set()
    for row in rows:
        g = row["group"]
        r, n = int(row["replicas"]), int(row["n"])
        if r < 1 or n != dict(A=32000, S=32000, B=80000, C=100000)[g]:
            raise ValueError("unexpected problem size")
        key = (int(row["panel_bytes"]), int(row["buffers"])) if g == "S" else (r,)
        x = groups[g].setdefault(key, dict(group=g, replicas=r, n=n))
        if g == "S":
            x.update(panel_bytes=key[0], buffers=key[1])
        variant = row["variant"]
        field = {"g2": "t_g2", "g4": "t_g4", "o1": "t_auto"}[variant]
        if variant == "o1" and row["resident"] == "none":
            field = "t_zero"
        allowed = dict(A={"t_g2", "t_zero", "t_auto"}, B={"t_zero", "t_auto", "t_g4"},
                       S={"t_zero"}, C={"t_auto"})
        if field in x or field not in allowed[g] or row["status"] not in ("ok", "skip"):
            raise ValueError(f"duplicate or invalid configuration {g} {key} {field}")
        x[field] = None
        if row["status"] == "skip":
            continue
        x[field] = positive(row["ms_per_step"])
        if g == "A" and field == "t_zero":
            rates.append(positive(row["panel_rows"]) * n / positive(row["copy_ms"]))
            sizes.add(positive(row["pinned_bytes"]))
        if g == "C":
            x.update(resident_panels=int(row["resident_panels"]), panels=int(row["panels"]),
                     pinned_mib=int(row["pinned_bytes"]) / 2**20)

    for g, items in groups.items():
        if not any(x.get(k) for x in items.values() for k in ("t_zero", "t_auto", "t_g2", "t_g4")):
            raise ValueError(f"empty group {g}")
    a = [groups["A"][key] for key in sorted(groups["A"])]
    points = [(x["replicas"], x["t_auto"]) for x in a if x.get("t_auto")]
    if not points or not rates or len(sizes) != 1:
        raise ValueError("missing or inconsistent A series")
    bandwidth = median(rates)  # bytes/ms
    copy = sizes.pop() / bandwidth
    last, cost = points[-1]
    power = 2 * 32000**2 * last / cost  # ops/ms
    r10 = next((x["replicas"] for x in a if x.get("t_zero") and x.get("t_auto")
                and x["t_zero"] <= 1.10 * x["t_auto"]), None)
    threshold = crossing(points, copy)
    for x in a:
        auto = x.get("t_auto")
        x.update(t_copy=copy, overlap=ratio(max(copy, auto), x.get("t_zero")) if auto else None,
                 rstar=threshold, r10=r10, model=power / (2 * bandwidth),
                 B_GBs=bandwidth / 1e6, P_TOPs=power / 1e9)
    base = groups["S"].get((256 << 20, 2), {}).get("t_zero")
    for x in groups["S"].values():
        x["ratio_base"] = ratio(x["t_zero"], base)
    for x in groups["B"].values():
        x.update(gain=ratio(x.get("t_zero"), x.get("t_auto")),
                 g4_over_auto=ratio(x.get("t_g4"), x.get("t_auto")))
    return [items[key] for items in groups.values() for key in sorted(items)]


def plot(rows, folder):
    plt = pyplot()
    for group, n, other in (("A", 32000, "g2"), ("B", 80000, "g4")):
        data = [x for x in rows if x["group"] == group]
        fig, ax = plt.subplots(figsize=(8.6, 5.2), layout="constrained")
        for field, label, style in (("t_" + other, other.upper(), "o-"),
                                    ("t_zero", "O1 · no residence", "s-"),
                                    ("t_auto", "O1 · auto", "^-")):
            ax.plot([x["replicas"] for x in data], [x.get(field) for x in data], style,
                    label=label, ms=5)
        if group == "A":
            ax.axhline(data[0]["t_copy"], color="0.35", ls="--", label="H2D only")
            star = data[0]["rstar"]
            if star:
                ax.axvline(star, color="0.35", ls=":", label=f"R* = {star:.1f}")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set(title=f"E12{group}   |   n = {n:,}", xlabel="Replicas",
               ylabel="Median time per step (ms)")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        save_figure(fig, folder / f"e12_{group.lower()}")
    data = [x for x in rows if x["group"] == "S"]
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for i, x in enumerate(data):
        t = x["t_zero"]
        ax.bar(i, t or 0, color=f"C{x['buffers'] - 2}", width=0.7)
        ax.text(i, t or 0, f"{t:.2f}" if t else "SKIP", ha="center", va="bottom")
    ax.set_xticks(range(len(data)), [f"{x['panel_bytes'] >> 20} / {x['buffers']}" for x in data])
    ax.set(title="E12S   |   n = 32,000   |   R = 1,024", xlabel="Panel MiB / buffers",
           ylabel="Median time per step (ms)")
    ax.margins(y=0.15)
    save_figure(fig, folder / "e12_s")


def show(x, fields):
    return " ".join(f"{label}=" + (f"{x[key]:.7g}" if x.get(key) is not None else "NA")
                    for label, key in fields.items())


def analyze(root):
    folder = root / OUTPUT
    with (folder / "e12.csv").open(newline="", encoding="utf-8") as src:
        reader = csv.DictReader(src)
        if reader.fieldnames != COLUMNS:
            raise ValueError("unexpected e12.csv header")
        rows = summarize(reader)
    sc.write_csv(folder / "e12_summary.csv", SUMMARY, ([x.get(k) for k in SUMMARY] for x in rows))
    plot(rows, folder / "plots")
    for x in rows:
        if x["group"] == "A":
            print("E12A", show(x, dict(R="replicas", g2="t_g2", zero="t_zero", auto="t_auto",
                                       copy="t_copy", overlap="overlap")))
    print("E12_RSTAR", show(rows[0], dict(measured="rstar", r10="r10", model="model",
                                          B="B_GBs", P="P_TOPs")))
    if rows[0]["rstar"] is None:
        print("E12_RSTAR_OUTSIDE_GRID")
    for x in rows:
        if x["group"] == "B":
            print("E12B", show(x, dict(R="replicas", zero="t_zero", auto="t_auto", g4="t_g4")))
        if x["group"] == "C":
            print("E12C", show(x, dict(R="replicas", ms="t_auto")),
                  f"resident={x.get('resident_panels', 'NA')}/{x.get('panels', 'NA')}",
                  show(x, dict(pinned_mib="pinned_mib")))
    print("E12_DONE")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="sbmc_e12", description=__doc__)
    command = parser.add_subparsers(required=True).add_parser("analyze")
    command.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    try:
        analyze(args.root.resolve())
    except (sc.DataError, OSError, csv.Error, KeyError, TypeError, ValueError) as error:
        print(f"sbmc_e12: {error}", file=sys.stderr)
        return sc.EXIT_DATA
    return 0


if __name__ == "__main__":
    sys.exit(main())
