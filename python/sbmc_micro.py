#!/usr/bin/env python3
"""sbmc_micro: the analysis of the microbenchmarks of phase 08 (E4, first part; reference document,
sections 10.3, 14.1 and 14.5): the measured roofs, the time per step of the layout families and
the verdict of rule U5.

Usage:
  python3 python/sbmc_micro.py analyze --micro MICRO_CSV --layout LAYOUT_CSV --out DIR

MICRO_CSV is written by sbmc_bench all (micro schema 1), LAYOUT_CSV by sbmc_bench layout (layout
schema 1), both with one or more rounds. Every point is the median over the rounds of its
t_median_ms (or of its gbps and gops for the roofs).

Roofs (DIR/roofs.csv, measured values only, no theoretical ones): dram_read and dram_copy (read
and copy at 1024 MiB), l2_read (read at 8 MiB), pcie_h2d_pinned and pcie_d2h_pinned (at the
largest size of the file), in GB/s; ffma, dp4a, popc, imma, hmma in GOPS, with the median SM
clock measured in the kernels and ops_per_clk_sm; launch_latency (an empty kernel and its
synchronization) and launch_batch (per launch in a batch of 10000), in us.

Layout (DIR/layout_summary.csv: one row per point, with the median time and gbps, gops and the
arithmetic intensity from it; UNSUPPORTED points have an empty time). Families and their step, per
dimension (dense N, or a G-set instance), number of replicas R and layout:
  dense_fp32  = sgemm + update_f32;
  dense_int8  = INT8 product + update_i32; in col the product is lt_int8 (TN); in row the smallest
                of lt_int8 row, gemmex_int8 and transpose_s8 + lt_int8 col + transpose_i32;
  sparse_fp32 = the fastest SpMM algorithm (ALG1, ALG2, ALG3) of spmm_fp32 in the layout +
                update_f32;
  sparse_int8 = the same with spmm_int8 + update_i32.
The update is the one of the N_pad of the dimension. A step without a supported path is +inf.
DIR/layout_steps.csv: one row per family, dimension, R and layout, with the times of the product,
the update and the step, the chosen path and the ratio t_row / t_col.

Rule U5 (decision of 2026-11-28): a layout L is admissible on a set of steps if t_L <= 1.10
t_other everywhere (t_L finite). single: the layout admissible on the four families (both: col,
the default of section 10.3; none: none); dense and sparse: the same rule on dense_fp32 and
dense_int8, and on sparse_fp32 and sparse_int8. G3 and G4 do not enter the verdict.

Lines on stdout: "ROOF <name> <value> <unit>"; "LAYOUT_FAMILY <family> <dimension>
max_loss_col=<%>@<R> max_loss_row=<%>@<R>" (loss of a layout: t_L / t_other - 1, its maximum over
R and the first R where it is reached); "LAYOUT_VERDICT single=<col|row|none> dense=<...>
sparse=<...>"; "MICRO_DONE".

Plots in DIR/plots/ (pdf and png): step_<family> (t_step against R, log-log, one line per
dimension and layout), ratio_<family> (t_row / t_col against R, with the band of +-10%),
products_roofline (gops of the products against ops / bytes, with the measured roofs DRAM read,
FFMA and IMMA).

Exit status: 0 success; 1 error in the data (a FAIL row, a missing or repeated point, a header
that is not the expected one, a partial last line, NumPy or matplotlib missing); 2 error of the
command line. Messages on stderr start with "sbmc_micro: ". Standard library, NumPy and
matplotlib (Agg backend).
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

PROG = "sbmc_micro"
EXIT_OK, EXIT_DATA, EXIT_USAGE = 0, 1, 2
TOLERANCE = 1.10
LAYOUTS = ("col", "row")
FAMILIES = ("dense_fp32", "dense_int8", "sparse_fp32", "sparse_int8")
SPMM_ALGORITHMS = ("ALG1", "ALG2", "ALG3")
INF = math.inf
MIB = 1 << 20
FIGURE_SIZE = (6.4, 4.8)
PNG_DPI = 150

MICRO_COLUMNS = [
    "schema_version", "timestamp", "git_hash", "dirty", "host", "os", "gpu", "cc", "sm_count",
    "driver", "cuda_runtime", "cublas", "compiler", "round", "bench", "kernel", "size_bytes",
    "bytes", "ops", "reps", "t_median_ms", "t_q1_ms", "t_q3_ms", "gbps", "gops",
    "sm_clock_kernel_mhz", "ops_per_clk_sm", "sm_clock_avg_mhz", "sm_clock_min_mhz",
    "temp_max_c", "power_avg_w", "pstates", "clock_event_reasons", "samples", "check", "notes",
]
LAYOUT_COLUMNS = [
    "schema_version", "timestamp", "git_hash", "dirty", "host", "os", "gpu", "cc", "sm_count",
    "driver", "cuda_runtime", "cublas", "cusparse", "compiler", "round", "component", "kernel",
    "layout", "n", "n_pad", "replicas", "instance", "nnz", "algorithm", "bytes", "ops", "reps",
    "t_median_ms", "t_q1_ms", "t_q3_ms", "gbps", "gops", "sm_clock_avg_mhz", "sm_clock_min_mhz",
    "temp_max_c", "power_avg_w", "pstates", "clock_event_reasons", "samples", "check", "notes",
]
ROOF_COLUMNS = ["name", "value", "unit", "bench", "kernel", "size_bytes", "rounds",
                "sm_clock_kernel_mhz", "ops_per_clk_sm"]
SUMMARY_COLUMNS = ["component", "kernel", "layout", "n", "n_pad", "replicas", "instance", "nnz",
                   "algorithm", "rounds", "check", "t_median_ms", "t_min_ms", "t_max_ms", "bytes",
                   "ops", "gbps", "gops", "ops_per_byte"]
STEP_COLUMNS = ["family", "dimension", "n", "n_pad", "replicas", "layout", "t_product_ms",
                "t_update_ms", "t_step_ms", "path", "ratio_row_col"]

# Roofs: name, bench, kernel, size in bytes (None: the only point; "largest": the largest size of
# the file), unit.
ROOFS = [
    ("dram_read", "bandwidth", "read", 1024 * MIB, "GB/s"),
    ("dram_copy", "bandwidth", "copy", 1024 * MIB, "GB/s"),
    ("l2_read", "bandwidth", "read", 8 * MIB, "GB/s"),
    ("pcie_h2d_pinned", "pcie", "h2d_pinned", "largest", "GB/s"),
    ("pcie_d2h_pinned", "pcie", "d2h_pinned", "largest", "GB/s"),
    ("ffma", "compute", "ffma", None, "GOPS"),
    ("dp4a", "compute", "dp4a", None, "GOPS"),
    ("popc", "compute", "popc", None, "GOPS"),
    ("imma", "compute", "imma", None, "GOPS"),
    ("hmma", "compute", "hmma", None, "GOPS"),
    ("launch_latency", "launch", "launch_latency", None, "us"),
    ("launch_batch", "launch", "launch_batch_10000", None, "us"),
]
LAUNCH_BATCH = 10000


class UsageError(Exception):
    pass


class DataError(Exception):
    pass


# --- Input ---------------------------------------------------------------------------------


def read_rows(path: Path, columns: list[str], schema: str) -> list[dict[str, str]]:
    """The rows of a CSV file whose header is `columns`; DataError otherwise."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise DataError(f"cannot read {path}: {error.strerror or error}") from None
    if not text:
        raise DataError(f"{path}: empty file")
    if not text.endswith("\n"):
        raise DataError(f"{path}: the last line is partial (no final line break)")
    reader = csv.reader(text.splitlines())
    header = next(reader)
    if header != columns:
        raise DataError(f"{path}: the first line is not the header of {schema}")
    rows = []
    for number, values in enumerate(reader, start=2):
        if len(values) != len(columns):
            raise DataError(f"{path}:{number}: {len(values)} fields instead of {len(columns)}")
        rows.append(dict(zip(columns, values)))
    if not rows:
        raise DataError(f"{path}: no rows")
    fails = [r for r in rows if r["check"] == "FAIL"]
    if fails:
        raise DataError(f"{path}: {len(fails)} FAIL row(s), the first: {describe(fails[0])}")
    return rows


def describe(row: dict[str, str]) -> str:
    keys = ("round", "bench", "component", "kernel", "layout", "size_bytes", "n", "instance",
            "replicas", "algorithm")
    return " ".join(f"{k}={row[k]}" for k in keys if row.get(k))


def number(text: str, what: str) -> float:
    try:
        return float(text)
    except ValueError:
        raise DataError(f"{what}: '{text}' is not a number") from None


def median_over_rounds(rows: list[dict[str, str]], column: str, what: str) -> float:
    return statistics.median(number(r[column], f"{what}, {column}") for r in rows)


# --- Roofs ---------------------------------------------------------------------------------


@dataclass
class Roof:
    name: str
    value: float
    unit: str
    bench: str
    kernel: str
    size_bytes: str
    rounds: int
    mhz: float | None
    ops_per_clk_sm: float | None


def roofs_of(rows: list[dict[str, str]]) -> list[Roof]:
    result = []
    for name, bench, kernel, size, unit in ROOFS:
        candidates = [r for r in rows if r["bench"] == bench and r["kernel"] == kernel]
        if size == "largest" and candidates:
            size = max(int(r["size_bytes"]) for r in candidates)
        if size not in (None, "largest"):
            candidates = [r for r in candidates if r["size_bytes"] == str(size)]
        if not candidates:
            raise DataError(f"missing point of the micro CSV: {bench} {kernel}"
                            + (f" at {size} bytes" if size else ""))
        rounds = sorted({r["round"] for r in candidates})
        if len(rounds) != len(candidates):
            raise DataError(f"repeated point of the micro CSV: {bench} {kernel} {size or ''}")
        what = f"{bench} {kernel}"
        mhz = opc = None
        if unit == "GB/s":
            value = median_over_rounds(candidates, "gbps", what)
        elif unit == "GOPS":
            value = median_over_rounds(candidates, "gops", what)
            mhz = median_over_rounds(candidates, "sm_clock_kernel_mhz", what)
            opc = median_over_rounds(candidates, "ops_per_clk_sm", what)
        else:
            ms = median_over_rounds(candidates, "t_median_ms", what)
            value = ms * 1000.0 / (LAUNCH_BATCH if kernel == "launch_batch_10000" else 1)
        result.append(Roof(name, value, unit, bench, kernel, "" if size is None else str(size),
                           len(rounds), mhz, opc))
    return result


# --- Layout points -------------------------------------------------------------------------

POINT_KEY = ("component", "kernel", "layout", "n", "n_pad", "replicas", "instance", "algorithm")


@dataclass
class Point:
    component: str
    kernel: str
    layout: str
    n: int
    n_pad: int
    replicas: int
    instance: str
    algorithm: str
    nnz: str
    rounds: int
    supported: bool
    t: float  # median over the rounds, ms; INF when UNSUPPORTED
    t_min: float
    t_max: float
    bytes: float | None
    ops: float | None


def points_of(rows: list[dict[str, str]]) -> list[Point]:
    rounds = sorted({r["round"] for r in rows}, key=int)
    groups: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for r in rows:
        if r["check"] not in ("PASS", "UNSUPPORTED"):
            raise DataError(f"unknown check '{r['check']}': {describe(r)}")
        groups.setdefault(tuple(r[k] for k in POINT_KEY), []).append(r)
    points = []
    for key, members in groups.items():
        present = [m["round"] for m in members]
        if len(set(present)) != len(present):
            raise DataError(f"repeated point in a round: {describe(members[0])}")
        if sorted(present, key=int) != rounds:
            missing = sorted(set(rounds) - set(present), key=int)
            raise DataError(f"missing point in round(s) {', '.join(missing)}: "
                            f"{describe(members[0])}")
        checks = {m["check"] for m in members}
        if len(checks) != 1:
            raise DataError(f"PASS in some rounds and UNSUPPORTED in others: "
                            f"{describe(members[0])}")
        supported = checks == {"PASS"}
        what = describe(members[0])
        times = [number(m["t_median_ms"], what) for m in members] if supported else []
        first = members[0]
        points.append(Point(
            component=first["component"], kernel=first["kernel"], layout=first["layout"],
            n=int(first["n"]), n_pad=int(first["n_pad"]), replicas=int(first["replicas"]),
            instance=first["instance"], algorithm=first["algorithm"], nnz=first["nnz"],
            rounds=len(members), supported=supported,
            t=statistics.median(times) if times else INF,
            t_min=min(times) if times else INF, t_max=max(times) if times else INF,
            bytes=number(first["bytes"], what) if first["bytes"] else None,
            ops=number(first["ops"], what) if first["ops"] else None))
    return points


@dataclass
class Dimension:
    name: str      # "N8000" or the instance
    kind: str      # dense or sparse
    n: int
    n_pad: int
    instance: str
    replicas: list[int] = field(default_factory=list)


class Index:
    """Lookup of the points; a missing point is a DataError."""

    def __init__(self, points: list[Point]) -> None:
        self.points = points

    def find(self, what: str, **wanted) -> list[Point]:
        found = [p for p in self.points
                 if all(getattr(p, k) == v for k, v in wanted.items())]
        if not found:
            raise DataError(f"missing point: {what} "
                            + " ".join(f"{k}={v}" for k, v in wanted.items()))
        return found

    def one(self, what: str, **wanted) -> Point:
        found = self.find(what, **wanted)
        if len(found) != 1:
            raise DataError(f"{len(found)} points instead of one: {what} "
                            + " ".join(f"{k}={v}" for k, v in wanted.items()))
        return found[0]


def dimensions_of(points: list[Point]) -> list[Dimension]:
    dims: dict[tuple[str, int, str], Dimension] = {}
    for p in points:
        if p.component != "product":
            continue
        kind = "sparse" if p.instance else "dense"
        name = p.instance if p.instance else f"N{p.n}"
        d = dims.setdefault((kind, p.n, p.instance),
                            Dimension(name, kind, p.n, p.n_pad, p.instance))
        if p.replicas not in d.replicas:
            d.replicas.append(p.replicas)
    for d in dims.values():
        d.replicas.sort()
    ordered = sorted(dims.values(), key=lambda d: (d.kind != "dense", d.n, d.name))
    if not any(d.kind == "dense" for d in ordered):
        raise DataError("no dense product in the layout CSV")
    if not any(d.kind == "sparse" for d in ordered):
        raise DataError("no sparse product in the layout CSV")
    return ordered


@dataclass
class Step:
    family: str
    dim: Dimension
    replicas: int
    layout: str
    t_product: float
    t_update: float
    path: str

    @property
    def t(self) -> float:
        return self.t_product + self.t_update


def best(candidates: list[tuple[float, str]]) -> tuple[float, str]:
    """The fastest supported candidate (the first on ties), or (INF, 'none')."""
    finite = [c for c in candidates if not math.isinf(c[0])]
    return min(finite, key=lambda c: c[0]) if finite else (INF, "none")


def steps_of(index: Index, dims: list[Dimension]) -> list[Step]:
    steps = []
    for d in dims:
        for r in d.replicas:
            for layout in LAYOUTS:
                def update(kernel: str) -> float:
                    return index.one("update", component="update", kernel=kernel, layout=layout,
                                     n_pad=d.n_pad, replicas=r).t

                def product(kernel: str, lay: str = layout, **extra) -> Point:
                    return index.one("product", component="product", kernel=kernel, layout=lay,
                                     n=d.n, instance=d.instance, replicas=r, **extra)

                if d.kind == "dense":
                    sgemm = product("sgemm")
                    steps.append(Step("dense_fp32", d, r, layout, sgemm.t, update("update_f32"),
                                      "sgemm"))
                    if layout == "col":
                        t, path = best([(product("lt_int8").t, "lt_int8")])
                    else:
                        transpose = sum(index.one("transpose", component="transpose", kernel=k,
                                                  n=d.n, replicas=r).t
                                        for k in ("transpose_s8", "transpose_i32"))
                        t, path = best([
                            (product("lt_int8").t, "lt_int8"),
                            (product("gemmex_int8").t, "gemmex_int8"),
                            (transpose + product("lt_int8", "col").t,
                             "transpose_s8+lt_int8_col+transpose_i32"),
                        ])
                    steps.append(Step("dense_int8", d, r, layout, t, update("update_i32"), path))
                else:
                    for kernel, family, upd in (("spmm_fp32", "sparse_fp32", "update_f32"),
                                                ("spmm_int8", "sparse_int8", "update_i32")):
                        t, path = best([(product(kernel, algorithm=a).t, a)
                                        for a in SPMM_ALGORITHMS])
                        steps.append(Step(family, d, r, layout, t, update(upd), path))
    return steps


# --- Rule U5 -------------------------------------------------------------------------------


def pairs_of(steps: list[Step], families: Sequence[str]) -> list[tuple[Step, Step]]:
    """(col, row) of every family of `families`, dimension and R."""
    table = {(s.family, s.dim.name, s.replicas, s.layout): s for s in steps}
    return [(table[(f, d, r, "col")], table[(f, d, r, "row")])
            for (f, d, r, lay) in table if lay == "col" and f in families]


def admissible(pairs: list[tuple[Step, Step]], layout: str) -> bool:
    for col, row in pairs:
        mine, other = (col.t, row.t) if layout == "col" else (row.t, col.t)
        if math.isinf(mine) or mine > TOLERANCE * other:
            return False
    return True


def verdict(pairs: list[tuple[Step, Step]]) -> str:
    if admissible(pairs, "col"):
        return "col"
    return "row" if admissible(pairs, "row") else "none"


def loss(mine: float, other: float) -> float:
    """t_mine / t_other - 1 (INF if mine is not supported, -1 if only mine is)."""
    if math.isinf(mine):
        return INF
    if math.isinf(other):
        return -1.0
    return mine / other - 1.0


def worst(losses: list[tuple[float, int]]) -> tuple[float, int]:
    """The largest loss and the first R (in increasing R) within 1e-9 of it."""
    top = max(value for value, _ in losses)
    return next((value, r) for value, r in sorted(losses, key=lambda x: x[1])
                if value >= top - 1e-9)


def percent(value: float) -> str:
    return "inf%" if math.isinf(value) else f"{100.0 * value:.1f}%"


def ratio_text(value: float) -> str:
    return "inf" if math.isinf(value) else f"{value:.6g}"


def time_text(value: float) -> str:
    return "" if math.isinf(value) else f"{value:.7g}"


# --- Output --------------------------------------------------------------------------------


def write_csv(path: Path, columns: list[str], rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def optional(value: float | None) -> str:
    return "" if value is None else f"{value:.7g}"


def summary_rows(points: list[Point]) -> list[list[str]]:
    rows = []
    order = sorted(points, key=lambda p: (p.component, p.kernel, p.instance, p.n, p.replicas,
                                          p.algorithm, p.layout))
    for p in order:
        seconds = p.t / 1000.0
        finite = p.supported and seconds > 0
        gbps = p.bytes / seconds / 1e9 if finite and p.bytes else None
        gops = p.ops / seconds / 1e9 if finite and p.ops else None
        intensity = p.ops / p.bytes if p.ops and p.bytes else None
        rows.append([p.component, p.kernel, p.layout, str(p.n), str(p.n_pad), str(p.replicas),
                     p.instance, p.nnz, p.algorithm, str(p.rounds),
                     "PASS" if p.supported else "UNSUPPORTED", time_text(p.t),
                     time_text(p.t_min), time_text(p.t_max), optional(p.bytes), optional(p.ops),
                     optional(gbps), optional(gops), optional(intensity)])
    return rows


def step_rows(steps: list[Step]) -> list[list[str]]:
    table = {(s.family, s.dim.name, s.replicas, s.layout): s for s in steps}
    rows = []
    for s in steps:
        col = table[(s.family, s.dim.name, s.replicas, "col")]
        row = table[(s.family, s.dim.name, s.replicas, "row")]
        ratio = INF if math.isinf(row.t) else (0.0 if math.isinf(col.t) else row.t / col.t)
        rows.append([s.family, s.dim.name, str(s.dim.n), str(s.dim.n_pad), str(s.replicas),
                     s.layout, time_text(s.t_product), time_text(s.t_update), time_text(s.t),
                     s.path, ratio_text(ratio)])
    return rows


def pyplot():
    """matplotlib.pyplot with the Agg backend (no display)."""
    try:
        import matplotlib
    except ImportError as error:
        raise DataError(f"matplotlib cannot be imported ({error}): run "
                        "scripts/setup_python.sh") from error
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def save_figure(fig, stem: Path) -> None:
    """stem.pdf and stem.png (150 dpi), without dates in the metadata."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(stem.with_suffix(".png"), dpi=PNG_DPI)
    import matplotlib.pyplot as plt

    plt.close(fig)


def plot_steps(plots: Path, steps: list[Step], dims: list[Dimension]) -> None:
    plt = pyplot()
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for family in FAMILIES:
        mine = [s for s in steps if s.family == family]
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        fig_ratio, ax_ratio = plt.subplots(figsize=FIGURE_SIZE)
        family_dims = [d for d in dims if any(s.dim is d for s in mine)]
        for k, d in enumerate(family_dims):
            color = colors[k % len(colors)]
            for layout, style in (("col", "-"), ("row", "--")):
                points = sorted((s.replicas, s.t) for s in mine
                                if s.dim is d and s.layout == layout and not math.isinf(s.t))
                if points:
                    ax.plot([p[0] for p in points], [p[1] for p in points], style, marker="o",
                            markersize=3, color=color, label=f"{d.name} {layout}")
            table = {(s.replicas, s.layout): s.t for s in mine if s.dim is d}
            ratios = sorted((r, table[(r, "row")] / table[(r, "col")]) for r in d.replicas
                            if not math.isinf(table[(r, "row")])
                            and not math.isinf(table[(r, "col")]))
            if ratios:
                ax_ratio.plot([p[0] for p in ratios], [p[1] for p in ratios], marker="o",
                              markersize=3, color=color, label=d.name)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("replicas R")
        ax.set_ylabel("time per step (ms)")
        ax.set_title(f"{family}: product + update")
        ax.grid(True, which="both", alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize="small")
        save_figure(fig, plots / f"step_{family}")
        ax_ratio.axhspan(1.0 / TOLERANCE, TOLERANCE, color="0.85",
                         label="U5: both layouts admissible")
        ax_ratio.axhline(1.0, color="0.4", linewidth=0.8)
        ax_ratio.set_xscale("log", base=2)
        ax_ratio.set_xlabel("replicas R")
        ax_ratio.set_ylabel("t_row / t_col")
        ax_ratio.set_title(f"{family}: row against col")
        ax_ratio.grid(True, which="both", alpha=0.3)
        ax_ratio.legend(fontsize="small")
        save_figure(fig_ratio, plots / f"ratio_{family}")


def plot_roofline(plots: Path, points: list[Point], roofs: dict[str, Roof]) -> None:
    plt = pyplot()
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    kernels = sorted({p.kernel for p in points if p.component == "product"})
    xs_all = []
    for k, kernel in enumerate(kernels):
        for layout, fill in (("col", True), ("row", False)):
            chosen = [p for p in points if p.component == "product" and p.kernel == kernel
                      and p.layout == layout and p.supported and p.ops and p.bytes and p.t > 0]
            if not chosen:
                continue
            xs = [p.ops / p.bytes for p in chosen]
            ys = [p.ops / (p.t / 1000.0) / 1e9 for p in chosen]
            xs_all += xs
            color = colors[k % len(colors)]
            ax.scatter(xs, ys, s=14, color=color if fill else "none", edgecolors=color,
                       label=f"{kernel} {layout}")
    if xs_all:
        low, high = min(xs_all) / 2, max(xs_all) * 2
        dram = roofs["dram_read"].value
        ax.plot([low, high], [dram * low, dram * high], color="0.3", linewidth=1,
                label=f"DRAM read {dram:.4g} GB/s")
        for name, style in (("ffma", ":"), ("imma", "-.")):
            ax.plot([low, high], [roofs[name].value] * 2, style, color="0.3", linewidth=1,
                    label=f"{name.upper()} {roofs[name].value:.4g} GOPS")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("operations / byte")
    ax.set_ylabel("GOPS")
    ax.set_title("products against the measured roofs")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize="x-small", ncol=2)
    save_figure(fig, plots / "products_roofline")


# --- Analysis ------------------------------------------------------------------------------


def analyze(micro: Path, layout: Path, out: Path) -> int:
    try:
        import numpy  # noqa: F401  (the environment of the analysis tools)
    except ImportError as error:
        raise DataError(f"NumPy cannot be imported ({error}): run scripts/setup_python.sh") \
            from error
    roofs = roofs_of(read_rows(micro, MICRO_COLUMNS, "micro schema 1"))
    points = points_of(read_rows(layout, LAYOUT_COLUMNS, "layout schema 1"))
    index = Index(points)
    dims = dimensions_of(points)
    steps = steps_of(index, dims)
    pyplot()  # matplotlib is required before anything is written

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "roofs.csv", ROOF_COLUMNS, [
        [r.name, f"{r.value:.7g}", r.unit, r.bench, r.kernel, r.size_bytes, str(r.rounds),
         optional(r.mhz), optional(r.ops_per_clk_sm)] for r in roofs])
    write_csv(out / "layout_summary.csv", SUMMARY_COLUMNS, summary_rows(points))
    write_csv(out / "layout_steps.csv", STEP_COLUMNS, step_rows(steps))
    for r in roofs:
        print(f"ROOF {r.name} {r.value:.6g} {r.unit}")

    for family in FAMILIES:
        for d in dims:
            pairs = [(c, w) for c, w in pairs_of(steps, (family,)) if c.dim is d]
            if not pairs:
                continue
            col_loss = worst([(loss(c.t, w.t), c.replicas) for c, w in pairs])
            row_loss = worst([(loss(w.t, c.t), c.replicas) for c, w in pairs])
            print(f"LAYOUT_FAMILY {family} {d.name} "
                  f"max_loss_col={percent(col_loss[0])}@{col_loss[1]} "
                  f"max_loss_row={percent(row_loss[0])}@{row_loss[1]}")
    single = verdict(pairs_of(steps, FAMILIES))
    dense = verdict(pairs_of(steps, ("dense_fp32", "dense_int8")))
    sparse = verdict(pairs_of(steps, ("sparse_fp32", "sparse_int8")))
    print(f"LAYOUT_VERDICT single={single} dense={dense} sparse={sparse}")

    plots = out / "plots"
    plot_steps(plots, steps, dims)
    plot_roofline(plots, points, {r.name: r for r in roofs})
    print("MICRO_DONE")
    return EXIT_OK


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise UsageError(message)


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    parser = Parser(prog=PROG, description="Analysis of the microbenchmarks of phase 08: measured "
                                           "roofs and the layout rule U5.")
    commands = parser.add_subparsers(dest="command", required=True, parser_class=Parser)
    analyze_parser = commands.add_parser("analyze", help="roofs, steps, verdict and plots")
    analyze_parser.add_argument("--micro", required=True, help="CSV of micro schema 1")
    analyze_parser.add_argument("--layout", required=True, help="CSV of layout schema 1")
    analyze_parser.add_argument("--out", required=True, help="output folder")
    return parser.parse_args(list(argv))


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_arguments(sys.argv[1:] if argv is None else argv)
        return analyze(Path(args.micro), Path(args.layout), Path(args.out))
    except UsageError as error:
        print(f"{PROG}: {error}", file=sys.stderr)
        return EXIT_USAGE
    except (DataError, OSError) as error:
        print(f"{PROG}: {error}", file=sys.stderr)
        return EXIT_DATA


if __name__ == "__main__":
    sys.exit(main())
