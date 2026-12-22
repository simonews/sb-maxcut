#!/usr/bin/env python3
"""sbmc_v1: V1 of phase 21 (reference document, sections 11 and 17.1, point 4): the parameters of
the trajectories of the demonstration and the plots ready for the presentation, from the files of
scripts/laptop/f21v1.sh in results/f21/v1 and from the campaign of E3.

Usage (from the repository root, or with --root):
  python3 python/sbmc_v1.py params --campaign TOML --instance ID --method ID [--instance-file FILE]
  python3 python/sbmc_v1.py analyze

params prints two lines for the configuration of the method on the instance (with the functions
of python/sbmc_campaign.py: load_campaign, expand_configs, parameters, results_path; exactly one
configuration, the transferred one of a method with steps "selected"):
  ARGS <options>: the options that the runner would pass to sbmc_run, restricted to those that
       sbmc_trajectory accepts (--dt, --dt-factor, --c0, --a0, --steps, --eval-every);
  ROW dt=<x> c0=<x> file=<CSV>: dt and c0 of the first row of the CSV of that configuration in
       the output of the campaign (the CSV is enough: the replica files are not in git).
--instance-file FILE replaces the file of the instance in the TOML (bench/configs/f18_e8_fp32.toml
names data/raw/gset/G22; data/gset/G22 has the same SHA-256); the runner does not read the file
of an instance to expand dSB and bSB configurations, so the option changes no output, it only
records which file f21v1.sh uses. Exit status 1 when the CSV is missing.

analyze reads results/f21/v1/params.csv (case, instance, algo, campaign, method, args, dt, c0,
steps, every, best_cut, target, check, params_equal; written by f21v1.sh) and the files
<case>_traj.csv.gz, <case>_cut.csv.gz and <case>_hist.csv.gz of sbmc_trajectory, and writes in
results/f21/v1/plots/ (PNG at 200 dpi and PDF, 10 x 5.6 inches, text of 14 pt, fixed colours):
  traj_<case>   the positions of the spins of replica 0 against the step, coloured by the sign of
                their last position, with p(t_m) / a0 = 1 - m / M (the state of step m is at
                t_m = m dt) on a secondary axis;
  hist_<case>   heat map step x position of replica 0 (all spins), colour = count, log scale;
  cut_<case>    the cut of every replica against the step, with the lines of the best-known value
                and of 99.5% and 99% of it;
  quality_time_<instance> for G22, G55, G81 and K2000 from the campaign of E3
                (bench/configs/f21_e3.toml): the methods dsb_g5 (dsb_g2k on K2000), dsb_c1, sa_c2
                and sa_g8; left panel the best cut (median over the repetitions) against T_batch
                (the median of t_run_ms), right panel the mean cut, x logarithmic, with the three
                lines; the points are the rows "point" of results/f21/e3/quality_equal_time.csv,
                which python/sbmc_e3.py analyze writes from the points of its plot quality_time
                (quality_table), so the raw replica files of E3, not in git, are not needed;
and results/f21/v1/v1_figures.csv (figure, source, description). Lines on stdout: "V1 <case>
best_cut=<x> target=<x> gap_pct=<x> check=<PASS|...> params=<equal|differ>", "V1_QT <instance>
points=<n>", "V1_DONE". Exit status: 0 success; 1 error in the data (a missing file, a case without
rows, NumPy or matplotlib missing); 2 error of the command line. Messages on stderr start with
"sbmc_v1: ". Standard library, NumPy and matplotlib (Agg backend).
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import gzip
import io
import sys
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sbmc_campaign as sc  # noqa: E402
import sbmc_e2  # noqa: E402
from sbmc_tts import RESULTS_COLUMNS_2  # noqa: E402

PROG = "sbmc_v1"
EXIT_OK, EXIT_DATA, EXIT_USAGE = 0, 1, 2
V1_DIR = Path("results/f21/v1")
E3_CONFIG = Path("bench/configs/f21_e3.toml")
ALLOWED = ("--dt", "--dt-factor", "--c0", "--a0", "--steps", "--eval-every")
PARAMS_COLUMNS = ["case", "instance", "algo", "campaign", "method", "args", "dt", "c0", "steps",
                  "every", "best_cut", "target", "check", "params_equal"]
QT_INSTANCES = ("G22", "G55", "G81", "K2000")
QT_METHODS = ("dsb_g5", "dsb_g2k", "dsb_c1", "sa_c2", "sa_g8")
COLOURS = {"dsb_g5": "#1f77b4", "dsb_g2k": "#1f77b4", "dsb_c1": "#2ca02c", "sa_c2": "#d62728",
           "sa_g8": "#ff7f0e"}
LABELS = {"dsb_g5": "dSB G5 (GPU)", "dsb_g2k": "dSB G2 (GPU)", "dsb_c1": "dSB C1 (CPU)",
          "sa_c2": "SA C2 (CPU)", "sa_g8": "SA G8 (GPU)"}
FIGURE_SIZE = (10.0, 5.6)
FONT_SIZE = 14
PNG_DPI = 200
LEVELS = ((1.0, "best known", "-"), (0.995, "99.5%", "--"), (0.99, "99%", ":"))


class UsageError(Exception):
    pass


class DataError(Exception):
    pass


# --- params --------------------------------------------------------------------------------


def configuration(campaign_path: Path, instance: str, method: str, instance_file: str | None,
                  root: Path) -> tuple[sc.Campaign, sc.Config]:
    campaign = sc.load_campaign(campaign_path)
    if instance not in [i.id for i in campaign.instances]:
        raise DataError(f"{campaign_path}: no instance {instance}")
    if method not in [m.id for m in campaign.methods]:
        raise DataError(f"{campaign_path}: no method {method}")
    if instance_file is not None:
        instances = tuple(dataclasses.replace(i, args=("--instance", instance_file))
                          if i.id == instance else i for i in campaign.instances)
        campaign = dataclasses.replace(campaign, instances=instances)
    configs = [c for c in sc.expand_configs(campaign, root)
               if c.instance.id == instance and c.method == method and c.stage == sc.GRID]
    if len(configs) != 1:
        raise DataError(f"{campaign_path}: {len(configs)} configurations of the method {method} "
                        f"on {instance} (one expected: a method with steps \"selected\")")
    return campaign, configs[0]


def restricted(args: list[str]) -> list[str]:
    """The pairs "--option value" of the runner that sbmc_trajectory accepts."""
    pairs = list(zip(args[::2], args[1::2]))
    return [x for option, value in pairs if option in ALLOWED for x in (option, value)]


def first_row(path: Path) -> dict[str, str]:
    try:
        with open(path, newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            row = next(reader, None)
    except FileNotFoundError:
        raise DataError(f"{path} missing: run the campaign of the configuration first") from None
    except OSError as error:
        raise DataError(f"cannot read {path}: {error.strerror}") from None
    if header != RESULTS_COLUMNS_2 or row is None or len(row) != len(header):
        raise DataError(f"{path}: not a results schema 2 file with rows")
    return dict(zip(header, row))


def params(campaign_path: Path, instance: str, method: str, instance_file: str | None,
           root: Path) -> int:
    campaign, config = configuration(root / campaign_path, instance, method, instance_file, root)
    args = restricted(sc.parameters(config, {}))
    csv_path = config.results_path(campaign)
    row = first_row(root / csv_path)
    print("ARGS " + " ".join(args))
    print(f"ROW dt={row['dt']} c0={row['c0']} file={csv_path}")
    return EXIT_OK


# --- analyze -------------------------------------------------------------------------------


def read_gzip_csv(path: Path) -> list[dict[str, str]]:
    try:
        with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(io.StringIO(handle.read())))
    except FileNotFoundError:
        raise DataError(f"{path} missing") from None
    except (OSError, EOFError) as error:
        raise DataError(f"cannot read {path}: {error}") from None


def read_params(path: Path) -> list[dict[str, str]]:
    try:
        with open(path, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            header = reader.fieldnames
    except FileNotFoundError:
        raise DataError(f"{path} missing: run scripts/laptop/f21v1.sh") from None
    if header != PARAMS_COLUMNS:
        raise DataError(f"{path}: the header is not {','.join(PARAMS_COLUMNS)}")
    if not rows:
        raise DataError(f"{path}: no case")
    return rows


def pyplot():
    try:
        import matplotlib
    except ImportError as error:
        raise DataError(f"matplotlib cannot be imported ({error}): run "
                        "scripts/setup_python.sh") from error
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": FONT_SIZE})
    return plt


def save(fig, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(stem.with_suffix(".png"), dpi=PNG_DPI)
    import matplotlib.pyplot as plt

    plt.close(fig)


def target_lines(ax, target: float) -> None:
    for fraction, label, style in LEVELS:
        value = fraction * target
        ax.axhline(value, color="black", linestyle=style, linewidth=1,
                   label=f"{label} ({value:.0f})")


def plot_traj(stem: Path, case: str, rows: list[dict[str, str]], steps: int) -> None:
    plt = pyplot()
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    mine = [r for r in rows if r["replica"] == "0"]
    spins = sorted({int(r["spin"]) for r in mine})
    for spin in spins:
        points = sorted((int(r["step"]), float(r["x"])) for r in mine if int(r["spin"]) == spin)
        colour = "#1f77b4" if points[-1][1] >= 0 else "#d62728"
        ax.plot([p[0] for p in points], [p[1] for p in points], color=colour, linewidth=1.2)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("step m")
    ax.set_ylabel("position x (replica 0)")
    ax.set_ylim(-1.08, 1.08)
    twin = ax.twinx()
    grid = list(range(steps + 1))
    twin.plot(grid, [(steps - m) / steps for m in grid], color="gray", linestyle="--",
              linewidth=1.2)
    twin.set_ylabel("p(t) / a0")
    twin.set_ylim(0, 1.05)
    ax.set_title(f"Bifurcation: {len(spins)} spins of {case} (blue: +1, red: -1)")
    fig.tight_layout()
    save(fig, stem)


def plot_hist(stem: Path, case: str, rows: list[dict[str, str]]) -> None:
    import numpy as np
    from matplotlib.colors import LogNorm

    plt = pyplot()
    steps = sorted({int(r["step"]) for r in rows})
    bins = sorted({int(r["bin"]) for r in rows})
    grid = np.zeros((len(bins), len(steps)))
    index = {s: k for k, s in enumerate(steps)}
    for r in rows:
        grid[int(r["bin"]), index[int(r["step"])]] = int(r["count"])
    masked = np.ma.masked_where(grid <= 0, grid)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    edges = steps + [steps[-1] + (steps[-1] - steps[-2] if len(steps) > 1 else 1)]
    image = ax.pcolormesh(edges, np.linspace(-1, 1, len(bins) + 1), masked, shading="flat",
                          norm=LogNorm(vmin=1, vmax=max(1.0, float(grid.max()))),
                          cmap="viridis")
    fig.colorbar(image, ax=ax, label="spins")
    ax.set_xlabel("step m")
    ax.set_ylabel("position x (replica 0)")
    ax.set_title(f"Positions of all spins against the step, {case}")
    fig.tight_layout()
    save(fig, stem)


def plot_cut(stem: Path, case: str, rows: list[dict[str, str]], target: float) -> None:
    plt = pyplot()
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    replicas = sorted({int(r["replica"]) for r in rows})
    for k, replica in enumerate(replicas):
        points = sorted((int(r["step"]), int(r["cut"])) for r in rows
                        if int(r["replica"]) == replica)
        ax.plot([p[0] for p in points], [p[1] for p in points], linewidth=1,
                color=plt.cm.tab10(k % 10), alpha=0.8)
    target_lines(ax, target)
    best = max(int(r["cut"]) for r in rows)
    ax.set_ylim(min(0.95 * target, 0.98 * best), 1.003 * target)
    ax.set_xlabel("step m")
    ax.set_ylabel("cut")
    ax.set_title(f"Cut of {len(replicas)} replicas against the step, {case}")
    ax.legend(loc="lower right", fontsize=11)
    fig.tight_layout()
    save(fig, stem)


def quality_points(root: Path) -> tuple[dict[str, dict[str, list[tuple[float, float, float]]]],
                                        dict[str, int]]:
    """The points of quality_time of python/sbmc_e3.py for QT_INSTANCES and QT_METHODS, read from
    the rows "point" of quality_equal_time.csv of the campaign of E3: per instance and method the
    list of (T_batch, mean cut, best cut), and the targets."""
    campaign = sc.load_campaign(root / E3_CONFIG)
    configs = [c for c in sc.expand_configs(campaign, root)
               if c.instance.id in QT_INSTANCES and c.method in QT_METHODS]
    targets = sbmc_e2.campaign_targets(campaign, configs, root, "V1")
    path = root / campaign.output / "quality_equal_time.csv"
    try:
        with open(path, newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    except FileNotFoundError:
        raise DataError(f"{path} missing: run python/sbmc_e3.py analyze first") from None
    result: dict[str, dict[str, list[tuple[float, float, float]]]] = {
        i: {} for i in QT_INSTANCES}
    for number, row in enumerate(rows, start=2):
        if (row.get("kind") != "point" or row.get("instance") not in QT_INSTANCES
                or row.get("method") not in QT_METHODS):
            continue
        try:
            point = (float(row["t_ms"]), float(row["mean_cut"]), float(row["best_cut"]))
        except (KeyError, TypeError, ValueError):
            raise DataError(f"{path}:{number}: t_ms, mean_cut and best_cut must be numbers") \
                from None
        result[row["instance"]].setdefault(row["method"], []).append(point)
    return result, {i: targets[i].value for i in QT_INSTANCES if i in targets}


def plot_quality(stem: Path, instance: str, series, target: float) -> None:
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE, sharey=True)
    for ax, column, title in ((axes[0], 2, "best cut"), (axes[1], 1, "mean cut")):
        for method, pts in series.items():
            pts = sorted(pts)
            ax.plot([p[0] for p in pts], [p[column] for p in pts], marker="o",
                    color=COLOURS[method], label=LABELS[method])
        target_lines(ax, target)
        ax.set_xscale("log")
        ax.set_xlabel("T_batch (ms)")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("cut (median over the repetitions)")
    axes[1].legend(fontsize=10, loc="lower right")
    fig.suptitle(f"Quality against time, {instance}")
    fig.tight_layout()
    save(fig, stem)


def short(value: float) -> str:
    return f"{value:.4g}"


def analyze(root: Path) -> int:
    out = root / V1_DIR
    plots = out / "plots"
    cases = read_params(out / "params.csv")
    figures: list[list[str]] = []
    lines = []
    for row in cases:
        case = row["case"]
        traj = read_gzip_csv(out / f"{case}_traj.csv.gz")
        cuts = read_gzip_csv(out / f"{case}_cut.csv.gz")
        hist = read_gzip_csv(out / f"{case}_hist.csv.gz")
        if not traj or not cuts or not hist:
            raise DataError(f"case {case}: a file without rows")
        try:
            steps, target = int(row["steps"]), int(row["target"])
        except ValueError:
            raise DataError(f"params.csv, case {case}: steps and target must be integers") from None
        plot_traj(plots / f"traj_{case}", case, traj, steps)
        plot_hist(plots / f"hist_{case}", case, hist)
        plot_cut(plots / f"cut_{case}", case, cuts, target)
        figures += [[f"traj_{case}", f"{case}_traj.csv.gz",
                     f"positions of 16 spins of replica 0 and p(t)/a0, {row['instance']}"],
                    [f"hist_{case}", f"{case}_hist.csv.gz",
                     f"heat map of the positions of replica 0 against the step, {row['instance']}"],
                    [f"cut_{case}", f"{case}_cut.csv.gz",
                     f"cut of every replica against the step with the target lines, "
                     f"{row['instance']}"]]
        best = max(int(r["cut"]) for r in cuts)
        if str(best) != row["best_cut"]:
            raise DataError(f"case {case}: best_cut {row['best_cut']} of params.csv, {best} in "
                            "the cut file")
        gap = (target - best) / target * 100
        params_text = "equal" if row["params_equal"] == "1" else "differ"
        lines.append(f"V1 {case} best_cut={best} target={target} gap_pct={short(gap)} "
                     f"check={row['check']} params={params_text}")
    points, targets = quality_points(root)
    for instance in QT_INSTANCES:
        series = points.get(instance, {})
        count = sum(len(p) for p in series.values())
        if series:
            plot_quality(plots / f"quality_time_{instance}", instance, series, targets[instance])
            figures.append([f"quality_time_{instance}", "bench/configs/f21_e3.toml (results/f21/"
                            "e3)", f"best and mean cut against T_batch, {instance}"])
        lines.append(f"V1_QT {instance} points={count}")
    lines.append("V1_DONE")
    sc.write_csv(out / "v1_figures.csv", ["figure", "source", "description"], figures)
    print("\n".join(lines))
    return EXIT_OK


class Parser(argparse.ArgumentParser):
    def error(self, message: str):
        raise UsageError(message)


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    parser = Parser(prog=PROG, description="V1 of phase 21: parameters and plots.")
    commands = parser.add_subparsers(dest="command", required=True, parser_class=Parser)
    p = commands.add_parser("params", help="the options of a configuration for sbmc_trajectory")
    p.add_argument("--campaign", required=True)
    p.add_argument("--instance", required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--instance-file")
    p.add_argument("--root", default=".")
    a = commands.add_parser("analyze", help="the plots of results/f21/v1 and of E3")
    a.add_argument("--root", default=".")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_arguments(sys.argv[1:] if argv is None else argv)
        root = Path(args.root)
        if not root.is_dir():
            raise UsageError(f"--root {args.root}: not a directory")
        if args.command == "params":
            return params(Path(args.campaign), args.instance, args.method, args.instance_file,
                          root)
        return analyze(root)
    except UsageError as error:
        print(f"{PROG}: {error}", file=sys.stderr)
        return EXIT_USAGE
    except (DataError, sc.DataError, sc.UsageError, ImportError) as error:
        print(f"{PROG}: {error}", file=sys.stderr)
        return EXIT_DATA


if __name__ == "__main__":
    sys.exit(main())
