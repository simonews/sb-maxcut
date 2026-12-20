#!/usr/bin/env python3
"""Checks of python/sbmc_v1.py (F21-C3), V1 of phase 21:

1. params on bench/configs/f18_e8_fp32.toml of the repository with the real row of G22
   (results/f18/e8/fp32/G22/bsb: f 0.5, lambda, M 250, eval_every 50): the options for
   sbmc_trajectory and dt, c0 and the file of the row; --instance-file accepted; exit 1 when the
   CSV of the configuration is missing (G63, in a root of the test with the row of G22 only) and
   2 for an invalid command line;
2. analyze on a synthetic tree in the work directory: a synthetic E3 (bench/configs/f21_e3.toml of
   the tree, with the method ids of the real one on G22, G55, G81 and K2000, two selection files,
   complete configurations written with write_config of test_sbmc_e3.py), analyzed first by
   python/sbmc_e3.py; three cases of sbmc_trajectory files (params.csv and the gzip CSV files):
   the lines V1 and V1_QT, the points of quality_time equal to those of quality_equal_time.csv of
   sbmc_e3.py, v1_figures.csv, the plots not empty; exit 1 for a best_cut that differs from the cut
   file and for a missing params.csv.

Usage: test_sbmc_v1.py --pyroot DIR --root REPO --workdir DIR
Exit status: 0 passed, 1 failed, 77 when NumPy or matplotlib cannot be imported. The last line is
"V1_VERDICT: PASS|FAIL|SKIP".
"""

from __future__ import annotations

import argparse
import csv
import gzip
import platform
import shutil
import subprocess
import sys
from pathlib import Path

EXIT_PASS, EXIT_FAIL, EXIT_SKIP = 0, 1, 77


class Report:
    def __init__(self) -> None:
        self.failures = 0

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        print(f"V1 {name}: {'PASS' if ok else 'FAIL'}" + (f" ({detail})" if detail else ""))
        if not ok:
            self.failures += 1


SELECTION_HEADER = ("tuning_instance,evaluation_instance,method,level_permille,config_id,a,b,f,"
                    "c0_rule,steps\n")
E3_TOML = """[campaign]
name = "f21_e3"
output = "results/f21/e3"
sbmc_run = "none"
sbmc_spectrum = "none"
replicas = 4
threads = 2
reps = 2
warmup = 0
seed = 1
{instances}
{methods}"""


def instance_text(name: str) -> str:
    return (f'\n[[instance]]\nid = "{name}"\nargs = ["--instance", "data/fake/{name}"]\n'
            "target = 200\n")


def method_text(name: str, algo: str, variant: str, extra: str) -> str:
    return (f'\n[[method]]\nid = "{name}"\nalgo = "{algo}"\nvariant = "{variant}"\n'
            'selection = ["sel/a.csv", "sel/b.csv"]\n' + extra)


def build_e3(root: Path, e3t, sc) -> None:
    """The synthetic E3 and its complete configurations."""
    (root / "sel").mkdir(parents=True)
    rows_a = ("G23,G22,dsb,1000,dsb_f1.0_csigma_M200,,,1.0,sigma,200\n"
              "G23,G22,sa,1000,sa_a1.0_b2.0_S100,1.0,2.0,,,100\n"
              "dense_n2000_s1,K2000,dsb,1000,dsb_f1.0_clambda_M200,,,1.0,lambda,200\n"
              "dense_n2000_s1,K2000,sa,1000,sa_a1.0_b2.0_S100,1.0,2.0,,,100\n")
    rows_b = ("G60,G55,dsb,995,dsb_f0.5_csigma_M200,,,0.5,sigma,200\n"
              "G60,G55,sa,995,sa_a2.0_b3.0_S100,2.0,3.0,,,100\n"
              "G77,G81,dsb,990,dsb_f1.0_csigma_M200,,,1.0,sigma,200\n"
              "G77,G81,sa,995,sa_a2.0_b2.0_S100,2.0,2.0,,,100\n")
    (root / "sel/a.csv").write_text(SELECTION_HEADER + rows_a, encoding="utf-8")
    (root / "sel/b.csv").write_text(SELECTION_HEADER + rows_b, encoding="utf-8")
    names = ("G22", "G55", "G81", "K2000")
    grid = "[method.steps]\n" + "".join(f"{i} = [100, 200]\n" for i in names)
    gset = "[method.steps]\n" + "".join(f"{i} = [100, 200]\n" for i in names[:3])
    methods = [
        method_text("dsb_g5", "dsb", "g5", 'instances = ["G22", "G55", "G81"]\n' + gset),
        method_text("dsb_g2k", "dsb", "g2", 'instances = ["K2000"]\n[method.steps]\n'
                    "K2000 = [100, 200]\n"),
        method_text("dsb_c1", "dsb", "c1", grid),
        method_text("sa_c2", "sa", "c2", grid),
        method_text("sa_g8", "sa", "g8", 'replicas = 8\ncompare = "sa_c2"\n' + grid),
        method_text("dsb_g2", "dsb", "g2", 'steps = "selected"\ninstances = ["G22"]\n'
                    'compare = "dsb_g5"\n'),
        method_text("dsb_c4", "dsb", "c4", 'steps = "selected"\ninstances = ["K2000"]\n'
                    'compare = "dsb_c1"\n'),
    ]
    text = E3_TOML.format(instances="".join(instance_text(i) for i in names),
                          methods="".join(methods))
    (root / "bench/configs").mkdir(parents=True)
    (root / "bench/configs/f21_e3.toml").write_text(text, encoding="utf-8")
    campaign = sc.load_campaign(root / "bench/configs/f21_e3.toml")
    for k, config in enumerate(sc.expand_configs(campaign, root)):
        base = 1.0 + (sum(map(ord, config.method + config.instance.id)) % 7) / 10
        times = (base * config.steps, base * config.steps * 1.1)
        cuts = tuple([196 + (rep + i + config.steps // 100) % 5 for i in range(config.replicas)]
                     for rep in range(2))
        e3t.write_config(sc, root / campaign.output, config.instance.id, config.method,
                         config.id, config.steps, times, cuts, 200, k % 60, algo=config.algo,
                         variant=config.variant)


def write_gzip(path: Path, header: str, rows: list[str]) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        handle.write(header + "\n" + "".join(r + "\n" for r in rows))


def build_cases(out: Path) -> dict[str, int]:
    """Three cases of files of sbmc_trajectory; returns their best cut."""
    out.mkdir(parents=True, exist_ok=True)
    cases = {"dsb_G22": ("G22", "dsb", 13359, 40), "bsb_G22": ("G22", "bsb", 13359, 25),
             "dsb_K2000": ("K2000", "dsb", 33337, 60)}
    best = {}
    lines = [",".join(["case", "instance", "algo", "campaign", "method", "args", "dt", "c0",
                       "steps", "every", "best_cut", "target", "check", "params_equal"])]
    for case, (instance, algo, target, steps) in cases.items():
        every = 1
        recorded = list(range(0, steps, every)) + [steps]
        traj = [f"{m},{r},{i},{(-1) ** i * min(1.0, 0.01 + m / steps):.6g},0.5"
                for m in recorded for r in range(4) for i in range(16)]
        cut = [f"{m},{r},{int(target * (0.9 + 0.09 * m / steps)) - r}"
               for m in range(steps + 1) for r in range(8)]
        hist = [f"{m},{b},{-1 + 2 * b / 40:.6g},{-1 + 2 * (b + 1) / 40:.6g},"
                f"{(1000 if b in (19, 20) else 0) if m == 0 else (500 if b in (0, 39) else 0)}"
                for m in recorded for b in range(40)]
        write_gzip(out / f"{case}_traj.csv.gz", "step,replica,spin,x,y", traj)
        write_gzip(out / f"{case}_cut.csv.gz", "step,replica,cut", cut)
        write_gzip(out / f"{case}_hist.csv.gz", "step,bin,lo,hi,count", hist)
        best[case] = max(int(c.split(",")[2]) for c in cut)
        lines.append(f"{case},{instance},{algo},bench/configs/f21_e3.toml,dsb_g2,--steps "
                     f"{steps} --dt auto,0.5,0.1,{steps},{every},{best[case]},{target},PASS,1")
    (out / "params.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return best


def main() -> int:
    parser = argparse.ArgumentParser(description="Checks of python/sbmc_v1.py.")
    parser.add_argument("--pyroot", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--workdir", required=True)
    args = parser.parse_args()
    print(f"python: {platform.python_version()} ({sys.executable})")
    try:
        import matplotlib  # noqa: F401
        import numpy  # noqa: F401
    except ImportError as error:
        print(f"missing: {error} (run scripts/setup_python.sh, then configure again)")
        print("V1_VERDICT: SKIP")
        return EXIT_SKIP
    pyroot = Path(args.pyroot).resolve()
    repo = Path(args.root).resolve()
    sys.path.insert(0, str(pyroot))
    sys.path.insert(0, str(repo / "tests/python"))
    import sbmc_campaign as sc
    import sbmc_v1
    import test_sbmc_e3 as e3t

    work = Path(args.workdir).resolve()
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    report = Report()

    def v1(*argv: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-I", "-B", str(pyroot / "sbmc_v1.py"), *argv],
                              capture_output=True, text=True, check=False, timeout=900)

    # 1. params on the real row of f18.
    result = v1("params", "--campaign", "bench/configs/f18_e8_fp32.toml", "--instance", "G22",
                "--method", "bsb", "--instance-file", "data/gset/G22", "--root", str(repo))
    row_file = "results/f18/e8/fp32/G22/bsb/bsb_f0.5_clambda_M250.csv"
    with open(repo / row_file, newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    want = ["ARGS --steps 250 --dt auto --dt-factor 0.5 --c0 lambda --eval-every 50",
            f"ROW dt={row['dt']} c0={row['c0']} file={row_file}"]
    report.check("params on f18_e8_fp32.toml, G22, bsb: ARGS and ROW of the real row",
                 result.returncode == 0 and result.stdout.splitlines() == want
                 and row["eval_every"] == "50" and row["steps"] == "250",
                 f"exit {result.returncode}: {result.stdout.strip()} {result.stderr.strip()}")
    # A root of its own with the campaign, its selection and the row of G22 only: the repository
    # has the rows of G55 and G63 too (results/f18/e8/fp32 is in git).
    alone = work / "f18root"
    for name in ("bench/configs/f18_e8_fp32.toml", "results/f18/e8/tune/selected.csv",
                 row_file):
        (alone / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / name, alone / name)
    result = v1("params", "--campaign", "bench/configs/f18_e8_fp32.toml", "--instance", "G63",
                "--method", "bsb", "--root", str(alone))
    report.check("params without the CSV of the configuration (G63): exit 1",
                 result.returncode == 1 and "missing" in result.stderr, result.stderr.strip())
    result = v1("params", "--campaign", "bench/configs/f18_e8_fp32.toml", "--root", str(repo))
    report.check("params without --instance and --method: exit 2", result.returncode == 2,
                 result.stderr.strip()[:120])

    # 2. analyze on a synthetic tree.
    tree = work / "tree"
    build_e3(tree, e3t, sc)
    result = subprocess.run([sys.executable, "-I", "-B", str(pyroot / "sbmc_e3.py"), "--root",
                             str(tree), "analyze", str(tree / "bench/configs/f21_e3.toml")],
                            capture_output=True, text=True, check=False, timeout=900)
    report.check("the synthetic E3 is analyzed by sbmc_e3.py", result.returncode == 0,
                 result.stderr.strip()[:300])
    best = build_cases(tree / "results/f21/v1")
    result = v1("analyze", "--root", str(tree))
    lines = result.stdout.splitlines()
    want = [f"V1 {case} best_cut={value} target={target} "
            f"gap_pct={(target - value) / target * 100:.4g} check=PASS params=equal"
            for (case, value), target in zip(best.items(), (13359, 13359, 33337))]
    with open(tree / "results/f21/e3/quality_equal_time.csv", newline="",
              encoding="utf-8") as handle:
        e3_points = [r for r in csv.DictReader(handle) if r["kind"] == "point"]
    counts = {i: sum(1 for r in e3_points if r["instance"] == i
                     and r["method"] in ("dsb_g5", "dsb_g2k", "dsb_c1", "sa_c2", "sa_g8"))
              for i in ("G22", "G55", "G81", "K2000")}
    report.check("analyze: exit 0, the V1 lines, V1_QT with the points of sbmc_e3.py, V1_DONE",
                 result.returncode == 0 and lines[:3] == want
                 and lines[3:7] == [f"V1_QT {i} points={n}" for i, n in counts.items()]
                 and lines[-1] == "V1_DONE" and all(n == 8 for n in counts.values()),
                 f"exit {result.returncode}: {result.stderr.strip()[:300]} {lines}")
    points, targets = sbmc_v1.quality_points(tree)
    mine = sorted((i, m, sc.number(p[0]), sc.number(p[1]), sc.number(p[2]))
                  for i, series in points.items() for m, pts in series.items() for p in pts)
    theirs = sorted((r["instance"], r["method"], r["t_ms"], r["mean_cut"], r["best_cut"])
                    for r in e3_points if r["method"] in ("dsb_g5", "dsb_g2k", "dsb_c1", "sa_c2",
                                                          "sa_g8")
                    and r["instance"] in ("G22", "G55", "G81", "K2000"))
    report.check("the points of quality_time equal to the points of quality_equal_time.csv of "
                 "sbmc_e3.py", mine == theirs and len(mine) == 32 and targets["G55"] == 200,
                 f"{len(mine)} {len(theirs)}")
    plots = tree / "results/f21/v1/plots"
    names = [f"{kind}_{case}" for case in best for kind in ("traj", "hist", "cut")]
    names += [f"quality_time_{i}" for i in ("G22", "G55", "G81", "K2000")]
    files = [plots / f"{name}.{ext}" for name in names for ext in ("png", "pdf")]
    with open(tree / "results/f21/v1/v1_figures.csv", newline="", encoding="utf-8") as handle:
        figures = list(csv.DictReader(handle))
    report.check("plots traj, hist, cut of the cases and quality_time of four instances, "
                 "v1_figures.csv", all(p.exists() and p.stat().st_size > 1000 for p in files)
                 and [f["figure"] for f in figures] == names,
                 ", ".join(p.name for p in files if not p.exists()))
    params = tree / "results/f21/v1/params.csv"
    text = params.read_text(encoding="utf-8")
    params.write_text(text.replace(f",{best['bsb_G22']},13359,", f",{best['bsb_G22'] + 1},13359,",
                                   1), encoding="utf-8")
    result = v1("analyze", "--root", str(tree))
    report.check("a best_cut of params.csv that differs from the cut file: exit 1",
                 result.returncode == 1 and "best_cut" in result.stderr, result.stderr.strip())
    params.unlink()
    result = v1("analyze", "--root", str(tree))
    report.check("no params.csv: exit 1", result.returncode == 1
                 and "params.csv missing" in result.stderr, result.stderr.strip())

    verdict = "PASS" if report.failures == 0 else "FAIL"
    print(f"V1_VERDICT: {verdict}")
    return EXIT_PASS if report.failures == 0 else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
