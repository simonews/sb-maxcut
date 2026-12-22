#!/usr/bin/env python3
"""python/sbmc_e2.py, the analysis of the tuning E2 (F07-C3, sections 5.3 and 5.7).

Run by CTest as:
  <python> -I -B test_sbmc_e2.py --pyroot <root>/python --root <root> --workdir <build>/tests/e2
The test writes fake campaigns to --workdir: a TOML file and the files of results schema 2 and
the replica files of three configurations of SA (R 4, 2 repetitions): A (S 1000, t_run 10 and
20 ms, best cuts per replica [200, 199, 198, 197] and [196, 199, 200, 194]), B (S 2000, 40 and
60 ms, [200, 200, 199, 199] and [200, 199, 199, 198]) and C (S 4000, 100 and 120 ms,
[200, 200, 200, 199] and [200, 200, 200, 200]). Checks (values of cldArchitect, verifica/f07/
c3_ref.py; floats with a relative tolerance of 1e-12):
1. target 200: successes A 2, B 3, C 7 at 1000, TTS99 60.0294208473832, 122.47698473569484 and
   110.0, the interval of A [19.330677796359478, 232.85873270020147]; at 995 (199) successes 4, 7,
   8 and TTS99 24.914460711655217, 50.0, 110.0; at 990 (198) 5, 8, 8 and 17.60692612340843,
   50.0, 110.0; the choice A at the level 1000, in selected.csv and on stdout;
2. target 201: no success at 1000 (TTS99 empty), the choice at 995 (value 200): A with
   60.0294208473832;
3. every replica far from the target, even at 990: the choice "none";
4. best-found: the target is the largest best_cut of the stage and of the grid, also when the
   grid beats the stage (here 200 against 199 of the stage), and the line on stdout says so;
5. the plots exist, PDF and PNG, not empty; exit status 0 and the last line E2_DONE;
6. an instance with a dSB (G2) grid only has no SA entry in selected.csv, stdout or the plots;
7. phase 21 (F21-C1): a family of two evaluation instances gives two equal rows of selected.csv,
   no family one row with an empty evaluation_instance; the column grid_edge (the choice A on
   the border of steps: steps_min; a choice inside the grid: empty; a grid of two values of a
   and two of steps with the choice on both borders: steps_max;a_max) and the stdout lines with
   "edge=";
8. --previous: against an earlier campaign with the same configurations 9 common rows (3
   configurations, 3 levels) and 9 equal; with a different configuration 8 equal and the
   column equal 0 of the different one; with another target nothing equal and the choice moved
   from the level 1000 to 995 (selection_change.csv, the lines E2_PREVIOUS and E2_SELECTION);
   without the option neither file is written; a selected.csv of phase 11 (without grid_edge)
   stays readable by sbmc_g5.py;
9. the labels of the x axis of tts_e2 are rotated when they are long or many.

Exit status: 0 passed, 1 failed, 77 when NumPy or matplotlib cannot be imported. The last line is
"E2_VERDICT: PASS", "E2_VERDICT: FAIL" or "E2_VERDICT: SKIP".
"""

from __future__ import annotations

import argparse
import csv
import platform
import shutil
import subprocess
import sys
from pathlib import Path

EXIT_PASS, EXIT_FAIL, EXIT_SKIP = 0, 1, 77
TOLERANCE = 1e-12
CONFIGS = {  # steps -> (t_run of the two repetitions, best cuts of the replicas per repetition)
    1000: ((10.0, 20.0), ([200, 199, 198, 197], [196, 199, 200, 194])),
    2000: ((40.0, 60.0), ([200, 200, 199, 199], [200, 199, 199, 198])),
    4000: ((100.0, 120.0), ([200, 200, 200, 199], [200, 200, 200, 200])),
}
EXPECTED_200 = {  # level -> successes and TTS99 of A, B, C
    1000: ([2, 3, 7], [60.0294208473832, 122.47698473569484, 110.0]),
    995: ([4, 7, 8], [24.914460711655217, 50.0, 110.0]),
    990: ([5, 8, 8], [17.60692612340843, 50.0, 110.0]),
}


class Report:
    def __init__(self) -> None:
        self.failures = 0

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        print(f"E2 {name}: {'PASS' if ok else 'FAIL'}" + (f" ({detail})" if detail else ""))
        if not ok:
            self.failures += 1


def close(text: str, value: float) -> bool:
    try:
        return abs(float(text) - value) <= TOLERANCE * abs(value)
    except ValueError:
        return False


def write_config(sc, folder: Path, instance: str, config: str, steps: int, times, cuts,
                 target: int | None, seed_time: int, *, method: str = "sa",
                 variant: str = "c2") -> None:
    """The results file (schema 2) and the replica file of one configuration."""
    replicas = len(cuts[0])
    rows, replica_rows = [], []
    for rep, (t_run, values) in enumerate(zip(times, cuts)):
        stamp = f"2026-11-22T10:{seed_time:02d}:{rep:02d}Z"
        row = {c: "" for c in sc.RESULTS_COLUMNS_2}
        row.update({
            "schema_version": "2", "timestamp": stamp, "git_hash": "test", "dirty": "0",
            "host": "test", "os": "test", "compiler": "test", "algo": method, "variant": variant,
            "instance": instance, "n": "24", "nnz": "96", "replicas": str(replicas),
            "steps": str(steps), "beta0": "0.5", "beta1": "2", "seed": "1", "rep": str(rep),
            "t_setup_ms": "0.1", "t_solve_ms": repr(t_run + 1.0), "t_step_us": "1",
            "best_cut": str(max(values)), "mean_cut": format(sum(values) / replicas, ".3f"),
            "first_replica": str(rep * replicas), "threads": "2", "t_prep_ms": "0.5",
            "t_run_ms": repr(t_run), "t_check_ms": "0.5", "cpu_affinity": "0-1",
            "run_tag": config, "notes": "fake"})
        if method in ("dsb", "bsb"):
            row.update(beta0="", beta1="", dt="0.5", c0="0.1", dt_rule="auto", c0_rule="sigma")
        if method == "bsb":
            row.update(eval_every="50")
        if target is None:
            row["target_source"] = "none"
        else:
            row.update({"target": str(target), "target_source": "user",
                        "n_success": str(sum(v >= target for v in values)),
                        "p_s": repr(sum(v >= target for v in values) / replicas)})
        rows.append([row[c] for c in sc.RESULTS_COLUMNS_2])
        for k, value in enumerate(values):
            replica_rows.append(["1", stamp, instance, method, variant, str(replicas), str(steps),
                                 "1", str(rep), str(rep * replicas + k), str(value),
                                 str(steps - 1), str(value)])
    sc.write_csv(folder / instance / method / f"{config}.csv", sc.RESULTS_COLUMNS_2, rows)
    sc.write_csv(folder / "raw" / instance / method / f"{config}_replicas.csv",
                 sc.REPLICA_COLUMNS, replica_rows)


def fake_campaign(sc, work: Path, name: str, target: str, file_target: int, cuts_shift: int = 0,
                  stage_best: int | None = None, family: str | None = '"fy"',
                  configs: dict | None = None) -> Path:
    """A campaign with the configurations A, B, C (and a stage when stage_best is given).

    family is the TOML value of the key (None: no key); configs replaces CONFIGS."""
    configs = CONFIGS if configs is None else configs
    folder = work / name
    toml = work / f"{name}.toml"
    stage = ""
    if stage_best is not None:
        stage = ('[[stage]]\nname = "target"\ninstance = "fx"\n'
                 'runs = [ { method = "sa", a = 1.0, b = 2.0, steps = 5000, reps = 1, '
                 "warmup = 0 } ]\n")
    toml.write_text(
        f'[campaign]\nname = "{name}"\noutput = "{folder}"\nsbmc_run = "none"\n'
        'sbmc_spectrum = "none"\nreplicas = 4\nthreads = 2\nreps = 2\nwarmup = 0\nseed = 1\n'
        f'[[instance]]\nid = "fx"\nargs = ["--instance", "fx.rudy"]\ntarget = {target}\n'
        + ("" if family is None else f"family = {family}\n")
        + '[[method]]\nid = "sa"\nvariant = "c2"\na = [1.0]\nb = [2.0]\n'
        f"steps = {{ fx = {list(configs)} }}\n" + stage, encoding="utf-8")
    for k, (steps, (times, cuts)) in enumerate(configs.items()):
        shifted = [[c - cuts_shift for c in values] for values in cuts]
        write_config(sc, folder, "fx", f"sa_a1.0_b2.0_S{steps}", steps, times, shifted,
                     file_target, k)
    if stage_best is not None:
        write_config(sc, folder, "fx", "target_sa_a1.0_b2.0_S5000", 5000, (300.0,),
                     ([stage_best, stage_best - 3, stage_best - 5, stage_best - 1],), None, 30)
    return toml


def grid_campaign(sc, work: Path, name: str, grid: dict) -> Path:
    """A campaign with SA configurations a x steps (b 2.0); grid maps (a, steps) to
    (t_run of the two repetitions, best cuts per repetition); target 200, no family."""
    folder = work / name
    toml = work / f"{name}.toml"
    values_a = sorted({a for a, _ in grid})
    values_steps = sorted({steps for _, steps in grid})
    toml.write_text(
        f'[campaign]\nname = "{name}"\noutput = "{folder}"\nsbmc_run = "none"\n'
        'sbmc_spectrum = "none"\nreplicas = 4\nthreads = 2\nreps = 2\nwarmup = 0\nseed = 1\n'
        '[[instance]]\nid = "fx"\nargs = ["--instance", "fx.rudy"]\ntarget = 200\n'
        f'[[method]]\nid = "sa"\nvariant = "c2"\na = {values_a}\nb = [2.0]\n'
        f"steps = {{ fx = {values_steps} }}\n", encoding="utf-8")
    for k, ((a, steps), (times, cuts)) in enumerate(grid.items()):
        write_config(sc, folder, "fx", f"sa_a{a}_b2.0_S{steps}", steps, times, cuts, 200, k)
    return toml


def filtered_stderr(text: str) -> str:
    """Ignore only the two known Kaggle sitecustomize diagnostic lines."""
    ignored = {"Error in sitecustomize; set PYTHONVERBOSE for traceback:",
               "ModuleNotFoundError: No module named 'wrapt'"}
    return "".join(line for line in text.splitlines(keepends=True)
                   if line.rstrip("\r\n") not in ignored)


def read(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser(description="Checks of python/sbmc_e2.py.")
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
        print("E2_VERDICT: SKIP")
        return EXIT_SKIP
    pyroot = Path(args.pyroot).resolve()
    sys.path.insert(0, str(pyroot))
    import sbmc_campaign as sc
    import sbmc_e2 as e2

    work = Path(args.workdir).resolve()
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    report = Report()

    def analyze(toml: Path) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-I", "-B", str(pyroot / "sbmc_e2.py"), "--root",
                               str(Path(args.root).resolve()), "analyze", str(toml)],
                              capture_output=True, text=True, check=False, timeout=600)

    # 1. Target 200.
    toml = fake_campaign(sc, work, "t200", "200", 200)
    result = analyze(toml)
    report.check("target 200: exit 0, last line E2_DONE", result.returncode == 0
                 and result.stdout.strip().endswith("E2_DONE"),
                 f"exit {result.returncode}: {result.stderr.strip()[:300]}")
    if result.returncode == 0:
        summary = read(work / "t200" / "e2_summary.csv")
        for level, (successes, tts) in EXPECTED_200.items():
            rows = [r for r in summary if r["level_permille"] == str(level)]
            got_s = [int(r["successes"]) for r in rows]
            got_t = [r["tts99_ms"] for r in rows]
            report.check(f"target 200, level {level}: successes and TTS99 of A, B, C",
                         got_s == successes and all(close(g, e) for g, e in zip(got_t, tts))
                         and len(rows) == 3, f"successes {got_s}, TTS99 {got_t}")
        a = next(r for r in summary if r["level_permille"] == "1000"
                 and r["config_id"] == "sa_a1.0_b2.0_S1000")
        report.check("target 200: interval of TTS99 of A at 1000",
                     close(a["tts99_lo_ms"], 19.330677796359478)
                     and close(a["tts99_hi_ms"], 232.85873270020147),
                     f"[{a['tts99_lo_ms']}, {a['tts99_hi_ms']}]")
        selected = read(work / "t200" / "selected.csv")
        report.check("target 200: the choice A at the level 1000",
                     len(selected) == 1 and selected[0]["config_id"] == "sa_a1.0_b2.0_S1000"
                     and selected[0]["level_permille"] == "1000"
                     and selected[0]["evaluation_instance"] == "fy"
                     and "E2 fx sa level=1000 config=sa_a1.0_b2.0_S1000 tts99_ms=60.0294208473832"
                     in result.stdout, f"{selected}")
        plots = work / "t200" / "plots"
        names = [plots / f"{stem}.{ext}" for stem in ("sens_fx_sa", "tts_e2")
                 for ext in ("pdf", "png")]
        report.check("plots: sens_fx_sa and tts_e2, PDF and PNG, not empty",
                     all(p.exists() and p.stat().st_size > 1000 for p in names),
                     ", ".join(f"{p.name} {p.stat().st_size if p.exists() else 'missing'}"
                               for p in names))

    # 2. Target 201: nothing at 1000, the choice at 995.
    result = analyze(fake_campaign(sc, work, "t201", "201", 200))
    ok = result.returncode == 0
    if ok:
        summary = read(work / "t201" / "e2_summary.csv")
        at_1000 = [r["tts99_ms"] for r in summary if r["level_permille"] == "1000"]
        selected = read(work / "t201" / "selected.csv")
        ok = (at_1000 == ["", "", ""] and selected[0]["level_permille"] == "995"
              and selected[0]["config_id"] == "sa_a1.0_b2.0_S1000"
              and close(selected[0]["tts99_ms"], 60.0294208473832))
    report.check("target 201: no success at 1000, the choice A at 995", ok,
                 f"exit {result.returncode}: {result.stderr.strip()[:300]}")

    # 3. No success at all: "none".
    result = analyze(fake_campaign(sc, work, "tnone", "200", 200, cuts_shift=100))
    ok = result.returncode == 0
    if ok:
        selected = read(work / "tnone" / "selected.csv")
        ok = (selected[0]["config_id"] == "none" and selected[0]["level_permille"] == ""
              and "E2 fx sa level=none config=none tts99_ms=none" in result.stdout)
    report.check("no success even at 990: the choice none", ok,
                 f"exit {result.returncode}: {result.stderr.strip()[:300]}")

    # 4. best-found: the grid (200) beats the stage (199); then the stage (205) beats the grid.
    for name, stage_best, expected in (("found_grid", 199, 200), ("found_stage", 205, 205)):
        result = analyze(fake_campaign(sc, work, name, '"best-found"', 200,
                                       stage_best=stage_best))
        ok = result.returncode == 0
        if ok:
            selected = read(work / name / "selected.csv")
            raised = f"best-found target raised from {stage_best} (stages) to 200 (grid)"
            ok = (selected[0]["target"] == str(expected)
                  and selected[0]["target_source"] == "best_found"
                  and ((raised in result.stdout) == (expected == 200)))
        report.check(f"best-found with the stage at {stage_best}: target {expected}", ok,
                     f"exit {result.returncode}: {result.stdout.strip()[:200]} "
                     f"{result.stderr.strip()[:200]}")

    toml = fake_campaign(sc, work, "mixed", "200", 200)
    content = toml.read_text(encoding="utf-8").replace(
        '[[method]]\nid = "sa"',
        '[[instance]]\nid = "dense"\nargs = ["--dense", "24", "--instance-seed", "1"]\n'
        'target = 200\n[[method]]\nid = "sa"', 1)
    toml.write_text(content + '[[method]]\nid = "dsb"\nvariant = "g2"\nf = [1.0]\n'
                    'c0 = ["sigma"]\nsteps = { dense = [1000] }\n', encoding="utf-8")
    mixed = work / "mixed"
    times, cuts = CONFIGS[1000]
    write_config(sc, mixed, "dense", "dsb_f1.0_csigma_M1000", 1000, times, cuts, 200, 1,
                 method="dsb", variant="g2")
    result = analyze(toml)
    ok = result.returncode == 0
    if ok:
        selected = read(mixed / "selected.csv")
        plots = mixed / "plots"
        files = {path.name for path in plots.iterdir()}
        expected = {f"{stem}.{ext}" for stem in ("sens_fx_sa", "sens_dense_dsb", "tts_e2")
                    for ext in ("pdf", "png")}
        ok = ([(row["tuning_instance"], row["method"]) for row in selected]
              == [("fx", "sa"), ("dense", "dsb")] and "E2 dense dsb " in result.stdout
              and "E2 dense sa " not in result.stdout and files == expected
              and all((plots / name).stat().st_size > 1000 for name in expected))
    report.check("mixed grid: only configured pairs in selected.csv, stdout and plots", ok,
                 f"exit {result.returncode}: {result.stderr.strip()[:300]}")
    report.check("dSB uses its G2 label", e2.method_label("dsb", "g2") == "dSB (G2)", "")

    ballistic = work / "ballistic"
    toml = work / "ballistic.toml"
    toml.write_text(content.split("[[instance]]")[0].replace(str(mixed), str(ballistic))
                    + '[[instance]]\nid = "fx"\nargs = ["--instance", "fx.rudy"]\n'
                    'target = 200\nfamily = "fy"\n[[method]]\nid = "bsb"\n'
                    'variant = "g6-fp32"\nf = [1.0]\nc0 = ["sigma"]\neval_every = 50\n'
                    'steps = {fx = [1000]}\n')
    write_config(sc, ballistic, "fx", "bsb_f1.0_csigma_M1000", 1000, times, cuts, 200, 1,
                 method="bsb", variant="g6-fp32")
    result = analyze(toml)
    ok = result.returncode == 0
    if ok:
        choice = read(ballistic / "selected.csv")[0]
        ok = (choice["method"] == "bsb" and choice["evaluation_instance"] == "fy"
              and choice["config_id"] == "bsb_f1.0_csigma_M1000" and choice["f"] == "1.0"
              and choice["c0_rule"] == "sigma" and choice["level_permille"] == "1000"
              and (ballistic / "plots/sens_fx_bsb.pdf").is_file())
    report.check("bSB tuning and transfer", ok, result.stderr[:300])

    # 7. Family with several evaluation instances and grid_edge (F21-C1).
    wanted = {"two": ('["fy", "fz"]', ["fy", "fz"]), "none": (None, [""]),
              "one": ('["fy"]', ["fy"])}
    for name, (family, names) in wanted.items():
        result = analyze(fake_campaign(sc, work, f"family_{name}", "200", 200, family=family))
        ok = result.returncode == 0
        detail = result.stderr.strip()[:300]
        if ok:
            rows = read(work / f"family_{name}" / "selected.csv")
            same = all({k: v for k, v in row.items() if k != "evaluation_instance"}
                       == {k: v for k, v in rows[0].items() if k != "evaluation_instance"}
                       for row in rows)
            lines = [line for line in result.stdout.splitlines() if line.startswith("E2 fx sa ")]
            ok = ([row["evaluation_instance"] for row in rows] == names and same
                  and rows[0]["config_id"] == "sa_a1.0_b2.0_S1000"
                  and rows[0]["grid_edge"] == "steps_min" and list(rows[0])
                  == e2.SELECTED_COLUMNS and e2.SELECTED_COLUMNS[-1] == "grid_edge"
                  and lines == ["E2 fx sa level=1000 config=sa_a1.0_b2.0_S1000 "
                                "tts99_ms=60.0294208473832 edge=steps_min"])
            detail = f"{rows}"
        report.check(f"family {name}: {len(names)} row(s) of selected.csv, edge steps_min", ok,
                     detail[:300])

    middle = {1000: ((10.0, 10.0), ([190, 190, 190, 190], [190, 190, 190, 190])),
              2000: ((10.0, 10.0), ([200, 200, 200, 200], [200, 200, 200, 200])),
              4000: ((100.0, 120.0), ([200, 200, 200, 199], [200, 200, 200, 200]))}
    result = analyze(fake_campaign(sc, work, "edge_middle", "200", 200, configs=middle))
    rows = read(work / "edge_middle" / "selected.csv") if result.returncode == 0 else []
    report.check("grid_edge empty and edge=- for a choice inside the grid",
                 len(rows) == 1 and rows[0]["config_id"] == "sa_a1.0_b2.0_S2000"
                 and rows[0]["grid_edge"] == "" and "config=sa_a1.0_b2.0_S2000 " in result.stdout
                 and " edge=-" in result.stdout, f"exit {result.returncode}: {rows}")

    poor = ((10.0, 10.0), ([190, 190, 190, 190], [190, 190, 190, 190]))
    good = ((10.0, 10.0), ([200, 200, 200, 200], [200, 200, 200, 200]))
    result = analyze(grid_campaign(sc, work, "edge_two", {
        (1.0, 1000): poor, (1.0, 2000): poor, (2.0, 1000): poor, (2.0, 2000): good}))
    rows = read(work / "edge_two" / "selected.csv") if result.returncode == 0 else []
    report.check("grid_edge of a choice on two borders: steps_max;a_max",
                 len(rows) == 1 and rows[0]["config_id"] == "sa_a2.0_b2.0_S2000"
                 and rows[0]["grid_edge"] == "steps_max;a_max"
                 and "tts99_ms=10.0 edge=steps_max;a_max" in result.stdout,
                 f"exit {result.returncode}: {rows} {result.stderr.strip()[:200]}")
    report.check("grid_edges: a dimension with one value is not named",
                 e2.grid_edges({"steps": 1.0, "a": 1.0, "b": 2.0, "f": None},
                               {"steps": {1.0, 2.0}, "a": {1.0}, "b": {2.0}, "f": set()})
                 == "steps_min" and e2.grid_edges({"steps": 2.0, "a": 4.0, "b": 3.0, "f": 0.5},
                                                  {"steps": {1.0, 2.0}, "a": {0.5, 4.0},
                                                   "b": {2.0, 3.0}, "f": {0.5, 1.0}})
                 == "steps_max;a_max;b_max;f_min")

    # 8. --previous.
    def compare(now: Path, previous: str, *extra: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-I", "-B", str(pyroot / "sbmc_e2.py"), "--root",
                               str(Path(args.root).resolve()), "analyze", str(now), "--previous",
                               str(work / previous), *extra], capture_output=True, text=True,
                              check=False, timeout=600)

    levels = (1000, 995, 990)
    columns = e2.COMPARISON_COLUMNS
    changed = dict(CONFIGS)
    changed[4000] = ((100.0, 120.0), ([200, 199, 199, 199], [200, 200, 199, 199]))
    result = compare(fake_campaign(sc, work, "now_same", "200", 200), "t200")
    ok = (result.returncode == 0 and "E2_PREVIOUS common=9 equal=9" in result.stdout
          and "E2_SELECTION fx sa previous=sa_a1.0_b2.0_S1000@1000 "
          "now=sa_a1.0_b2.0_S1000@1000" in result.stdout
          and result.stdout.strip().endswith("E2_DONE"))
    rows = read(work / "now_same" / "previous_comparison.csv") if ok else []
    ok = (ok and list(rows[0]) == columns and len(rows) == 9
          and all(row["equal"] == "1" and float(row["ratio"]) == 1.0 for row in rows)
          and sorted({int(row["level_permille"]) for row in rows}, reverse=True) == list(levels))
    report.check("--previous with the same configurations: 9 common, 9 equal, same choice", ok,
                 f"exit {result.returncode}: {result.stdout[-300:]} {result.stderr[:200]}")
    change = read(work / "now_same" / "selection_change.csv") if ok else []
    report.check("selection_change.csv: one row, level, config, TTS99 and edge before and now",
                 ok and len(change) == 1 and list(change[0]) == e2.CHANGE_COLUMNS
                 and change[0]["tuning_instance"] == "fx" and change[0]["method"] == "sa"
                 and change[0]["config_id_previous"] == change[0]["config_id"]
                 == "sa_a1.0_b2.0_S1000" and change[0]["level_permille_previous"] == "1000"
                 and close(change[0]["tts99_ms_previous"], 60.0294208473832)
                 and change[0]["grid_edge_previous"] == change[0]["grid_edge"] == "steps_min",
                 f"{change}")

    result = compare(fake_campaign(sc, work, "now_diff", "200", 200, configs=changed), "t200")
    rows = read(work / "now_diff" / "previous_comparison.csv") if result.returncode == 0 else []
    different = [(row["config_id"], row["level_permille"], row["successes_previous"],
                  row["successes"]) for row in rows if row["equal"] == "0"]
    report.check("--previous with a different configuration: 9 common, 8 equal, the different "
                 "one with its successes", "E2_PREVIOUS common=9 equal=8" in result.stdout
                 and different == [("sa_a1.0_b2.0_S4000", "1000", "7", "3")],
                 f"exit {result.returncode}: {different} {result.stderr.strip()[:200]}")

    result = compare(fake_campaign(sc, work, "now_201", "201", 200), "t200")
    change = read(work / "now_201" / "selection_change.csv") if result.returncode == 0 else []
    report.check("--previous with another target: nothing equal, the choice moved to 995",
                 "E2_PREVIOUS common=9 equal=0" in result.stdout
                 and "E2_SELECTION fx sa previous=sa_a1.0_b2.0_S1000@1000 "
                 "now=sa_a1.0_b2.0_S1000@995" in result.stdout and len(change) == 1
                 and change[0]["level_permille_previous"] == "1000"
                 and change[0]["level_permille"] == "995",
                 f"exit {result.returncode}: {result.stdout[-300:]}")

    result = analyze(fake_campaign(sc, work, "now_plain", "200", 200))
    report.check("without --previous: neither comparison file is written",
                 result.returncode == 0 and "E2_PREVIOUS" not in result.stdout
                 and not (work / "now_plain" / "previous_comparison.csv").exists()
                 and not (work / "now_plain" / "selection_change.csv").exists(),
                 f"exit {result.returncode}")

    result = compare(work / "now_same.toml", "does_not_exist")
    report.check("--previous with a missing folder: exit 1, a message that names the file",
                 result.returncode == 1 and "e2_summary.csv" in result.stderr
                 and filtered_stderr(result.stderr).startswith("sbmc_e2: "),
                 f"{result.returncode}: "
                 f"{result.stderr.strip()[:200]}")

    # A phase 11 selected.csv (21 columns, without grid_edge) is still read by sbmc_g5.py.
    import sbmc_g5 as g5
    old_selected = work / "old_selected"
    old_selected.mkdir()
    sc.write_csv(old_selected / "selected.csv", e2.SELECTED_COLUMNS_F11, [])
    sc.write_csv(old_selected / "selected_new.csv", e2.SELECTED_COLUMNS, [])
    report.check("sbmc_g5 reads selected.csv with and without grid_edge",
                 g5.selected_columns(old_selected / "selected.csv") == e2.SELECTED_COLUMNS_F11
                 and g5.selected_columns(old_selected / "selected_new.csv")
                 == e2.SELECTED_COLUMNS and len(e2.SELECTED_COLUMNS_F11) == 21)

    # 9. Labels of the x axis of tts_e2.
    report.check("tick_rotation: 0 for few short ids, 45 for a long id or more than 6 ids",
                 e2.tick_rotation(["G23", "G58", "G60", "G77", "G44", "G49"]) == 0
                 and e2.tick_rotation(["dense_n20000_s1"]) == 45
                 and e2.tick_rotation([f"G{k}" for k in range(7)]) == 45
                 and e2.tick_rotation([]) == 0)

    verdict = "PASS" if report.failures == 0 else "FAIL"
    print(f"E2_VERDICT: {verdict}")
    return EXIT_PASS if report.failures == 0 else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
