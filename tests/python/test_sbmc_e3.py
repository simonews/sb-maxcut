#!/usr/bin/env python3
"""python/sbmc_e3.py, the analysis of E3 on the CPU (F07-C3, sections 5.5 and 5.7).

Run by CTest as:
  <python> -I -B test_sbmc_e3.py --pyroot <root>/python --root <root> --workdir <build>/tests/e3
Checks (values of cldArchitect, verifica/f07/c3_ref.py; floats with a relative tolerance of
1e-12):
1. interpolation in ln t: SA at (10 ms, 90.0) and (40 ms, 94.0), SB at (20 ms, 92.0) and (80 ms,
   95.0): budgets 20.0, 28.284271247461902 and 40.0; SA 92.0, 93.0, 94.0; SB 92.0, 92.75, 93.5;
   no extrapolation (None outside the range of the points); disjoint ranges: no budget;
2. ratio and level on values written here: the ratio SA/SB of two TTS99 with the interval
   [lo_SA / hi_SB, hi_SA / lo_SB], an infinite upper bound, an undefined TTS99; the common level,
   the most severe one where both P_s are > 0;
3. a fake campaign written by the test (a selection of E2 with the family tx -> ex, two methods
   with two steps each, R 4, 2 repetitions), analyzed: e3_tts.csv with three rows, the
   transferred configurations, the ratio and its interval from the columns of the row, the common
   level 995 (SB has no success at 1000), the note of the instance; quality_equal_time.csv with the
   points and the three budgets; the plots tts_bars_<f> and quality_time_ex, PDF and PNG, not
   empty; the lines "E3 ..." and E3_DONE.

4. a fake campaign of several methods per algorithm (F21-C2): seven methods (references with a
   full grid, variants at the transferred steps, a method with an array of replicas), two files of
   selection, replicas that are equal for the same global index, one replica made different: the
   files e3_summary, e3_tts, e3_ratios, e3_variants, e3_tts_r and quality_equal_time, the plots
   tts_bars_<f>, quality_time_<instance> and tts_r_<instance>, the lines E3, E3_EQUAL and E3_DONE,
   the ratios and the common level, the replicas compared and equal=0 for the broken method, the
   speedups, the probability of success within a budget (success_within) and the budgets of N
   methods (budget_range).

Exit status: 0 passed, 1 failed, 77 when NumPy or matplotlib cannot be imported. The last line is
"E3_VERDICT: PASS", "E3_VERDICT: FAIL" or "E3_VERDICT: SKIP".
"""

from __future__ import annotations

import argparse
import csv
import math
import platform
import shutil
import subprocess
import sys
import types
import zlib
from pathlib import Path

EXIT_PASS, EXIT_FAIL, EXIT_SKIP = 0, 1, 77
TOLERANCE = 1e-12


class Report:
    def __init__(self) -> None:
        self.failures = 0

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        print(f"E3 {name}: {'PASS' if ok else 'FAIL'}" + (f" ({detail})" if detail else ""))
        if not ok:
            self.failures += 1


def close(a: float | None, b: float) -> bool:
    return a is not None and abs(a - b) <= TOLERANCE * max(abs(a), abs(b))


def write_config(sc, folder: Path, instance: str, method: str, config: str, steps: int,
                 times: tuple[float, ...], cuts: tuple[list[int], ...], target: int,
                 minute: int, algo: str | None = None, variant: str | None = None) -> None:
    """A complete configuration: results file and replica file (method: the folder; algo and
    variant default to the method of phase 07, sa/c2 and dsb/c1)."""
    replicas = len(cuts[0])
    rows, replica_rows = [], []
    algo = algo or method
    variant = variant or ("c2" if algo == "sa" else "c1")
    method_folder, method = method, algo
    for rep, (t_run, values) in enumerate(zip(times, cuts)):
        stamp = f"2026-11-22T11:{minute:02d}:{rep:02d}Z"
        row = {c: "" for c in sc.RESULTS_COLUMNS_2}
        row.update({
            "schema_version": "2", "timestamp": stamp, "git_hash": "test", "dirty": "0",
            "host": "test", "os": "test", "compiler": "test", "algo": method,
            "variant": variant, "instance": instance, "n": "24", "nnz": "96",
            "replicas": str(replicas), "steps": str(steps), "seed": "1", "rep": str(rep),
            "t_setup_ms": "0.1", "t_solve_ms": repr(t_run + 1.0), "t_step_us": "1",
            "best_cut": str(max(values)), "mean_cut": format(sum(values) / replicas, ".3f"),
            "first_replica": str(rep * replicas), "threads": "2", "t_prep_ms": "0.5",
            "t_run_ms": repr(t_run), "t_check_ms": "0.5", "cpu_affinity": "0-1",
            "run_tag": config, "notes": "fake", "target": str(target), "target_source": "user",
            "n_success": str(sum(v >= target for v in values)),
            "p_s": repr(sum(v >= target for v in values) / replicas)})
        if method == "sa":
            row.update({"beta0": "0.5", "beta1": "2"})
        else:
            row.update({"dt": "1.1", "c0": "0.3", "dt_rule": "auto", "c0_rule": "sigma"})
        rows.append([row[c] for c in sc.RESULTS_COLUMNS_2])
        for k, value in enumerate(values):
            replica_rows.append(["1", stamp, instance, method, variant, str(replicas), str(steps),
                                 "1", str(rep), str(rep * replicas + k), str(value),
                                 str(steps - 1), str(value)])
    sc.write_csv(folder / instance / method_folder / f"{config}.csv", sc.RESULTS_COLUMNS_2, rows)
    sc.write_csv(folder / "raw" / instance / method_folder / f"{config}_replicas.csv",
                 sc.REPLICA_COLUMNS, replica_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Checks of python/sbmc_e3.py.")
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
        print("E3_VERDICT: SKIP")
        return EXIT_SKIP
    pyroot = Path(args.pyroot).resolve()
    sys.path.insert(0, str(pyroot))
    import sbmc_campaign as sc
    import sbmc_e3

    work = Path(args.workdir).resolve()
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    report = Report()

    # 1. Interpolation and budgets.
    sa = [(10.0, 90.0), (40.0, 94.0)]
    sb = [(20.0, 92.0), (80.0, 95.0)]
    span = sbmc_e3.budgets([p[0] for p in sa], [p[0] for p in sb])
    expected = (20.0, 28.284271247461902, 40.0)
    report.check("budgets of the intersection [20, 40] and its geometric mean",
                 span is not None and all(close(a, b) for a, b in zip(span, expected)), f"{span}")
    if span is not None:
        got_sa = [sbmc_e3.interpolate(sa, b) for b in span]
        got_sb = [sbmc_e3.interpolate(sb, b) for b in span]
        report.check("SA at the budgets: 92.0, 93.0, 94.0",
                     all(close(g, e) for g, e in zip(got_sa, (92.0, 93.0, 94.0))), f"{got_sa}")
        report.check("SB at the budgets: 92.0, 92.75, 93.5",
                     all(close(g, e) for g, e in zip(got_sb, (92.0, 92.75, 93.5))), f"{got_sb}")
    outside = [sbmc_e3.interpolate(sa, 9.999), sbmc_e3.interpolate(sa, 40.001),
               sbmc_e3.interpolate(sb, 10.0)]
    report.check("no extrapolation", outside == [None, None, None], f"{outside}")
    report.check("disjoint ranges: no overlap",
                 sbmc_e3.budgets([1.0, 2.0], [3.0, 4.0]) is None
                 and sbmc_e3.budgets([], [3.0]) is None, "")

    # 2. Ratio, its interval and the common level.
    ratio = sbmc_e3.ratio_interval((30.0, 20.0, 60.0), (10.0, 5.0, 40.0))
    report.check("ratio 3.0 in [0.5, 12.0]", close(ratio[0], 3.0) and close(ratio[1], 0.5)
                 and close(ratio[2], 12.0), f"{ratio}")
    ratio = sbmc_e3.ratio_interval((30.0, 20.0, None), (10.0, 5.0, None))
    report.check("infinite upper bounds: [0, inf]", close(ratio[0], 3.0) and ratio[1] == 0.0
                 and ratio[2] == math.inf, f"{ratio}")
    report.check("undefined TTS99: no ratio",
                 sbmc_e3.ratio_interval((None, None, None), (10.0, 5.0, 40.0))
                 == (None, None, None), "")
    level = sbmc_e3.common_level({1000: (0.0, 0.2), 995: (0.1, 0.3), 990: (0.2, 0.4)})
    report.check("common level 995 (SB has no success at 1000)", level == 995, f"{level}")
    level = sbmc_e3.common_level({1000: (0.0, 0.2), 995: (0.0, 0.3), 990: (None, 0.4)})
    report.check("no common level", level is None, f"{level}")

    # 3. A fake campaign.
    folder = work / "camp"
    selection = work / "selected.csv"
    sc.write_csv(selection, ["tuning_instance", "evaluation_instance", "method", "level_permille",
                             "config_id", "a", "b", "f", "c0_rule", "steps"],
                 [["tx", "ex", "sa", "1000", "sa_a1.0_b2.0_S100", "1.0", "2.0", "", "", "100"],
                  ["tx", "ex", "dsb", "995", "dsb_f0.5_csigma_M200", "", "", "0.5", "sigma",
                   "200"]])
    toml = work / "e3.toml"
    toml.write_text(
        f'[campaign]\nname = "fake_e3"\noutput = "{folder}"\nsbmc_run = "none"\n'
        'sbmc_spectrum = "none"\nreplicas = 4\nthreads = 2\nreps = 2\nwarmup = 0\nseed = 1\n'
        '[[instance]]\nid = "ex"\nargs = ["--instance", "ex.rudy"]\ntarget = 200\n'
        'note = "preliminary target (one source)"\n'
        f'[[method]]\nid = "sa"\nvariant = "c2"\nselection = "{selection}"\n'
        "steps = { ex = [100, 200] }\n"
        f'[[method]]\nid = "dsb"\nvariant = "c1"\nselection = "{selection}"\n'
        "steps = { ex = [100, 200] }\n", encoding="utf-8")
    write_config(sc, folder, "ex", "sa", "sa_a1.0_b2.0_S100", 100, (10.0, 12.0),
                 ([200, 199, 198, 200], [197, 200, 199, 199]), 200, 0)
    write_config(sc, folder, "ex", "sa", "sa_a1.0_b2.0_S200", 200, (30.0, 34.0),
                 ([200, 200, 199, 200], [200, 200, 200, 199]), 200, 1)
    write_config(sc, folder, "ex", "dsb", "dsb_f0.5_csigma_M100", 100, (5.0, 6.0),
                 ([198, 199, 197, 199], [199, 196, 199, 198]), 200, 2)
    write_config(sc, folder, "ex", "dsb", "dsb_f0.5_csigma_M200", 200, (11.0, 13.0),
                 ([199, 199, 198, 199], [199, 199, 197, 199]), 200, 3)
    result = subprocess.run([sys.executable, "-I", "-B", str(pyroot / "sbmc_e3.py"), "--root",
                             str(Path(args.root).resolve()), "analyze", str(toml)],
                            capture_output=True, text=True, check=False, timeout=600)
    report.check("analyze: exit 0, three lines E3 and E3_DONE", result.returncode == 0
                 and result.stdout.strip().endswith("E3_DONE")
                 and sum(line.startswith("E3 ex level=") for line in result.stdout.splitlines())
                 == 3, f"exit {result.returncode}: {result.stderr.strip()[:300]}")
    if result.returncode == 0:
        with open(folder / "e3_tts.csv", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        levels = [r["level_permille"] for r in rows]
        report.check("e3_tts.csv: three rows, the transferred configurations",
                     levels == ["1000", "995", "990"]
                     and all(r["sa_config_id"] == "sa_a1.0_b2.0_S100"
                             and r["sb_config_id"] == "dsb_f0.5_csigma_M200"
                             and r["tuning_instance"] == "tx" for r in rows), f"{levels}")
        common = [r["common_level"] for r in rows]
        report.check("common level 995", common == ["0", "1", "0"]
                     and rows[0]["sb_tts99_ms"] == "" and rows[0]["ratio_sa_sb"] == "", f"{common}")
        r = rows[1]
        ratio = float(r["sa_tts99_ms"]) / float(r["sb_tts99_ms"])
        lo = float(r["sa_tts99_lo_ms"]) / float(r["sb_tts99_hi_ms"])
        hi_text = r["sa_tts99_hi_ms"]
        hi = math.inf if hi_text in ("", "inf") else float(hi_text) / float(r["sb_tts99_lo_ms"])
        report.check("ratio SA/SB at 995 and its conservative interval",
                     close(float(r["ratio_sa_sb"]), ratio)
                     and close(float(r["ratio_sa_sb_lo"]), lo)
                     and (float(r["ratio_sa_sb_hi"]) == hi
                          or close(float(r["ratio_sa_sb_hi"]), hi)),
                     f"{r['ratio_sa_sb']} [{r['ratio_sa_sb_lo']}, {r['ratio_sa_sb_hi']}]")
        report.check("the note of the instance and the minimum over the steps",
                     all(x["note"] == "preliminary target (one source)" for x in rows)
                     and rows[2]["sa_min_steps"] in ("100", "200"), f"{rows[2]['note']}")
        with open(folder / "quality_equal_time.csv", newline="", encoding="utf-8") as handle:
            quality = list(csv.DictReader(handle))
        points = [q for q in quality if q["kind"] == "point"]
        budget_rows = [q for q in quality if q["kind"] == "budget"]
        report.check("quality_equal_time.csv: 4 points and 3 budgets per method",
                     len(points) == 4 and len(budget_rows) == 6
                     and {q["budget"] for q in budget_rows} == {"min", "geomean", "max"},
                     f"{len(points)} points, {len(budget_rows)} budget rows")
        plots = folder / "plots"
        names = [plots / f"{stem}.{ext}" for stem in ("tts_bars_1000", "tts_bars_995",
                                                      "tts_bars_990", "quality_time_ex")
                 for ext in ("pdf", "png")]
        report.check("plots: tts_bars_<f> and quality_time_ex, PDF and PNG, not empty",
                     all(p.exists() and p.stat().st_size > 1000 for p in names),
                     ", ".join(f"{p.name} {p.stat().st_size if p.exists() else 'missing'}"
                               for p in names))

    # 4. Several methods per algorithm (F21-C2).
    stand_in = types.SimpleNamespace  # a measured configuration with only what success_within reads

    def fit(p_s: float, t_batch: float, replicas: int):
        level = types.SimpleNamespace(p_s=p_s, t_batch=t_batch)
        return stand_in(levels={1000: level}, config=types.SimpleNamespace(replicas=replicas))

    members = [fit(0.1, 10.0, 4), fit(0.3, 40.0, 4), fit(1.0, 100.0, 2)]
    within = {b: sbmc_e3.success_within(members, b, 1000) for b in (5.0, 25.0, 45.0, 120.0)}
    expected = {5.0: None, 25.0: 1 - 0.9 ** 8, 45.0: max(1 - 0.9 ** 16, 1 - 0.7 ** 4),
                120.0: 1.0}
    report.check("success_within: the best configuration that fits in the budget, batches "
                 "repeated floor(B / T) times", within[5.0] is None
                 and all(close(within[b], expected[b]) for b in (25.0, 45.0, 120.0)),
                 f"{within}")
    span = sbmc_e3.budget_range([[10.0, 40.0], [20.0, 80.0], [15.0, 30.0]])
    report.check("budget_range: [max of the minima, min of the maxima] of N methods",
                 span is not None and close(span[0], 20.0) and close(span[2], 30.0)
                 and close(span[1], math.sqrt(600.0))
                 and sbmc_e3.budget_range([[1.0, 2.0], [3.0, 4.0], [1.5, 3.5]]) is None
                 and sbmc_e3.budget_range([]) is None, f"{span}")
    report.check("base_id drops _R<R> only at the end",
                 sbmc_e3.base_id("dsb_f0.5_csigma_M200_R4096") == "dsb_f0.5_csigma_M200"
                 and sbmc_e3.base_id("sa_a1.0_b2.0_S100") == "sa_a1.0_b2.0_S100", "")

    def cut(key: str, index: int) -> int:
        return 197 + zlib.crc32(f"{key}:{index}".encode()) % 4

    multi = work / "multi"
    header = "tuning_instance,evaluation_instance,method,level_permille,config_id,a,b,f,c0_rule," \
             "steps\n"
    sel_a, sel_b = work / "sel_a.csv", work / "sel_b.csv"
    sel_a.write_text(header + "tx,ex,sa,1000,sa_a1.0_b2.0_S100,1.0,2.0,,,100\n"
                     "tx,ex,dsb,995,dsb_f0.5_csigma_M200,,,0.5,sigma,200\n", encoding="utf-8")
    sel_b.write_text(header + "ty,ey,sa,1000,sa_a2.0_b3.0_S200,2.0,3.0,,,200\n"
                     "ty,ey,dsb,990,dsb_f1.0_clambda_M100,,,1.0,lambda,100\n", encoding="utf-8")
    count = [0]

    def put(method: str, algo: str, variant: str, instance: str, config: str, steps: int,
            times: tuple[float, float], family: str, replicas: int = 4, broken: int = -1) -> None:
        base = sbmc_e3.base_id(config)
        key = f"{family}|{instance}|{base}"
        count[0] += 1
        cuts = tuple([cut(key, rep * replicas + k) for k in range(replicas)] for rep in range(2))
        if broken >= 0:  # the replica with this global index differs from the compared one
            rep, k = divmod(broken, replicas)
            cuts[rep][k] = 200 if cuts[rep][k] != 200 else 199
        write_config(sc, multi, instance, method, config, steps, times, cuts, 200,
                     count[0] % 50, algo=algo, variant=variant)

    for instance, sa_id, sa_steps, dsb_id, dsb_steps in (
            ("ex", "sa_a1.0_b2.0_S", (100, 200), "dsb_f0.5_csigma_M", (100, 200)),
            ("ey", "sa_a2.0_b3.0_S", (100, 200), "dsb_f1.0_clambda_M", (100, 200))):
        scale = 1.0 if instance == "ex" else 10.0
        sa_t = {"sa_c2": {100: (10.0, 12.0), 200: (30.0, 34.0)},
                "sa_g8": {100: (12.0, 14.0), 200: (24.0, 28.0)}}
        dsb_t = {"dsb_g5": {100: (8.0, 10.0), 200: (22.0, 24.0)},
                 "dsb_c1": {100: (15.0, 17.0), 200: (40.0, 44.0)}}
        for method, variant, replicas in (("sa_c2", "c2", 4), ("sa_g8", "g8", 8)):
            for steps in sa_steps:
                t = sa_t[method][steps]
                put(method, "sa", variant, instance, f"{sa_id}{steps}", steps,
                    (t[0] * scale, t[1] * scale), "sa", replicas)
        for method, variant in (("dsb_g5", "g5"), ("dsb_c1", "c1")):
            for steps in dsb_steps:
                t = dsb_t[method][steps]
                put(method, "dsb", variant, instance, f"{dsb_id}{steps}", steps,
                    (t[0] / scale, t[1] / scale), "gpu" if variant == "g5" else "cpu")
    put("dsb_g2", "dsb", "g2", "ex", "dsb_f0.5_csigma_M200", 200, (20.0, 22.0), "gpu")
    put("dsb_c4", "dsb", "c4", "ey", "dsb_f1.0_clambda_M100", 100, (1.0, 1.2), "cpu", broken=5)
    put("dsb_g5_r", "dsb", "g5", "ex", "dsb_f0.5_csigma_M200_R4", 200, (9.0, 11.0), "gpu", 4)
    put("dsb_g5_r", "dsb", "g5", "ex", "dsb_f0.5_csigma_M200_R8", 200, (14.0, 16.0), "gpu", 8)

    def method_text(name: str, algo: str, variant: str, extra: str) -> str:
        return (f'[[method]]\nid = "{name}"\nalgo = "{algo}"\nvariant = "{variant}"\n'
                f'selection = ["{sel_a}", "{sel_b}"]\n{extra}')

    grid = 'steps = { ex = [100, 200], ey = [100, 200] }\n'
    methods = [
        method_text("sa_c2", "sa", "c2", grid),
        method_text("sa_g8", "sa", "g8", grid + 'replicas = 8\ncompare = "sa_c2"\n'),
        method_text("dsb_g5", "dsb", "g5", grid),
        method_text("dsb_c1", "dsb", "c1", grid),
        method_text("dsb_g2", "dsb", "g2",
                    'steps = "selected"\ninstances = ["ex"]\ncompare = "dsb_g5"\n'),
        method_text("dsb_c4", "dsb", "c4",
                    'steps = "selected"\ninstances = ["ey"]\ncompare = "dsb_c1"\n'),
        method_text("dsb_g5_r", "dsb", "g5",
                    'steps = "selected"\ninstances = ["ex"]\nreplicas = [4, 8]\n'
                    'compare = "dsb_g5"\n')]
    head = (f'[campaign]\nname = "fake_multi"\noutput = "{multi}"\nsbmc_run = "none"\n'
            'sbmc_spectrum = "none"\nreplicas = 4\nthreads = 2\nreps = 2\nwarmup = 0\nseed = 1\n'
            '[[instance]]\nid = "ex"\nargs = ["--instance", "ex.rudy"]\ntarget = 200\n'
            'note = "note of ex"\n'
            '[[instance]]\nid = "ey"\nargs = ["--instance", "ey.rudy"]\ntarget = 200\n')
    toml = work / "multi.toml"
    toml.write_text(head + "".join(methods), encoding="utf-8")

    def analyze(path: Path) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-I", "-B", str(pyroot / "sbmc_e3.py"), "--root",
                               str(Path(args.root).resolve()), "analyze", str(path)],
                              capture_output=True, text=True, check=False, timeout=600)

    def table(name: str) -> list[dict[str, str]]:
        with open(multi / name, newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    result = analyze(toml)
    lines = result.stdout.splitlines()
    equal_lines = [x for x in lines if x.startswith("E3_EQUAL ")]
    want_equal = [
        "E3_EQUAL ex sa_g8 compare=sa_c2 configs=2 replicas=16 equal=1",
        "E3_EQUAL ex dsb_g2 compare=dsb_g5 configs=1 replicas=8 equal=1",
        "E3_EQUAL ex dsb_g5_r compare=dsb_g5 configs=2 replicas=16 equal=1",
        "E3_EQUAL ey sa_g8 compare=sa_c2 configs=2 replicas=16 equal=1",
        "E3_EQUAL ey dsb_c4 compare=dsb_c1 configs=1 replicas=8 equal=0"]
    report.check("several methods: exit 0, 6 lines E3, the E3_EQUAL lines, E3_DONE",
                 result.returncode == 0 and lines[-1:] == ["E3_DONE"]
                 and sum(x.startswith("E3 e") for x in lines) == 6 and equal_lines == want_equal,
                 f"exit {result.returncode}: {result.stderr.strip()[:300]} {equal_lines}")
    if result.returncode != 0:
        report.check("several methods: the files", False, "analysis failed")
    else:
        e3_lines = [x for x in lines if x.startswith("E3 e")]
        report.check("E3 lines: groups, ratio and common level",
                     e3_lines[0].startswith("E3 ex level=1000 dsb_gpu=")
                     and " dsb_cpu=" in e3_lines[0] and " sa_cpu=" in e3_lines[0]
                     and " sa_gpu=" in e3_lines[0] and " sa_cpu/dsb_gpu=" in e3_lines[0]
                     and sum(x.endswith("common=1") for x in e3_lines) == 2, f"{e3_lines[0]}")
        tts = table("e3_tts.csv")
        roles = {}
        for r in tts:
            roles.setdefault(r["method"], set()).add((r["role"], r["platform"], r["variant"]))
        ok = (len(tts) == 30 and list(tts[0]) == sbmc_e3.TTS_ROW_COLUMNS and roles == {
            "sa_c2": {("reference", "cpu", "c2")}, "sa_g8": {("reference", "gpu", "g8")},
            "dsb_g5": {("reference", "gpu", "g5")}, "dsb_c1": {("reference", "cpu", "c1")},
            "dsb_g2": {("variant", "gpu", "g2")}, "dsb_c4": {("variant", "cpu", "c4")}})
        by = {(r["instance"], r["method"], r["level_permille"]): r for r in tts}
        ok = ok and (by[("ex", "sa_c2", "1000")]["config_id"] == "sa_a1.0_b2.0_S100"
                     and by[("ex", "dsb_g5", "1000")]["config_id"] == "dsb_f0.5_csigma_M200"
                     and by[("ey", "sa_c2", "995")]["config_id"] == "sa_a2.0_b3.0_S200"
                     and by[("ey", "dsb_c1", "990")]["config_id"] == "dsb_f1.0_clambda_M100"
                     and by[("ex", "sa_g8", "1000")]["replicas"] == "8"
                     and by[("ex", "sa_g8", "1000")]["compare_with"] == "sa_c2"
                     and by[("ey", "dsb_c4", "1000")]["compare_with"] == "dsb_c1"
                     and by[("ex", "dsb_g2", "1000")]["min_steps"] == ""
                     and by[("ex", "dsb_g5", "1000")]["tuning_instance"] == "tx"
                     and by[("ey", "dsb_g5", "1000")]["tuning_instance"] == "ty"
                     and all(r["note"] == "note of ex" for r in tts if r["instance"] == "ex")
                     and all(r["min_steps"] in ("100", "200", "")
                             for r in tts if r["role"] == "reference"))
        report.check("e3_tts.csv: a row per instance, level and method at the transferred "
                     "configuration, roles and platforms", ok, f"{len(tts)} rows")
        ratios = table("e3_ratios.csv")
        problems = []

        def tts_of(row_tts: dict[str, str]) -> float | None:
            return float(row_tts["tts99_ms"]) if row_tts["tts99_ms"] != "" else None

        for row in ratios:
            level = row["level_permille"]
            group_values = {}
            for name, algo, plat in sbmc_e3.GROUPS:
                found = [(tts_of(r), r["method"]) for r in tts
                         if r["instance"] == row["instance"] and r["level_permille"] == level
                         and r["algo"] == algo and r["platform"] == plat
                         and tts_of(r) is not None]
                best = min(found, default=None)
                group_values[name] = best
                shown = row[f"{name}_tts99_ms"]
                if (best is None) != (shown == "") or (best and not close(float(shown), best[0])):
                    problems.append(f"{row['instance']} {level} {name}: {shown} vs {best}")
            sa_values = [v for k, v in group_values.items() if k.startswith("sa_") and v]
            sb_values = [v for k, v in group_values.items() if k.startswith("dsb_") and v]
            for a_name, b_name, a_best, b_best in (
                    ("sa_cpu", "dsb_gpu", None, None), ("sa_gpu", "dsb_gpu", None, None),
                    ("sa_cpu", "dsb_cpu", None, None),
                    ("sa_best", "dsb_best", min(sa_values, default=None),
                     min(sb_values, default=None))):
                a_value = group_values.get(a_name, a_best)
                b_value = group_values.get(b_name, b_best)
                shown = row[f"ratio_{a_name}_{b_name}"]
                if a_value is None or b_value is None:
                    if shown != "":
                        problems.append(f"{row['instance']} {level} {a_name}/{b_name}: {shown}")
                elif not close(float(shown), a_value[0] / b_value[0]):
                    problems.append(f"{row['instance']} {level} {a_name}/{b_name}: {shown}")
            if row["sa_best_method"] != (min(sa_values)[1] if sa_values else ""):
                problems.append(f"{row['instance']} {level}: sa_best {row['sa_best_method']}")
        common = {i: [r["level_permille"] for r in ratios
                      if r["instance"] == i and r["common_level"] == "1"] for i in ("ex", "ey")}
        report.check("e3_ratios.csv: the four groups, the ratios and one common level per "
                     "instance", len(ratios) == 6 and not problems
                     and all(len(v) == 1 for v in common.values())
                     and list(ratios[0]) == sbmc_e3.RATIO_COLUMNS, f"{problems[:3]} {common}")
        minima = [r for r in ratios if r["instance"] == "ex" and r["level_permille"] == "1000"][0]
        refs = [r for r in tts if r["instance"] == "ex" and r["level_permille"] == "1000"
                and r["role"] == "reference" and r["min_tts99_ms"] != ""
                and r["algo"] == "sa" and r["platform"] == "cpu"]
        ok = (not refs and minima["min_sa_cpu_tts99_ms"] == "") or (
            len(refs) == 1 and close(float(minima["min_sa_cpu_tts99_ms"]),
                                     float(refs[0]["min_tts99_ms"]))
            and minima["min_sa_cpu_steps"] == refs[0]["min_steps"])
        report.check("e3_ratios.csv: the minima of the grids of the references (min_ columns)",
                     ok, f"{minima['min_sa_cpu_tts99_ms']} {[r['min_tts99_ms'] for r in refs]}")
        variants = table("e3_variants.csv")
        got = {(v["instance"], v["method"]): v for v in variants}
        ok = (len(variants) == 5 and list(variants[0]) == sbmc_e3.VARIANT_COLUMNS
              and got[("ey", "dsb_c4")]["equal"] == "0"
              and got[("ey", "dsb_c4")]["mismatches"] == "1"
              and got[("ey", "dsb_c4")]["first_diff_index"] == "5"
              and got[("ey", "dsb_c4")]["first_diff_config"] == "dsb_f1.0_clambda_M100"
              and all(v["equal"] == "1" and v["mismatches"] == "0" for k, v in got.items()
                      if k != ("ey", "dsb_c4")))
        g8 = got[("ex", "sa_g8")]
        ok = ok and (g8["config_id"] == "sa_a1.0_b2.0_S100" and g8["replicas"] == "8"
                     and g8["replicas_compare"] == "4" and g8["common_configs"] == "2"
                     and close(float(g8["speedup"]), 11.0 / 13.0)
                     and close(float(g8["speedup_per_replica"]), (11.0 / 4) / (13.0 / 8))
                     and g8["compare_variant"] == "c2")
        arr = got[("ex", "dsb_g5_r")]
        ok = ok and (arr["config_id"] == "dsb_f0.5_csigma_M200_R4"
                     and arr["replicas_compare"] == "4" and arr["common_configs"] == "2"
                     and close(float(arr["speedup"]), 23.0 / 10.0))
        report.check("e3_variants.csv: common configurations, replicas compared by global index "
                     "(also at another R), equal=0 for the replica made different, speedups", ok,
                     f"{[(k, v['equal'], v['replicas_compared']) for k, v in got.items()]}")
        tts_r = table("e3_tts_r.csv")
        report.check("e3_tts_r.csv: one row per R and level", len(tts_r) == 6
                     and list(tts_r[0]) == sbmc_e3.TTS_R_COLUMNS
                     and [(r["replicas"], r["level_permille"]) for r in tts_r]
                     == [(R, lv) for R in ("4", "8") for lv in ("1000", "995", "990")]
                     and tts_r[0]["config_id"] == "dsb_f0.5_csigma_M200_R4"
                     and tts_r[3]["config_id"] == "dsb_f0.5_csigma_M200_R8"
                     and tts_r[0]["compare_with"] == "dsb_g5", f"{len(tts_r)} rows")
        quality = table("quality_equal_time.csv")
        points = [q for q in quality if q["kind"] == "point"]
        budget_rows = [q for q in quality if q["kind"] == "budget"]
        ex_budgets = sorted({q["budget"] for q in budget_rows if q["instance"] == "ex"})
        ey_budgets = sorted({q["budget"] for q in budget_rows if q["instance"] == "ey"})
        summary = {(r["instance"], r["method"], r["config_id"], r["level_permille"]): r
                   for r in table("e3_summary.csv")}
        p_s = float(summary[("ex", "dsb_g5", "dsb_f0.5_csigma_M100", "1000")]["p_s"])
        at_min = [q for q in budget_rows if q["instance"] == "ex" and q["budget"] == "min"
                  and q["method"] == "dsb_g5"][0]
        fixed = [q for q in budget_rows if q["budget"] == "fixed"]
        report.check("quality_equal_time.csv: points of the 4 references, budgets of the "
                     "intersection (ex) or none (ey), the fixed budget, P within B",
                     len(points) == 16 and ex_budgets == ["fixed", "geomean", "max", "min"]
                     and ey_budgets == ["fixed"] and len(fixed) == 8
                     and sum(q["kind"] == "no_overlap" and q["instance"] == "ey"
                             for q in quality) == 1
                     and close(float(at_min["t_ms"]), 16.0)
                     and close(float(at_min["p1000"]), 1 - (1 - p_s) ** 4)
                     and all(q["p1000"] != "" and q["mean_cut"] == "" for q in fixed)
                     and list(quality[0]) == sbmc_e3.QUALITY_ROW_COLUMNS,
                     f"{len(points)} points, ex {ex_budgets}, ey {ey_budgets}, p {at_min['p1000']}")
        plots = multi / "plots"
        names = [plots / f"{stem}.{ext}" for stem in (
            "tts_bars_1000", "tts_bars_995", "tts_bars_990", "quality_time_ex",
            "quality_time_ey", "tts_r_ex") for ext in ("pdf", "png")]
        report.check("plots: tts_bars_<f>, quality_time_<instance> and tts_r_ex, PDF and PNG, "
                     "not empty and no tts_r_ey", all(p.exists() and p.stat().st_size > 1000
                                                      for p in names)
                     and not (plots / "tts_r_ey.png").exists(),
                     ", ".join(f"{p.name} {p.stat().st_size if p.exists() else 'missing'}"
                               for p in names))

    short = work / "multi_short.toml"
    short.write_text((head + "".join(methods)).replace(
        'steps = { ex = [100, 200], ey = [100, 200] }\nreplicas = 8',
        'steps = { ex = [200], ey = [100, 200] }\nreplicas = 8'), encoding="utf-8")
    result = analyze(short)
    report.check("a transferred step missing from the grid of a reference: exit 1 and the "
                 "message", result.returncode == 1 and "sbmc_e3: " in result.stderr
                 and "not among the steps of the campaign" in result.stderr,
                 f"exit {result.returncode}: {result.stderr.strip()[:200]}")
    ambiguous = work / "multi_ambiguous.toml"
    ambiguous.write_text((head + "".join(methods)).replace(
        'compare = "dsb_g5"\n', 'compare = ["dsb_g5", "dsb_c1"]\n', 1), encoding="utf-8")
    result = analyze(ambiguous)
    report.check("two methods of compare with configurations on the instance: exit 1",
                 result.returncode == 1 and "2 methods of compare have configurations"
                 in result.stderr, f"exit {result.returncode}: {result.stderr.strip()[:200]}")

    verdict = "PASS" if report.failures == 0 else "FAIL"
    print(f"E3_VERDICT: {verdict}")
    return EXIT_PASS if report.failures == 0 else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
