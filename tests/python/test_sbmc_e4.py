#!/usr/bin/env python3
"""Checks of python/sbmc_e4.py (F21-C3), the analysis of E4 of phase 21, on a synthetic tree of
results/f21/e4 written to the work directory (nothing in the source tree):

1. the rule of the steps (steps_for, guess_next) on values computed by hand;
2. the traffic models (g1, g2, g6-fp16, g6-fp32, g9, g5) and the compute roof of every series;
3. the crossings on known curves (a zero between opposite signs, a linear interpolation in ln R
   with an exact R*, always_a, always_b, n/a);
4. a synthetic campaign of the 408 points with times a + b R per series (the steps of every point
   computed here with an independent copy of the rule), logs with report lines, the six launches of
   E4b, micro_start.csv and micro_end.csv built from results/f13/r5/micro.csv and
   results/f20/g9/roofs.csv of the repository, and gpu_log.csv: plan_main (series, probe, steps,
   e4b, counts), then analyze: the files, WINNER, CPU, CROSS, FRACTION, CLOCK, E4B, the roofs,
   the plots not empty;
5. an incomplete point left out, a file with another header (exit 1), no micro_start.csv (exit
   1), a usage error (exit 2);
6. the plan t4 (F21-C4): the plan in process (144 points, the series and the pairs), a synthetic
   campaign of its points in a directory e4t4, plan_main with --plan t4 --dir e4t4 (series,
   steps, counts: 144 points, 12 probes, 720 report lines, no E4b), analyze --plan t4 (the files
   e4t4_*, ROOF, WINNER, CROSS, FRACTION, CLOCK and E4T4_DONE, no NOTE, CPU or E4B, the plots of
   the two instances) and the usage errors of the options.

Usage: test_sbmc_e4.py --pyroot DIR --root REPO --workdir DIR
Exit status: 0 passed, 1 failed, 77 when NumPy or matplotlib cannot be imported. The last line is
"E4_VERDICT: PASS|FAIL|SKIP".
"""

from __future__ import annotations

import argparse
import csv
import math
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
        print(f"E4 {name}: {'PASS' if ok else 'FAIL'}" + (f" ({detail})" if detail else ""))
        if not ok:
            self.failures += 1


def close(a, b, tolerance: float = 1e-9) -> bool:
    return a is not None and b is not None and abs(float(a) - float(b)) <= tolerance * max(
        abs(float(a)), abs(float(b)), 1e-300)


def hand_steps(guess: float, target: float = 2000.0) -> int:
    return min(max(math.ceil(target / guess), 20), 200000)


# Times per step (ms) of the synthetic campaign: a + b R; the GPU defaults are slower than g2 and
# g4b1 on the dense instances, so that the fastest series changes at R 64 on dense_n8000_s1.
def model(instance: str, series: str) -> tuple[float, float]:
    special = {("dense_n8000_s1", "g2"): (1.0, 0.01), ("dense_n8000_s1", "g4b1"): (0.4, 0.02),
               ("dense_n8000_s1", "c1"): (50.0, 0.0), ("dense_n8000_s1", "c4"): (20.0, 0.0),
               ("G81", "g5"): (0.5, 0.001), ("G81", "g2"): (2.0, 0.01),
               ("dense_n32000_s1", "g9"): (3.0, 0.001)}
    if (instance, series) in special:
        return special[(instance, series)]
    if series in ("c1", "c4"):
        return (80.0, 0.0) if series == "c1" else (30.0, 0.0)
    return (2.0, 0.05) if series != "g2" else (1.5, 0.02)


JITTER = (1.0, 1.01, 0.99, 1.02, 0.98)  # median 1.0


def write_results(e4, path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(e4.RESULTS_COLUMNS_2)
        for row in rows:
            writer.writerow(row.get(c, "") for c in e4.RESULTS_COLUMNS_2)


def run_rows(e4, inst, series, replicas: int, steps: int, ms: float, reps: int,
             clock: str = "2700") -> list[dict[str, str]]:
    s = e4.SERIES[series]
    rows = []
    for rep in range(reps):
        t_run = steps * ms * (JITTER[rep] if reps > 1 else 1.0)
        rows.append(dict(schema_version="2", algo=s.algo, variant=s.variant,
                         instance=inst.name, n=str(inst.n), nnz=str(inst.nnz),
                         replicas=str(replicas), steps=str(steps), dt=inst.dt, c0="0.01",
                         seed="1", rep=str(rep), t_run_ms=repr(t_run),
                         t_step_us=repr(t_run * 1000 / steps), first_replica=str(rep * replicas),
                         sm_clock_avg_mhz=clock if s.platform == "gpu" else "",
                         temp_max_c="61" if s.platform == "gpu" else "",
                         power_avg_w="50" if s.platform == "gpu" else "",
                         run_tag=f"f21e4_{series}", notes="test"))
    return rows


def write_log(path: Path, series: str, replicas: int, calls: int, algorithm: str) -> None:
    variant = {"g4b1": "g4", "g4b2": "g4"}.get(series, series)
    product = "" if variant == "g2" else "product=x "
    path.write_text("".join(f"sbmc_run: {variant} call={k} replicas={replicas} {product}"
                            f"candidates=1 chosen=0 tuning_ms=1.500 algorithm={algorithm}\n"
                            for k in range(1, calls + 1)), encoding="utf-8")


def build_campaign(e4, root: Path, repo: Path) -> dict[tuple[str, str, int], int]:
    """The 408 points, their probes and the six launches of E4b; returns the steps of every point
    computed with the independent rule of this test."""
    out = root / "results/f21/e4"
    expected = write_points(e4, out)
    t = model("dense_n32000_s1", "g9")
    m = hand_steps(t[0] + t[1] * 1024, 10000.0)
    expected[("e4b", "", 0)] = m
    inst = e4.instance_of("dense_n32000_s1")
    for form, k in e4.E4B_ORDER:
        ms, clock = (10.0, "2700") if form == "A" else (12.0, "2400")
        path = out / "e4b" / f"{form}{k}.csv"
        write_results(e4, path, run_rows(e4, inst, "g9", 1024, m, ms, 5, clock))
        write_log(path.with_suffix(".log"), "g9", 1024, 6,
                  "k128_128x64" if form == "A" else "k256_128x64")
    write_micro(out, repo)
    log = [e4.GPU_LOG_FIELDS.replace(",", ", ")]
    for k in range(5):
        log.append(f"2026/12/19 20:00:0{k}.000, P0, {2700 - 10 * k}, 8001, {60 + k}, "
                   f"{45 + k}.5, 99, 0x0000000000000000")
    (out / "gpu_log.csv").write_text("\n".join(log) + "\n", encoding="utf-8")
    return expected


def write_points(e4, out: Path) -> dict[tuple[str, str, int], int]:
    """The points and probes of the plan selected in e4, with their steps."""
    expected = {}
    for inst in e4.INSTANCES:
        for series in e4.BLOCKS[inst.name]:
            a, b = model(inst.name, series)
            s = e4.SERIES[series]
            grid = e4.R_CPU if s.platform == "cpu" else e4.R_GPU
            probe = out / "runs" / inst.name / f"{series}_probe.csv"
            write_results(e4, probe, run_rows(e4, inst, series, 1, 20, a + b, 1))
            times = {}
            for k, r in enumerate(grid):
                if k == 0:
                    guess = a + b
                elif k == 1:
                    guess = times[1]
                else:
                    half, quarter = times[grid[k - 1]], times[grid[k - 2]]
                    guess = half * min(max(half / quarter, 1.0), 2.0)
                steps = hand_steps(guess)
                expected[(inst.name, series, r)] = steps
                ms = a + b * r
                times[r] = ms
                clock = "1900" if (inst.name, series, r) == ("G81", "g2", 2048) else "2700"
                path = out / "runs" / inst.name / f"{series}_R{r}.csv"
                write_results(e4, path, run_rows(e4, inst, series, r, steps, ms, 5, clock))
                if s.platform == "gpu" and series != "g1":
                    algorithm = "k128_64x32" if series == "g9" else f"alg_{series}"
                    write_log(path.with_suffix(".log"), series, r, 6, algorithm)
                else:
                    path.with_suffix(".log").write_text("", encoding="utf-8")
    return expected


def write_micro(out: Path, repo: Path) -> None:
    """micro_start.csv and micro_end.csv (compute rates 0.9 of the start)."""
    micro = (repo / "results/f13/r5/micro.csv").read_text(encoding="utf-8").splitlines()
    bmma = [line for line in (repo / "results/f20/g9/roofs.csv").read_text(
        encoding="utf-8").splitlines()[1:] if ",compute,bmma" in line]
    start = micro + bmma
    (out / "micro_start.csv").write_text("\n".join(start) + "\n", encoding="utf-8")
    end = [start[0]]
    for line in start[1:]:
        fields = next(csv.reader([line]))
        fields[13] = "2"
        if fields[14] == "compute":
            fields[24] = repr(float(fields[24]) * 0.9)
        end.append(",".join(f'"{f}"' if "," in f else f for f in fields))
    (out / "micro_end.csv").write_text("\n".join(end) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Checks of python/sbmc_e4.py.")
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
        print("E4_VERDICT: SKIP")
        return EXIT_SKIP
    pyroot = Path(args.pyroot).resolve()
    repo = Path(args.root).resolve()
    sys.path.insert(0, str(pyroot))
    import sbmc_e4 as e4

    work = Path(args.workdir).resolve()
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    report = Report()

    # 1. The rule of the steps.
    report.check("steps_for: ceil(2000 / t) clamped to [20, 200000]",
                 e4.steps_for(0.33) == 6061 and e4.steps_for(500.0) == 20
                 and e4.steps_for(0.001) == 200000 and e4.steps_for(2000.0, 10000.0) == 20
                 and e4.steps_for(3.0, 10000.0) == 3334,
                 f"{e4.steps_for(0.33)} {e4.steps_for(500.0)} {e4.steps_for(0.001)}")
    report.check("guess_next: t(R/2) clip(t(R/2) / t(R/4), 1, 2)",
                 close(e4.guess_next(2.0, 1.0), 4.0) and close(e4.guess_next(2.0, 1.5), 8 / 3)
                 and close(e4.guess_next(2.0, 3.0), 2.0) and close(e4.guess_next(2.0, 0.5), 4.0))

    # 2. Traffic models and roofs.
    p8 = 8064  # 8000 padded to a multiple of 128
    p20 = 20096
    hand = {("g1", 8000, 4, 0): 4 * p8 * p8 + 36 * p8 * 4,
            ("g2", 8000, 4, 0): p8 * p8 + 27 * p8 * 4,
            ("g3", 8000, 4, 0): p8 * p8 + 22 * p8 * 4,
            ("g3bc", 8000, 4, 0): p8 * p8 + 27 * p8 * 4,
            ("g4b2", 8000, 4, 0): p8 * p8 / 4 + 4 * p8 + 27.25 * p8 * 4,
            ("g6-fp32", 8000, 4, 0): 4 * p8 * p8 + 28 * p8 * 4,
            ("g6-fp16", 8000, 4, 0): 2 * p8 * p8 + 28 * p8 * 4,
            ("g9", 8000, 4, 0): p8 * p8 / 8 + 27.25 * p8 * 4,
            ("g5", 20000, 2, 40000): 4 * (p20 + 1) + 10 * 40000 + 27 * p20 * 2}
    got = {k: e4.bytes_model(*k) for k in hand}
    report.check("bytes_model on values computed by hand (g1, g2, g3, g3bc, g4b2, g6, g9, g5)",
                 all(close(got[k], v) for k, v in hand.items())
                 and e4.bytes_model("c1", 8000, 4, 0) is None,
                 ", ".join(f"{k[0]}={got[k]:.0f}" for k in hand))
    roofs = dict(ffma=1.0, imma=2.0, hmma=3.0, popc=4.0, bmma=5.0, bmma256=6.0)
    expected_roofs = {"g1": "ffma", "g6-fp32": "ffma", "g6-fp16": "hmma", "g6-bf16": "hmma",
                      "g6-tf32": "", "g2": "imma", "g3": "imma", "g3c": "imma", "g3b": "imma",
                      "g3bc": "imma", "g4b1": "popc", "g4b2": "popc", "g9": "bmma256",
                      "g5": "", "c1": "", "c4": ""}
    names = {s: e4.compute_roof(s, roofs)[0] for s in expected_roofs}
    report.check("compute roof of every series (g9: the larger of bmma and bmma256)",
                 names == expected_roofs
                 and e4.compute_roof("g9", dict(roofs, bmma256=4.5))[0] == "bmma"
                 and e4.compute_roof("g9", {"bmma": 5.0})[0] == "bmma", f"{names}")

    # 3. Crossings on known curves.
    grid = (1, 2, 4, 8, 16, 32)
    flat = {r: 2.0 for r in grid}
    _, at_zero, _, _ = e4.crossing(flat, {r: r / 4 for r in grid})
    _, linear, _, _ = e4.crossing(flat, {r: r / 5 for r in grid})
    _, a_only, _, _ = e4.crossing(flat, {r: 3.0 + r for r in grid})
    _, b_only, _, _ = e4.crossing({r: 9.0 for r in grid}, {r: 1.0 for r in grid})
    _, two, _, _ = e4.crossing(flat, {1: 1.0, 2: 3.0, 4: 3.0, 8: 1.0})
    _, empty, _, _ = e4.crossing({1: 1.0}, {2: 1.0})
    report.check("crossing: zero between opposite signs (8), interpolation in ln R (10), "
                 "always_a, always_b, two crossings, n/a",
                 at_zero == "8" and linear == "10" and a_only == "always_a"
                 and b_only == "always_b" and len(two.split(";")) == 2 and empty == "n/a",
                 f"{at_zero} {linear} {a_only} {b_only} {two} {empty}")

    # 4. The synthetic campaign.
    tree = work / "tree"
    expected = build_campaign(e4, tree, repo)

    def plan(*argv: str) -> subprocess.CompletedProcess:
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import sbmc_e4; "
                "sys.exit(sbmc_e4.plan_main(sys.argv[2:]))")
        return subprocess.run([sys.executable, "-I", "-B", "-c", code, str(pyroot), *argv],
                              cwd=tree, capture_output=True, text=True, check=False,
                              timeout=600)

    listing = plan("series").stdout.splitlines()
    first = listing[0].split("|") if listing else []
    report.check("plan_main series: 35 series, the first with its grid and options",
                 len(listing) == 35 and first[:2] == ["dense_n8000_s1", "g1"]
                 and first[2] == ",".join(str(2 ** k) for k in range(12))
                 and first[3] == "--dense 8000 --instance-seed 1 --algo dsb --variant g1 --dt "
                                 "1.25 --c0 auto --seed 1 --target none"
                 and any(line.startswith("G81|g5|") and "--instance data/gset/G81" in line
                         and "--dt 0.5" in line for line in listing)
                 and any(line.startswith("dense_n8000_s1|g4b2|") and "--bit-encoding 2" in line
                         for line in listing)
                 and any(line.startswith("dense_n20000_s1|c4|1,2,4,8,16,32,64,128,256|")
                         and "--threads 16" in line for line in listing)
                 and any(line.startswith("dense_n8000_s1|g6-bf16|") and "--algo bsb" in line
                         and "--eval-every 0" in line for line in listing), f"{len(listing)}")
    ok = True
    details = []
    for key in (("dense_n8000_s1", "g2", 1), ("dense_n8000_s1", "g2", 4),
                ("dense_n20000_s1", "c1", 256), ("G81", "g5", 2048),
                ("dense_n32000_s1", "g9", 1024)):
        out = plan("steps", key[0], key[1], str(key[2])).stdout.split()
        details.append(f"{key}: {out} expected {expected[key]}")
        ok = ok and out == [str(expected[key]), "1"]
    report.check("plan_main steps: the steps of the independent rule, complete", ok,
                 "; ".join(details[:2]))
    out = plan("e4b", "B", "2").stdout.split()
    report.check("plan_main e4b and probe", out == [str(expected[("e4b", "", 0)]), "1"]
                 and plan("probe", "G81", "g5").stdout.strip() == "1", f"{out}")
    counted = dict(item.split("=") for item in plan("counts").stdout.split())
    report.check("plan_main counts: 408 points, 35 probes, 2124 report lines of 2124, telemetry "
                 "on every GPU row, 6 launches of E4b",
                 counted == dict(points="408", probes="35", reports="2124",
                                 reports_expected="2124", telemetry=counted.get("gpu_rows"),
                                 gpu_rows=str(5 * (408 - 36) + 30), e4b="6"), f"{counted}")

    def analyze(root: Path, *extra: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-I", "-B", str(pyroot / "sbmc_e4.py"), *extra,
                               "analyze", "--root", str(root)] if not extra or extra[0] != "raw"
                              else [sys.executable, "-I", "-B", str(pyroot / "sbmc_e4.py"),
                                    *extra[1:]],
                              capture_output=True, text=True, check=False, timeout=900)

    result = analyze(tree)
    lines = result.stdout.splitlines()
    out = tree / "results/f21/e4"
    report.check("analyze: exit 0, the last line E4_DONE, analysis.txt equal to stdout",
                 result.returncode == 0 and lines[-1:] == ["E4_DONE"]
                 and (out / "analysis.txt").read_text(encoding="utf-8").splitlines() == lines,
                 f"exit {result.returncode}: {result.stderr.strip()[:300]}")
    if result.returncode == 0:
        with open(out / "e4_steps.csv", newline="", encoding="utf-8") as handle:
            steps = list(csv.DictReader(handle))
        row = next(r for r in steps if r["instance"] == "dense_n8000_s1" and r["series"] == "g2"
                   and r["R"] == "4")
        ms = 1.0 + 0.01 * 4
        nnz = 8000 * 7999 // 2
        traffic = p8 * p8 + 27 * p8 * 4
        ok = (len(steps) == 408 and list(steps[0]) == e4.STEP_COLUMNS
              and close(row["ms_per_step"], ms) and row["steps"] == str(expected[(
                  "dense_n8000_s1", "g2", 4)]) and row["reps"] == "5"
              and close(row["gops"], 4 * nnz * 4 / (ms * 1e6))
              and close(row["bytes_model"], traffic)
              and close(row["intensity"], 4 * nnz * 4 / traffic)
              and row["roof_compute"] == "imma" and row["algorithm"] == "alg_g2"
              and close(row["tuning_ms"], 1.5) and row["clock_mhz"] == "2700.0"
              and close(row["roof_fraction"], float(row["gops"]) / min(
                  float(row["roof_compute_gops"]), float(row["intensity"])
                  * float(row["roof_dram_gbs"]))))
        cpu = next(r for r in steps if r["series"] == "c4" and r["R"] == "16")
        tf32 = next(r for r in steps if r["series"] == "g6-tf32" and r["R"] == "8")
        g1 = next(r for r in steps if r["series"] == "g1" and r["R"] == "8")
        ok = ok and (cpu["bytes_model"] == "" and cpu["roof_compute"] == ""
                     and cpu["algorithm"] == "" and tf32["roof_compute"] == ""
                     and close(tf32["attainable_gops"], float(tf32["intensity"])
                               * float(tf32["roof_dram_gbs"]))
                     and g1["algorithm"] == "" and g1["roof_compute"] == "ffma")
        above = [r for r in steps if r["platform"] == "gpu" and r["above_dram"] != str(int(
            float(r["gops"]) > float(r["intensity"]) * float(r["roof_dram_gbs"])))]
        ok = ok and not above
        report.check("e4_steps.csv: 408 rows, median, gops, model, intensity, roofs, algorithm, "
                     "tuning, telemetry; CPU without roofline; g6-tf32 memory roof only; "
                     "above_dram = gops above the DRAM roof", ok,
                     f"{len(steps)} rows, {len(above)} wrong above_dram")
        wanted = ["WINNER dense_n8000_s1 R=1-32 g4b1", "WINNER dense_n8000_s1 R=64-2048 g2",
                  "WINNER G81 R=1-2048 g5"]
        cpu_line = f"CPU dense_n8000_s1 R=1 best=c4 ratio_to_gpu={20.0 / 0.42:.4g}"
        cross = [x for x in lines if x.startswith("CROSS dense_n8000_s1 g4b1 g2 ")]
        value = float(cross[0].split("R*=")[1]) if cross else 0.0
        report.check("WINNER bands, CPU line, CROSS g4b1/g2 between 32 and 64",
                     all(w in lines for w in wanted) and cpu_line in lines
                     and 32 < value < 64 and "CROSS G81 g5 g2 R*=always_a" in lines,
                     f"{[x for x in lines if x.startswith('WINNER dense_n8000')]} {cross}")
        with open(out / "e4_cross.csv", newline="", encoding="utf-8") as handle:
            crosses = list(csv.DictReader(handle))
        with open(out / "e4_winners.csv", newline="", encoding="utf-8") as handle:
            winners = list(csv.DictReader(handle))
        w1 = next(w for w in winners if w["instance"] == "dense_n8000_s1" and w["R"] == "1")
        report.check("e4_cross.csv (8 + 8 + 3 + 1 pairs) and e4_winners.csv (CPU up to R 256)",
                     len(crosses) == 20 and len(winners) == 48 and w1["gpu_first"] == "g4b1"
                     and w1["gpu_second"] == "g2"
                     and close(w1["ratio_second_first"], 1.01 / 0.42)
                     and w1["cpu_best"] == "c4"
                     and all(w["cpu_best"] == "" for w in winners if int(w["R"]) > 256),
                     f"{len(crosses)} {len(winners)}")
        fractions = [x for x in lines if x.startswith("FRACTION ")]
        report.check("FRACTION lines of the GPU series (13 + 13 + 3 + 2) with the roof",
                     len(fractions) == 31
                     and any(x.startswith("FRACTION dense_n8000_s1 g6-tf32 R=1 ")
                             and x.endswith("roof=dram") for x in fractions)
                     and any(x.startswith("FRACTION dense_n32000_s1 g9 R=1 ")
                             and x.endswith("roof=bmma256") for x in fractions),
                     f"{len(fractions)}")
        clock = [x for x in lines if x.startswith("CLOCK ")]
        report.check("CLOCK: median 2700, one low point, temperature and power",
                     clock == ["CLOCK median=2700 p5=2700 low_points=1 temp_max=61 "
                               "power_median=50"], f"{clock}")
        e4b_line = [x for x in lines if x.startswith("E4B ")]
        normalized = 1.2 * (2400 / 2700)
        report.check("E4B: ratio 1.2, clock_ratio 2400/2700, normalized, chosen tile",
                     e4b_line == [f"E4B ratio=1.2 clock_ratio={2400 / 2700:.4g} "
                                  f"normalized={normalized:.4g} chosen=k128_128x64"],
                     f"{e4b_line}")
        with open(out / "e4b.csv", newline="", encoding="utf-8") as handle:
            e4b = list(csv.DictReader(handle))
        with open(out / "e4_roofs.csv", newline="", encoding="utf-8") as handle:
            roof_table = {r["name"]: r for r in csv.DictReader(handle)}
        imma = roof_table.get("imma", {})
        report.check("e4b.csv (six launches and the aggregate) and e4_roofs.csv (end = 0.9 start "
                     "for compute, median of the two rounds)",
                     len(e4b) == 7 and e4b[-1]["form"] == "all"
                     and close(e4b[-1]["ratio_forced_over_auto"], 1.2)
                     and e4b[1]["tiles"] == "k256_128x64"
                     and close(imma.get("ratio"), 0.9)
                     and close(imma.get("median"), float(imma.get("start", 0)) * 0.95)
                     and close(roof_table["dram_read"]["ratio"], 1.0)
                     and "bmma256" in roof_table
                     and any(x.startswith("ROOF imma start=") and x.endswith("ratio=0.9")
                             for x in lines), f"{len(e4b)} {imma}")
        plots = out / "plots"
        names = [f"{stem}_{i.name}" for i in e4.INSTANCES for stem in ("steps_vs_r", "roofline")]
        files = [plots / f"{name}.{ext}" for name in (*names, "e4b", "telemetry")
                 for ext in ("png", "pdf")]
        report.check("plots: steps_vs_r and roofline of the four instances, e4b, telemetry",
                     all(p.exists() and p.stat().st_size > 1000 for p in files),
                     ", ".join(p.name for p in files if not p.exists()))

    # 5. Incomplete point, bad header, no micro_start, usage.
    missing = out / "runs/dense_n8000_s1/g3_R2048.csv"
    missing.write_text(missing.read_text(encoding="utf-8").rsplit("\n", 2)[0] + "\n",
                       encoding="utf-8")
    result = analyze(tree)
    count = len((out / "e4_steps.csv").read_text(encoding="utf-8").splitlines()) - 1
    counted = dict(item.split("=") for item in plan("counts").stdout.split())
    report.check("an incomplete point (4 rows) is left out: exit 0, 407 rows, counts 407",
                 result.returncode == 0 and count == 407 and counted.get("points") == "407",
                 f"exit {result.returncode}, {count} rows, {counted.get('points')}")
    bad = out / "runs/dense_n8000_s1/g3_R1024.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    result = analyze(tree)
    report.check("a file with another header: exit 1 and the message",
                 result.returncode == 1 and "sbmc_e4: " in result.stderr
                 and "not a results schema 2 file" in result.stderr,
                 f"exit {result.returncode}: {result.stderr.strip()[:200]}")
    bad.unlink()
    (out / "micro_start.csv").unlink()
    result = analyze(tree)
    report.check("no micro_start.csv: exit 1", result.returncode == 1
                 and "micro_start.csv missing" in result.stderr, result.stderr.strip()[:200])
    result = analyze(tree, "raw", "analyse")
    report.check("usage error: exit 2", result.returncode == 2 and "sbmc_e4: " in result.stderr,
                 result.stderr.strip()[:200])

    # 6. The plan t4.
    e4.use_plan("t4", "e4t4")
    points = e4.plan()
    report.check("plan t4 in process: 144 points, 6 series of 12 R on two instances, 5 pairs",
                 len(points) == 144 and points[0] == ("dense_n8000_s1", "g1", 1)
                 and points[-1] == ("dense_n20000_s1", "g6-fp16", 2048)
                 and [i.name for i in e4.INSTANCES] == ["dense_n8000_s1", "dense_n20000_s1"]
                 and e4.BLOCKS["dense_n20000_s1"] == ("g1", "g2", "g3b", "g4b1", "g9", "g6-fp16")
                 and len(e4.PAIRS["dense_n8000_s1"]) == 5 and e4.E4B_ORDER == ()
                 and e4.e4b_steps(work) is None, f"{len(points)}")
    t4tree = work / "t4tree"
    t4out = t4tree / "e4t4"
    t4expected = write_points(e4, t4out)
    write_micro(t4out, repo)
    e4.use_plan("laptop")
    report.check("use_plan laptop restores the laptop plan",
                 len(e4.plan()) == 408 and e4.E4_DIR == Path("results/f21/e4"))

    def t4plan(*argv: str) -> subprocess.CompletedProcess:
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import sbmc_e4; "
                "sys.exit(sbmc_e4.plan_main(sys.argv[2:]))")
        return subprocess.run([sys.executable, "-I", "-B", "-c", code, str(pyroot), "--plan",
                               "t4", "--dir", "e4t4", *argv], cwd=t4tree, capture_output=True,
                              text=True, check=False, timeout=600)

    listing = t4plan("series").stdout.splitlines()
    out = t4plan("steps", "dense_n20000_s1", "g9", "512").stdout.split()
    report.check("plan_main --plan t4 series and steps",
                 len(listing) == 12 and listing[0].startswith("dense_n8000_s1|g1|1,2,4,")
                 and any(x.startswith("dense_n20000_s1|g6-fp16|") and "--algo bsb" in x
                         and "--eval-every 0" in x for x in listing)
                 and out == [str(t4expected[("dense_n20000_s1", "g9", 512)]), "1"],
                 f"{len(listing)} {out}")
    counted = dict(item.split("=") for item in t4plan("counts").stdout.split())
    report.check("plan_main --plan t4 counts: 144 points, 12 probes, 720 report lines, no E4b",
                 counted == dict(points="144", probes="12", reports="720",
                                 reports_expected="720", telemetry="720", gpu_rows="720",
                                 e4b="0"), f"{counted}")
    result = analyze(t4tree, "raw", "analyze", "--root", str(t4tree), "--plan", "t4", "--dir",
                     "e4t4")
    lines = result.stdout.splitlines()
    names = sorted(x.name for x in t4out.iterdir() if x.is_file())
    report.check("analyze --plan t4: exit 0, E4T4_DONE, analysis.txt equal to stdout, the files",
                 result.returncode == 0 and lines[-1:] == ["E4T4_DONE"]
                 and (t4out / "analysis.txt").read_text(encoding="utf-8").splitlines() == lines
                 and names == ["analysis.txt", "e4t4_cross.csv", "e4t4_roofs.csv",
                               "e4t4_steps.csv", "e4t4_winners.csv", "micro_end.csv",
                               "micro_start.csv"],
                 f"exit {result.returncode}: {result.stderr.strip()[:300]} {names}")
    if result.returncode == 0:
        with open(t4out / "e4t4_steps.csv", newline="", encoding="utf-8") as handle:
            steps = list(csv.DictReader(handle))
        with open(t4out / "e4t4_cross.csv", newline="", encoding="utf-8") as handle:
            crosses = list(csv.DictReader(handle))
        with open(t4out / "e4t4_winners.csv", newline="", encoding="utf-8") as handle:
            winners = list(csv.DictReader(handle))
        row = next(r for r in steps if r["instance"] == "dense_n8000_s1" and r["series"] == "g9"
                   and r["R"] == "64")
        ms = 2.0 + 0.05 * 64
        nnz = 8000 * 7999 // 2
        traffic = p8 * p8 / 8 + 27.25 * p8 * 64
        kinds = {x.split()[0] for x in lines}
        report.check("e4t4_steps.csv (144 rows), e4t4_cross.csv (10), e4t4_winners.csv (24)",
                     len(steps) == 144 and len(crosses) == 10 and len(winners) == 24
                     and close(row["ms_per_step"], ms) and close(row["bytes_model"], traffic)
                     and close(row["gops"], 4 * nnz * 64 / (ms * 1e6))
                     and row["roof_compute"] in ("bmma", "bmma256")
                     and [(c["a"], c["b"]) for c in crosses[:5]] == list(e4.T4_PAIRS),
                     f"{len(steps)} {len(crosses)} {len(winners)}")
        report.check("lines of the plan t4: ROOF, WINNER, CROSS, FRACTION (12), CLOCK",
                     kinds == {"ROOF", "WINNER", "CROSS", "FRACTION", "CLOCK", "E4T4_DONE"}
                     and "WINNER dense_n8000_s1 R=1-32 g4b1" in lines
                     and "WINNER dense_n8000_s1 R=64-2048 g2" in lines
                     and "WINNER dense_n20000_s1 R=1-2048 g2" in lines
                     and sum(x.startswith("FRACTION ") for x in lines) == 12
                     and sum(x.startswith("CROSS ") for x in lines) == 10, f"{sorted(kinds)}")
        files = [t4out / "plots" / f"{stem}_{i}.{ext}" for i in ("dense_n8000_s1",
                                                                 "dense_n20000_s1")
                 for stem in ("steps_vs_r", "roofline") for ext in ("png", "pdf")]
        report.check("plots of the plan t4: steps_vs_r and roofline of the two instances only",
                     all(f.exists() and f.stat().st_size > 1000 for f in files)
                     and len(list((t4out / "plots").iterdir())) == 8,
                     ", ".join(f.name for f in files if not f.exists()))
    result = t4plan("counts", "extra")
    bad = analyze(t4tree, "raw", "analyze", "--root", str(t4tree), "--plan", "t4")
    worse = analyze(t4tree, "raw", "analyze", "--root", str(t4tree), "--dir", "e4t4")
    report.check("usage errors: --plan t4 without --dir, --dir without --plan t4 (exit 2)",
                 result.returncode == 2 and bad.returncode == 2 and worse.returncode == 2
                 and "requires --dir" in bad.stderr and "--plan t4 only" in worse.stderr,
                 f"{result.returncode} {bad.returncode} {worse.returncode}")

    verdict = "PASS" if report.failures == 0 else "FAIL"
    print(f"E4_VERDICT: {verdict}")
    return EXIT_PASS if report.failures == 0 else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
