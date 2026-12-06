#!/usr/bin/env python3
"""F12-R2 and F12-R3: synthetic tests of the G4 analysis, python/sbmc_g4.py (no GPU needed).

Two instances with all three series and a third with g2 and g4b2 only, R in {1, 2, 4, 64}, three
repetitions per group: medians and quartiles, gops, bytes_model and intensity of the three series
with N_pad rounded up to 128, ratio_g2; r_faster, r_cross and monotone in a monotone case, a case
without crossing (G4 always faster, G4 never faster) and a non-monotone case; g4_configs with
match and "mixed" (the warm-up report excluded); the roofs from a fake micro CSV; the four plots
and analysis.txt. F12-R3: threads 3, 2 and 3 in the repetitions of a g2, a g4 and a forced group
(the host team of the final check changes between repetitions) give exit status 0 and the same
outputs. Exit status 1 for: run_tag and variant that disagree, a product in --algorithms that
disagrees with the series, a chosen configuration other than the forced one, a missing popc roof,
a group with different dt or steps, threads that is not a positive integer, another header, a
missing file; 2 for wrong options.
Exit status 0 passed, 1 failed, 77 without NumPy or matplotlib.
"""
from __future__ import annotations

import argparse
import csv
import math
import subprocess
import sys
from pathlib import Path

PYROOT = Path(__file__).resolve().parents[2] / "python"
sys.path.insert(0, str(PYROOT))
from sbmc_micro import MICRO_COLUMNS  # noqa: E402
from sbmc_tts import RESULTS_COLUMNS_2  # noqa: E402

GRID = (1, 2, 4, 64)
FACTORS = (0.5, 1, 2)  # per repetition: median t, q1 0.75 t, q3 1.5 t
CONFIGS = ("warp_rows", "tile_small", "tile_large")


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def require(condition, text):
    if not condition:
        raise AssertionError(text)


def expect(row, **expected):
    for key, value in expected.items():
        ok = (math.isclose(float(row[key]), value, rel_tol=1e-9, abs_tol=1e-12)
              if isinstance(value, (int, float)) else row[key] == value)
        require(ok, f"{row.get('instance')} {row.get('series')} R={row.get('replicas')} {key}: "
                    f"got {row[key]!r}, expected {value!r}")


def result(tag, variant, instance, n, r, t, rep, **extra):
    row = dict.fromkeys(RESULTS_COLUMNS_2, "")
    row.update(schema_version="2", instance=instance, algo="dsb", variant=variant, n=n,
               replicas=r, steps=20, rep=rep, threads=min(r, 4), dt="1.25", c0="0.01",
               t_step_us=t, t_run_ms=t * 20 / 1000, run_tag=tag)
    row.update(extra)
    return row


def micro_row(bench, kernel, size, **values):
    row = dict.fromkeys(MICRO_COLUMNS, "")
    row.update(schema_version="1", round="1", bench=bench, kernel=kernel, size_bytes=size,
               check="PASS", **values)
    return row


# Median step times (us) per instance, series and R.
TIMES = {
    ("A", 100): {"g2": (10, 20, 40, 640), "g4b1": (5, 15, 50, 700), "g4b2": (1, 2, 4, 64)},
    ("B", 200): {"g2": (10, 20, 40, 640), "g4b1": (5, 30, 20, 700), "g4b2": (10, 20, 40, 640)},
    ("C", 300): {"g2": (10, 20, 40, 640), "g4b2": (20, 40, 80, 1280)},
}
# Forced configurations on A (median us; None: not run) and the chosen configurations of the four
# g4b1 calls (warm-up first) of each R.
CONFIG_TIMES = {1: (3, 4, 5), 2: (4, 3, 5), 4: (6, 6, 7), 64: (None, 9, 8)}
AUTO_CALLS = {1: ["warp_rows"] * 4, 2: ["tile_large"] + ["tile_small"] * 3,
              4: ["tile_small", "tile_small", "warp_rows", "tile_small"], 64: ["tile_small"] * 4}


def report(tag, instance, r, call, product, chosen, candidates):
    return (f"{tag} {instance} R={r} sbmc_run: g4 call={call} replicas={r} product={product} "
            f"candidates={candidates} chosen={CONFIGS.index(chosen)} tuning_ms=0.123 "
            f"algorithm={chosen}")


def campaign():
    """The rows of steps.csv and configs.csv, the micro rows and the lines of algorithms.txt."""
    steps, configs, lines = [], [], []
    for (instance, n), table in TIMES.items():
        for series, times in table.items():
            variant = "g2" if series == "g2" else "g4"
            for r, t in zip(GRID, times):
                for rep, factor in enumerate(FACTORS):
                    steps.append(result(f"f12r2_{series}", variant, instance, n, r, t * factor,
                                        rep))
                if series == "g2":
                    continue
                product = "popc_b1" if series == "g4b1" else "popc_b2"
                chosen = (AUTO_CALLS[r] if (instance, series) == ("A", "g4b1")
                          else ["tile_small"] * 4)
                lines += [report(f"f12r2_{series}", instance, r, k, product, c, 2 + (r <= 32))
                          for k, c in enumerate(chosen, 1)]
    for r, times in CONFIG_TIMES.items():
        for config, t in zip(CONFIGS, times):
            if t is None:
                continue
            for rep, factor in enumerate(FACTORS):
                configs.append(result(f"f12r2_cfg_{config}", "g4", "A", 100, r, t * factor, rep))
            lines += [report(f"f12r2_cfg_{config}", "A", r, k, "popc_b1", config, 1)
                      for k in range(1, 5)]
    micro = [micro_row("bandwidth", "read", str(size << 20), gbps=str(gbps))
             for size, gbps in ((8, 1000), (1024, 200), (64, 400))]
    micro += [micro_row("bandwidth", "copy", str(1024 << 20), gbps="150")]
    micro += [micro_row("compute", kernel, "", gops=str(gops), sm_clock_kernel_mhz="2000",
                        ops_per_clk_sm=str(opc))
              for kernel, gops, opc in (("ffma", 9000, 256), ("popc", 20000, 512),
                                        ("imma", 100000, 2048))]
    return steps, configs, micro, lines


def main(work):
    work.mkdir(parents=True, exist_ok=True)
    steps, configs, micro, algorithms = (work / name for name in
                                         ("steps.csv", "configs.csv", "micro.csv",
                                          "algorithms.txt"))
    out = work / "analysis"
    command = [sys.executable, "-I", "-B", str(PYROOT / "sbmc_g4.py"), "analyze",
               "--steps", str(steps), "--configs", str(configs), "--micro", str(micro),
               "--algorithms", str(algorithms), "--out", str(out)]

    def invoke(status, cmd=command, diagnostic=None):
        proc = subprocess.run(cmd, capture_output=True, text=True)
        require(proc.returncode == status, f"exit {proc.returncode} != {status}: {proc.stderr}")
        if diagnostic:
            require(diagnostic in proc.stderr, f"missing {diagnostic!r}: {proc.stderr}")

    step_rows, config_rows, micro_rows, lines = campaign()

    def write_all():
        write_csv(steps, RESULTS_COLUMNS_2, step_rows)
        write_csv(configs, RESULTS_COLUMNS_2, config_rows)
        write_csv(micro, MICRO_COLUMNS, micro_rows)
        algorithms.write_text("\n".join(lines) + "\n", encoding="utf-8")

    write_all()
    invoke(0)

    # Steps summary: P = 128 for n 100, 256 for n 200 and 384 for n 300.
    summary = {(x["instance"], x["series"], int(x["replicas"])): x
               for x in read_csv(out / "g4_steps_summary.csv")}
    require(len(summary) == 32, f"{len(summary)} groups instead of 32")
    for (instance, n), table in TIMES.items():
        p = (n + 127) // 128 * 128
        for series, times in table.items():
            for r, t in zip(GRID, times):
                traffic = {"g2": p * p + 27 * p * r, "g4b1": p * p / 8 + 27.25 * p * r,
                           "g4b2": p * p / 4 + 4 * p + 27.25 * p * r}[series]
                g2 = table["g2"][GRID.index(r)]
                expect(summary[instance, series, r], n=n, reps=3, t_step_us=t,
                       t_step_q1_us=0.75 * t, t_step_q3_us=1.5 * t,
                       gops=2 * n * n * r / (1000 * t), bytes_model=traffic,
                       intensity=2 * n * n * r / traffic,
                       ratio_g2="" if series == "g2" else g2 / t)
    print("steps summary: PASS")

    cross = {(x["instance"], x["series"]): x for x in read_csv(out / "g4_crossover.csv")}
    require(set(cross) == {("A", "g4b1"), ("A", "g4b2"), ("B", "g4b1"), ("B", "g4b2"),
                           ("C", "g4b2")}, f"crossover rows {sorted(cross)}")
    expect(cross["A", "g4b1"], r_faster="1;2", r_cross="4", monotone="1")  # monotone
    expect(cross["A", "g4b2"], r_faster="1;2;4;64", r_cross="", monotone="1")  # always G4
    expect(cross["B", "g4b1"], r_faster="1;4", r_cross="64", monotone="0")  # not monotone
    expect(cross["B", "g4b2"], r_faster="", r_cross="1", monotone="1")  # equal: never G4
    expect(cross["C", "g4b2"], r_faster="", r_cross="1", monotone="1")  # never G4
    print("crossover: PASS")

    table = {int(x["replicas"]): x for x in read_csv(out / "g4_configs.csv")}
    require(sorted(table) == list(GRID), f"config rows {sorted(table)}")
    expect(table[1], instance="A", n=100, t_warp_rows_us=3, t_tile_small_us=4, t_tile_large_us=5,
           fastest="warp_rows", auto="warp_rows", match="1")
    expect(table[2], fastest="tile_small", auto="tile_small", match="1")  # warm-up excluded
    expect(table[4], fastest="warp_rows", auto="mixed", match="0")  # tie: the smallest index
    expect(table[64], t_warp_rows_us="", t_tile_small_us=9, t_tile_large_us=8,
           fastest="tile_large", auto="tile_small", match="0")
    print("configurations: PASS")

    for name in ("steps_vs_r.png", "ratio_vs_r.png", "roofline.png", "configs_vs_r.png"):
        path = out / "plots" / name
        require(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), f"invalid {name}")
    text = (out / "analysis.txt").read_text(encoding="utf-8").splitlines()
    require(len(text) == 9 and len(text) <= 16, f"analysis.txt has {len(text)} lines: {text}")
    require(text[0] == "ROOFS dram_read=200 GB/s l2_read=1000 GB/s popc=20000 GOPS at 2000 MHz "
            "imma=100000 GOPS at 2000 MHz", f"roofs line: {text[0]}")
    require(text[1] == "CROSS A N=100: g4b1 r_faster=1;2 r_cross=4 monotone=1; "
            "g4b2 r_faster=1;2;4;64 r_cross=none monotone=1", f"cross line: {text[1]}")
    require(text[4].startswith("STEP A N=100: R=1 g2=10 us g4b1=5 us (x2) g4b2=1 us (x10); R=64 ")
            and text[4].endswith("R=2048 n/a"), f"step line: {text[4]}")
    require(text[7] == "FRACTION B R=2048: g4b1/popc=n/a g2/imma=n/a", f"fraction: {text[7]}")
    require(text[8] == "CONFIGS A: match 2/4 R; fastest warp_rows R=1, tile_small R=2, "
            "warp_rows R=4, tile_large R=64", f"configs line: {text[8]}")
    print("plots and analysis.txt: PASS")

    # The fraction at R 2048: one more R on B only (the dense instance with the largest n).
    extra = [result(f"f12r2_{s}", "g2" if s == "g2" else "g4", "B", 200, 2048, t * f, k)
             for s, t in (("g2", 1000), ("g4b1", 2000)) for k, f in enumerate(FACTORS)]
    step_rows += extra
    lines += [report("f12r2_g4b1", "B", 2048, k, "popc_b1", "tile_large", 2) for k in range(1, 5)]
    write_all()
    invoke(0)
    text = (out / "analysis.txt").read_text(encoding="utf-8").splitlines()
    gops_g4, gops_g2 = 2 * 200 * 200 * 2048 / (1000 * 2000), 2 * 200 * 200 * 2048 / (1000 * 1000)
    require(text[7] == f"FRACTION B R=2048: g4b1/popc={gops_g4 / 20000:.4g} "
            f"g2/imma={gops_g2 / 100000:.4g}", f"fraction: {text[7]}")
    step_rows = step_rows[:-len(extra)]
    lines = lines[:-4]
    print("fractions: PASS")

    # F12-R3: threads may change inside a group (G2 and G4 report the host team of the final
    # check); the outputs stay the same.
    write_all()
    invoke(0)
    outputs = ("g4_steps_summary.csv", "g4_crossover.csv", "g4_configs.csv", "analysis.txt")
    before = {name: (out / name).read_bytes() for name in outputs}
    team = [dict(row) for row in step_rows]
    for tag in ("f12r2_g2", "f12r2_g4b1"):
        group = [row for row in team if (row["run_tag"], row["instance"], row["replicas"]) ==
                 (tag, "A", 4)]
        require(len(group) == 3, f"{tag}: {len(group)} rows")
        for row, threads in zip(group, (3, 2, 3)):
            row["threads"] = threads
    forced = [dict(row) for row in config_rows]
    for row, threads in zip([row for row in forced if row["run_tag"] == "f12r2_cfg_tile_small"
                             and row["replicas"] == 64], (3, 2, 3)):
        row["threads"] = threads
    write_csv(steps, RESULTS_COLUMNS_2, team)
    write_csv(configs, RESULTS_COLUMNS_2, forced)
    invoke(0)
    for name in outputs:
        require((out / name).read_bytes() == before[name], f"{name} changed with threads 3, 2, 3")
    print("threads of the check team: PASS")

    # Invalid inputs: exit status 1 with the file and the line.
    write_all()
    bad = [dict(row) for row in step_rows]
    bad[3]["variant"] = "g2"
    bad[3]["run_tag"] = "f12r2_g4b1"
    write_csv(steps, RESULTS_COLUMNS_2, bad)
    invoke(1, diagnostic=f"{steps}:5: run_tag f12r2_g4b1 needs variant g4")
    bad = [dict(row) for row in step_rows]
    bad[1]["dt"] = "0.5"
    write_csv(steps, RESULTS_COLUMNS_2, bad)
    invoke(1, diagnostic=f"{steps}:3: inconsistent dt")
    bad = [dict(row) for row in step_rows]
    bad[2]["steps"] = "30"
    write_csv(steps, RESULTS_COLUMNS_2, bad)
    invoke(1, diagnostic=f"{steps}:4: inconsistent steps")
    bad = [dict(row) for row in step_rows]
    bad[2]["threads"] = "0"
    write_csv(steps, RESULTS_COLUMNS_2, bad)
    invoke(1, diagnostic=f"{steps}:4: invalid threads='0'")
    steps.write_text("bad,header\n1,2\n", encoding="utf-8")
    invoke(1, diagnostic=f"{steps}:1: incorrect CSV header")
    write_all()
    original = algorithms.read_text(encoding="utf-8")
    first_g4b1 = next(i for i, line in enumerate(lines) if line.startswith("f12r2_g4b1 A R=1 "))
    algorithms.write_text(original.replace(lines[first_g4b1],
                                           lines[first_g4b1].replace("popc_b1", "popc_b2")),
                          encoding="utf-8")
    invoke(1, diagnostic=f"{algorithms}:{first_g4b1 + 1}: product popc_b2 differs from popc_b1")
    forced = next(i for i, line in enumerate(lines) if line.startswith("f12r2_cfg_tile_small"))
    algorithms.write_text(original.replace(
        lines[forced], lines[forced].replace("chosen=1", "chosen=2").replace(
            "algorithm=tile_small", "algorithm=tile_large")), encoding="utf-8")
    invoke(1, diagnostic=f"{algorithms}:{forced + 1}: chosen tile_large (candidates 1) differs "
           "from the forced configuration tile_small")
    algorithms.write_text(original, encoding="utf-8")
    write_csv(micro, MICRO_COLUMNS, [row for row in micro_rows if row["kernel"] != "popc"])
    invoke(1, diagnostic="missing point of the micro CSV: compute popc")
    write_all()
    configs.unlink()
    invoke(1, diagnostic=f"{configs}:")
    write_all()
    invoke(2, command + ["--bogus"])
    invoke(2, [arg for arg in command if arg not in ("--micro", str(micro))])
    invoke(0)
    print("invalid inputs and usage: PASS")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workdir", type=Path, required=True)
    args = parser.parse_args()
    try:
        import numpy  # noqa: F401
        import matplotlib  # noqa: F401
    except ImportError as exc:
        print(f"G4_VERDICT: SKIP ({exc})")
        sys.exit(77)
    try:
        main(args.workdir.resolve())
        print("G4_VERDICT: PASS")
    except (AssertionError, OSError, ValueError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        print("G4_VERDICT: FAIL")
        sys.exit(1)
