#!/usr/bin/env python3
"""F10-R2 and F12-R2: integration tests of sbmc_run G1, G2 and G4; exit 77 without a device.

G4 (F12-R2) takes every check of G2 (rows, metadata, teams, strict equality with C0 and C1, the
device and check modes) and in every build gives the rows and replica files of G2 (all but
timestamp and variant). In addition: the forced configurations (warp_rows with R <= 32,
tile_small, tile_large) give the rows of the automatic choice but the times, with candidates=1
and chosen = the forced index; product popc_b1 on a dense instance and popc_b2 on G1;
--bit-encoding 2 on a dense instance gives popc_b2 and the same rows; --bit-encoding 1 on G1 is an
error of the solver (exit status 1, no row); one line "sbmc_run: g4 call=" per call, warm-ups
included, in the order of the calls.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from sbmc_tts import REPLICA_COLUMNS, RESULTS_COLUMNS_2  # noqa: E402

METADATA = ("gpu", "driver", "cuda", "cublas")
TELEMETRY = ("sm_clock_avg_mhz", "temp_max_c", "power_avg_w")
TIMES = ("t_setup_ms", "t_solve_ms", "t_step_us", "t_prep_ms", "t_run_ms", "t_check_ms")
EQUAL_FIELDS = ("best_cut", "mean_cut", "n_success", "p_s", "dt", "c0")
FOUR = "tests/data/four_nodes.rudy"
GSET = "data/gset/G1"
CONFIGS = ("warp_rows", "tile_small", "tile_large")  # kSbBitsConfigs, src/gpu/sb_bits.hpp
G4_REPORT = re.compile(r"sbmc_run: g4 call=(\d+) replicas=(\d+) product=(popc_b1|popc_b2) "
                       r"candidates=(\d+) chosen=(\d+) tuning_ms=(\d+\.\d{3}) algorithm=(\S+)")
REPLICA_EQUAL = [c for c in REPLICA_COLUMNS if c not in ("timestamp", "variant")]


def require(condition, detail):
    if not condition:
        raise AssertionError(detail)


def read_rows(path, columns):
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        require(reader.fieldnames == columns, f"{path}: incorrect header")
        rows = list(reader)
    require(all(None not in r and None not in r.values() for r in rows), f"{path}: bad row")
    return rows


def compare(left, right, fields):
    require(len(left) == len(right), f"row counts differ: {len(left)} != {len(right)}")
    for i, (a, b) in enumerate(zip(left, right)):
        for field in fields:
            require(a[field] == b[field], f"row {i + 2}, {field}: {a[field]!r} != {b[field]!r}")


def g4_reports(proc, calls, replicas, product, forced=None):
    """The lines "sbmc_run: g4 call=" of one invocation: one per call, in order."""
    lines = [line for line in proc.stderr.splitlines() if line.startswith("sbmc_run: g4 call=")]
    require(len(lines) == calls, f"expected {calls} g4 reports, got {lines}")
    chosen_names = []
    for i, line in enumerate(lines, 1):
        match = G4_REPORT.fullmatch(line)
        require(match is not None, f"malformed g4 report: {line}")
        call, r, count, chosen = (int(match.group(k)) for k in (1, 2, 4, 5))
        require(call == i and r == replicas and match.group(3) == product, line)
        require(0 <= chosen < len(CONFIGS) and match.group(7) == CONFIGS[chosen], line)
        if forced is None:
            require(count == (3 if r <= 32 else 2) and (r <= 32 or chosen > 0), line)
        else:
            require(count == 1 and chosen == CONFIGS.index(forced), line)
        chosen_names.append(CONFIGS[chosen])
    return chosen_names


def check_times(row):
    prep, run, check, solve, step = (float(row[c]) for c in (
        "t_prep_ms", "t_run_ms", "t_check_ms", "t_solve_ms", "t_step_us"))
    require(all(math.isfinite(t) and t >= 0 for t in (prep, run, check, solve, step)), "times")
    require(prep + run + check <= solve + 0.002, "sum of phases exceeds solver time")
    steps = int(row["steps"])
    require(abs(step - run * 1000 / steps) <= 0.0005 + 0.0005 * 1000 / steps,
            "step time does not match run time")


def g4_checks(run, invoke, base, work):
    """F12-R2: the options of G4 and its reports on stderr."""
    times = (*TIMES, "timestamp")
    # The forced configurations on G1 with R = 32 (warp_rows allowed): the rows of the automatic
    # choice but the times; one report per call, warm-up included.
    common = base(GSET, 32)
    common[common.index("--warmup") + 1] = "1"
    auto, auto_per, proc = run("g4_config_auto", common, "g4", ["--no-telemetry"])
    g4_reports(proc, 3, 32, "popc_b2")
    for config in CONFIGS:
        rows, per, proc = run(f"g4_config_{config}", common, "g4",
                              ["--no-telemetry", "--bit-config", config])
        g4_reports(proc, 3, 32, "popc_b2", forced=config)
        compare(rows, auto, [c for c in RESULTS_COLUMNS_2 if c not in times])
        compare(per, auto_per, [c for c in REPLICA_COLUMNS if c != "timestamp"])
    print("g4 forced configurations: PASS")
    # The encodings on a dense instance: auto is 1 bit there; 2 bits give the same rows, and so
    # does G2.
    dense = ["--dense", "300", "--instance-seed", "1", "--algo", "dsb", "--replicas", "33",
             "--steps", "100", "--dt", "0.5", "--warmup", "0", "--target", "0"]
    one, one_per, proc = run("g4_dense_auto", dense, "g4", ["--no-telemetry"])
    g4_reports(proc, 2, 33, "popc_b1")
    rows, per, proc = run("g4_dense_bits1", dense, "g4", ["--no-telemetry", "--bit-encoding", "1"])
    g4_reports(proc, 2, 33, "popc_b1")
    compare(rows, one, [c for c in RESULTS_COLUMNS_2 if c not in times])
    rows, per, proc = run("g4_dense_bits2", dense, "g4", ["--no-telemetry", "--bit-encoding", "2"])
    g4_reports(proc, 2, 33, "popc_b2")
    compare(rows, one, [c for c in RESULTS_COLUMNS_2 if c not in times])
    compare(per, one_per, [c for c in REPLICA_COLUMNS if c != "timestamp"])
    rows, per, proc = run("g4_dense_g2", dense, "g2", ["--no-telemetry"])
    compare(rows, one, EQUAL_FIELDS)
    compare(per, one_per, REPLICA_EQUAL)
    require(not any(line.startswith("sbmc_run: g4 call=") for line in proc.stderr.splitlines()),
            "g2 wrote a g4 report")
    print("g4 encodings: PASS")
    # One bit on a graph that is not complete: an error of the solver, no row.
    path = work / "g4_bits1_g1.csv"
    path.unlink(missing_ok=True)
    bad = invoke(base(GSET, 4, 10) + ["--variant", "g4", "--no-telemetry",
                                      "--bit-encoding", "1", "--out", str(path)])
    require(bad.returncode == 1 and "run_sb_gpu_bits: " in bad.stderr
            and "1-bit encoding" in bad.stderr and not path.exists()
            and "sbmc_run: g4 call=" not in bad.stderr, f"--bit-encoding 1 on G1: {bad.stderr}")
    print("g4 errors: PASS")


def main(args):
    work = args.workdir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    exe = str(args.sbmc_run.resolve())
    environment = dict(os.environ, OMP_DYNAMIC="FALSE", OMP_NUM_THREADS="4")

    def invoke(extra, *, env=None):
        return subprocess.run([exe, *extra], capture_output=True, text=True,
                              env=environment if env is None else env)

    def base(instance, r=33, m=100, dt="0.5"):
        return ["--instance", instance, "--algo", "dsb", "--replicas", str(r),
                "--steps", str(m), "--dt", dt, "--warmup", "0", "--target", "0"]

    def run(name, common, variant, options, *, repeats=2, replicas=True, env=None):
        path = work / f"{name}.csv"
        per = work / f"{name}_replicas.csv"
        path.unlink(missing_ok=True)
        per.unlink(missing_ok=True)
        command = common + ["--variant", variant, "--reps", str(repeats), "--out", str(path)]
        if replicas:
            command += ["--replica-out", str(per)]
        proc = invoke(command + options, env=env)
        require(proc.returncode == 0, f"{name}: exit {proc.returncode}: {proc.stderr}")
        rows = read_rows(path, RESULTS_COLUMNS_2)
        require(len(rows) == repeats, f"{name}: incorrect repetition count")
        per_rows = read_rows(per, REPLICA_COLUMNS) if replicas else []
        for k, row in enumerate(rows):
            require(row["variant"] == variant and row["schema_version"] == "2", name)
            r = int(row["replicas"])
            require(int(row["rep"]) == k and int(row["first_replica"]) == k * r, name)
            check_times(row)
            if replicas:
                block = per_rows[k * r:(k + 1) * r]
                require(len(block) == r, f"{name}: wrong replica count")
                require([int(x["replica"]) for x in block] == list(range(k * r, (k + 1) * r)),
                        f"{name}: incorrect global replica indices")
                require(all(x["variant"] == variant and x["rep"] == str(k) for x in block), name)
        if replicas:
            require(len(per_rows) == repeats * int(rows[0]["replicas"]), name)
        return rows, per_rows, proc

    minimal = base(FOUR, 1, 1) + ["--variant", "g1", "--no-telemetry"]
    probe = invoke(minimal)
    if probe.returncode == 1 and "no CUDA device" in probe.stderr:
        print("RUN_GPU_VERDICT: SKIP")
        return 77
    require(probe.returncode == 0, f"device probe: exit {probe.returncode}: {probe.stderr}")

    def strict_compare(name, common, rows, per):
        for variant, options in (("c0", []), ("c1", ["--threads", "3"])):
            cpu, cpu_per, _ = run(f"{name}_{variant}", common, variant, options)
            compare(rows, cpu, EQUAL_FIELDS)
            compare(per, cpu_per, [c for c in REPLICA_COLUMNS if c not in ("timestamp", "variant")])

    g2_points = {}
    for variant in ("g1", "g2", "g4"):
        for name, instance in (("four", FOUR), ("gset", GSET)):
            common = base(instance)
            rows, per, proc = run(f"{variant}_{name}", common, variant,
                                  ["--threads", "34", "--no-telemetry", "--gpu-check", "host"])
            for row in rows:
                require(all(row[c] for c in METADATA), f"{name}: missing GPU metadata")
                require(not any(row[c] for c in TELEMETRY), f"{name}: unexpected telemetry")
                require(row["threads"] == "33", f"{name}: expected min(34, 33) threads")
                require(re.fullmatch(r"\d+\.\d+", row["driver"]) is not None, "driver format")
                require(re.fullmatch(r"\d+\.\d+", row["cuda"]) is not None, "cuda format")
                require(re.fullmatch(r"\d+\.\d+\.\d+", row["cublas"]) is not None, "cuBLAS format")
            compare(rows[:1], rows[1:], METADATA)
            if args.strict_fp == "1":
                strict_compare(f"{variant}_{name}", common, rows, per)
            if variant == "g2" and args.strict_fp == "1":
                g1, gp, _ = run(f"g1_pair_{name}", common, "g1", ["--no-telemetry"])
                compare(rows, g1, EQUAL_FIELDS)
                compare(per, gp,
                        [c for c in REPLICA_COLUMNS if c not in ("timestamp", "variant")])
            if variant == "g2":
                g2_points[name] = rows, per
            if variant == "g4":
                # Every build: the bits of G2 (both products are exact integer counts).
                g4_reports(proc, 2, 33, "popc_b2")
                compare(rows, g2_points[name][0], EQUAL_FIELDS)
                compare(per, g2_points[name][1], REPLICA_EQUAL)
            print(f"{variant} {name}: PASS")

        if args.strict_fp == "1":
            common = base(GSET, dt="auto") + ["--c0", "lambda"]
            rows, per, _ = run(f"{variant}_auto", common, variant, ["--no-telemetry"])
            strict_compare(f"{variant}_auto", common, rows, per)
            if variant in ("g2", "g4"):
                g1, gp, _ = run(f"g1_pair_auto_{variant}", common, "g1", ["--no-telemetry"])
                compare(rows, g1, EQUAL_FIELDS)
                compare(per, gp,
                        [c for c in REPLICA_COLUMNS if c not in ("timestamp", "variant")])
            print(f"{variant} auto/lambda: PASS")

    rows, _, proc = run("telemetry", base(GSET, 1024, 2000), "g1", [], repeats=1, replicas=False)
    for field in TELEMETRY:
        value = rows[0][field]
        require(not value or (math.isfinite(float(value)) and float(value) > 0), field)
    if not shutil.which(environment.get("SBMC_NVIDIA_SMI") or "nvidia-smi"):
        require(not any(rows[0][c] for c in TELEMETRY)
                and "telemetry disabled" in proc.stderr.lower(),
                f"missing nvidia-smi: {proc.stderr}")
    missing = dict(environment, SBMC_NVIDIA_SMI=str(work / "missing-nvidia-smi"))
    rows, _, proc = run("missing_telemetry", base(FOUR), "g1", [], repeats=1, env=missing)
    require(not any(rows[0][c] for c in TELEMETRY) and "telemetry disabled" in proc.stderr.lower(),
            f"missing sampler warning: {proc.stderr}")
    print("telemetry: PASS")

    for variant in ("g1", "g2", "g4"):
        a, ap, _ = run("threads0", base(GSET), variant,
                       ["--threads", "0", "--no-telemetry", "--gpu-check", "host"])
        b, bp, _ = run("threads2", base(GSET), variant,
                       ["--threads", "2", "--no-telemetry", "--gpu-check", "host"])
        require(all(x["threads"] == "4" for x in a) and all(x["threads"] == "2" for x in b),
                "check_threads teams")
        compare(a, b, [c for c in RESULTS_COLUMNS_2 if c not in (*TIMES, "threads", "timestamp")])
        compare(ap, bp, [c for c in REPLICA_COLUMNS if c != "timestamp"])
        print("threads: PASS")

        minimal = base(FOUR, 1, 1) + ["--variant", variant, "--no-telemetry"]
        path = work / "invalid_device.csv"
        path.unlink(missing_ok=True)
        bad = invoke(minimal + ["--device", str(2**31 - 1), "--out", str(path)])
        match = re.search(r"CUDA device count (\d+)", bad.stderr)
        require(bad.returncode == 1 and match and not path.exists(), f"device count: {bad.stderr}")
        count = match.group(1)
        bad = invoke(minimal + ["--device", count, "--out", str(path)])
        require(bad.returncode == 1 and f"--device {count}" in bad.stderr
                and f"CUDA device count {count}" in bad.stderr and not path.exists(), bad.stderr)
        bad = invoke(minimal + ["--device", "-1", "--out", str(path)])
        require(bad.returncode == 2 and not path.exists(), bad.stderr)
        print("device: PASS")
    for name, common in (("gset", base(GSET)),
                         ("dense", ["--dense", "300", "--instance-seed", "1", "--algo", "dsb",
                                    "--replicas", "33", "--steps", "100", "--dt", "0.5",
                                    "--warmup", "1", "--target", "0"])):
        common = [*common]
        common[common.index("--warmup") + 1] = "1"
        results = []
        for k in (1, 8):
            rows, per, proc = run(f"{name}_lt{k}", common, "g2",
                                  ["--lt-candidates", str(k), "--no-telemetry"])
            reports = [line for line in proc.stderr.splitlines()
                       if line.startswith("sbmc_run: g2 call=")]
            require(len(reports) == 3, f"{name}: expected 3 reports, got {reports}")
            for i, line in enumerate(reports, 1):
                match = re.fullmatch(r"sbmc_run: g2 call=(\d+) replicas=(\d+) candidates=(\d+) "
                                     r"chosen=(\d+) tuning_ms=(\d+\.\d{3}) algorithm=(.+)", line)
                require(match is not None, line)
                call, r, count, chosen = map(int, match.groups()[:4])
                require(call == i and r == 33 and 1 <= count <= k and 0 <= chosen < count, line)
            results.append((rows, per))
        compare(results[0][0], results[1][0],
                [c for c in RESULTS_COLUMNS_2 if c not in (*TIMES, "timestamp")])
        compare(results[0][1], results[1][1], [c for c in REPLICA_COLUMNS if c != "timestamp"])
        if args.strict_fp == "1":
            g1, gp, _ = run(f"{name}_g1_lt", common, "g1", ["--no-telemetry"])
            compare(results[1][0], g1, EQUAL_FIELDS)
            compare(results[1][1], gp,
                    [c for c in REPLICA_COLUMNS if c not in ("timestamp", "variant")])
        print(f"{name} lt-candidates: PASS")
    for variant in ("g1", "g2", "g4"):
        for name, common in (("gset", base(GSET)),
                             ("dense", ["--dense", "300", "--instance-seed", "1", "--algo", "dsb",
                                        "--replicas", "33", "--steps", "100", "--dt", "0.5",
                                        "--warmup", "0", "--target", "0"])):
            opts = ["--threads", "4", "--no-telemetry", "--gpu-check"]
            host, hp, _ = run(f"{variant}_{name}_host", common, variant, opts + ["host"])
            device, dp, _ = run(f"{variant}_{name}_device", common, variant, opts + ["device"])
            compare(host, device, [c for c in RESULTS_COLUMNS_2
                                   if c not in (*TIMES, "timestamp", "threads")])
            compare(hp, dp, [c for c in REPLICA_COLUMNS if c != "timestamp"])
            require(all(x["threads"] == "4" for x in host), "host team")
            require(all(1 <= int(x["threads"]) <= 3 for x in device), "device team")
            print(f"{variant} {name} check modes: PASS")
    g4_checks(run, invoke, base, work)
    print("RUN_GPU_VERDICT: PASS")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sbmc-run", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--strict-fp", choices=["0", "1"], required=True)
    try:
        sys.exit(main(parser.parse_args()))
    except (AssertionError, OSError, ValueError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        print("RUN_GPU_VERDICT: FAIL")
        sys.exit(1)
