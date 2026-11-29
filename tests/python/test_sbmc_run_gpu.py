#!/usr/bin/env python3
"""F09-R2: integration tests of sbmc_run G1; exit 77 without a usable device."""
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


def check_times(row):
    prep, run, check, solve, step = (float(row[c]) for c in (
        "t_prep_ms", "t_run_ms", "t_check_ms", "t_solve_ms", "t_step_us"))
    require(all(math.isfinite(t) and t >= 0 for t in (prep, run, check, solve, step)), "times")
    require(prep + run + check <= solve + 0.002, "sum of phases exceeds solver time")
    steps = int(row["steps"])
    require(abs(step - run * 1000 / steps) <= 0.0005 + 0.0005 * 1000 / steps,
            "step time does not match run time")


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

    for name, instance in (("four", FOUR), ("gset", GSET)):
        common = base(instance)
        rows, per, _ = run(name, common, "g1", ["--threads", "34", "--no-telemetry"])
        for row in rows:
            require(all(row[c] for c in METADATA), f"{name}: missing GPU metadata")
            require(not any(row[c] for c in TELEMETRY), f"{name}: unexpected telemetry")
            require(row["threads"] == "33", f"{name}: expected min(34, 33) threads")
            require(re.fullmatch(r"\d+\.\d+", row["driver"]) is not None, "driver format")
            require(re.fullmatch(r"\d+\.\d+", row["cuda"]) is not None, "cuda format")
            require(re.fullmatch(r"\d+\.\d+\.\d+", row["cublas"]) is not None, "cuBLAS format")
        compare(rows[:1], rows[1:], METADATA)
        if args.strict_fp == "1":
            strict_compare(name, common, rows, per)
        print(f"{name}: PASS")

    if args.strict_fp == "1":
        common = base(GSET, dt="auto") + ["--c0", "lambda"]
        rows, per, _ = run("auto", common, "g1", ["--no-telemetry"])
        strict_compare("auto", common, rows, per)
        print("auto/lambda: PASS")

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

    a, ap, _ = run("threads0", base(GSET), "g1", ["--threads", "0", "--no-telemetry"])
    b, bp, _ = run("threads2", base(GSET), "g1", ["--threads", "2", "--no-telemetry"])
    require(all(x["threads"] == "4" for x in a) and all(x["threads"] == "2" for x in b),
            "check_threads teams")
    compare(a, b, [c for c in RESULTS_COLUMNS_2 if c not in (*TIMES, "threads", "timestamp")])
    compare(ap, bp, [c for c in REPLICA_COLUMNS if c != "timestamp"])
    print("threads: PASS")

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
