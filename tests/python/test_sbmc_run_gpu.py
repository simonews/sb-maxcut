#!/usr/bin/env python3
"""F10-R2, F12-R2, F13-R2 and F13-R5: integration tests of sbmc_run G1, G2, G4, G3 and G3c; exit
77 without a device.

G4 (F12-R2) takes every check of G2 (rows, metadata, teams, strict equality with C0 and C1, the
device and check modes) and in every build gives the rows and replica files of G2 (all but
timestamp and variant). In addition: the forced configurations (warp_rows with R <= 32,
tile_small, tile_large) give the rows of the automatic choice but the times, with candidates=1
and chosen = the forced index; product popc_b1 on a dense instance and popc_b2 on G1;
--bit-encoding 2 on a dense instance gives popc_b2 and the same rows; --bit-encoding 1 on G1 is an
error of the solver (exit status 1, no row); one line "sbmc_run: g4 call=" per call, warm-ups
included, in the order of the calls.

G3 and G3c (F13-R2, variants g3 and g3c, run_sb_gpu_tile with tile_fused true and false): a first
call of g3 tells whether the binary has the CUDA Tile kernels. Without them (the t4 presets) g3 and
g3c exit with 1, the message of precondition (h0) on stderr and no row, and every following check
of g3 and g3c is skipped with one line that says why (the same with a device of another compute
capability, precondition (h1)). With them, g3 and g3c take every check of G4 (rows, metadata,
teams, the strict equality with C0 and C1, the device and check modes); g3c gives the rows and
replica files of G2 in every build, g3 only with --strict-fp 1 (D5 of phase 13: the production
build may contract the fused update differently); the forced configurations give the rows of the
automatic choice but the times (g3c in every build, g3 with --strict-fp 1), with candidates=1 and
chosen = the forced index; product tile_fused for g3 and tile_int8 for g3c; one line
"sbmc_run: g3 call=" or "sbmc_run: g3c call=" per call, warm-ups included, in the order of the
calls. F13-R5: the configurations are read from the table of src/gpu/sb_tile.hpp (tile shape and
hints, 11 entries) and every one of them is forced, the grouped order and the hinted variants
included; the automatic choice measures all of them.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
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
SB_TILE_HPP = Path(__file__).resolve().parents[2] / "src" / "gpu" / "sb_tile.hpp"
TILE_PRODUCTS = {"g3": "tile_fused", "g3c": "tile_int8"}
TILE_REPORT = re.compile(r"sbmc_run: (g3|g3c) call=(\d+) replicas=(\d+) product=(\S+) "
                         r"candidates=(\d+) chosen=(\d+) tuning_ms=(\d+\.\d{3}) algorithm=(\S+)")
NO_TILE = ("run_sb_gpu_tile: built without CUDA Tile kernels (sm_89 is not in "
           "CMAKE_CUDA_ARCHITECTURES)")
OTHER_CAPABILITY = "run_sb_gpu_tile: CUDA Tile kernels are built for sm_89 only"


def tile_config_names():
    """The names of kSbTileConfigs (src/gpu/sb_tile.hpp), in the order of the table (F13-R5)."""
    text = SB_TILE_HPP.read_text(encoding="utf-8")
    table = text[text.index("kSbTileConfigs[kSbTileConfigCount] = {"):]
    table = table[:table.index("};")]
    names = tuple(re.findall(r'\{"([^"]+)",', table))
    if len(names) < 3 or len(set(names)) != len(names):
        raise AssertionError(f"tile configurations of {SB_TILE_HPP}: {names}")
    return names


TILE_CONFIGS = tile_config_names()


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


def tile_reports(proc, variant, calls, replicas, forced=None):
    """The lines "sbmc_run: g3 call=" or "g3c call=" of one invocation: one per call, in order."""
    prefix = f"sbmc_run: {variant} call="
    lines = [line for line in proc.stderr.splitlines() if line.startswith(prefix)]
    require(len(lines) == calls, f"expected {calls} {variant} reports, got {lines}")
    for i, line in enumerate(lines, 1):
        match = TILE_REPORT.fullmatch(line)
        require(match is not None and match.group(1) == variant, f"malformed report: {line}")
        call, r, count, chosen = (int(match.group(k)) for k in (2, 3, 5, 6))
        require(call == i and r == replicas and match.group(4) == TILE_PRODUCTS[variant], line)
        require(0 <= chosen < len(TILE_CONFIGS) and match.group(8) == TILE_CONFIGS[chosen], line)
        if forced is None:
            require(count == len(TILE_CONFIGS), line)
        else:
            require(count == 1 and chosen == TILE_CONFIGS.index(forced), line)


def check_times(row):
    prep, run, check, solve, step = (float(row[c]) for c in (
        "t_prep_ms", "t_run_ms", "t_check_ms", "t_solve_ms", "t_step_us"))
    require(all(math.isfinite(t) and t >= 0 for t in (prep, run, check, solve, step)), "times")
    require(prep + run + check <= solve + 0.002, "sum of phases exceeds solver time")
    steps = int(row["steps"])
    require(abs(step - run * 1000 / steps) <= 0.0005 + 0.0005 * 1000 / steps,
            "step time does not match run time")


def g9_checks(run, invoke, base):
    """Check G9 CLI options and report selection on the loaded binary."""
    dense = ["--dense", "257", "--instance-seed", "1", *base(GSET, 9, 20)[2:]]
    opts = ["--no-telemetry", "--device", "0", "--threads", "2", "--gpu-check", "host"]
    ref, per, _ = run("g9_reference", dense, "g4", opts + ["--bit-encoding", "1"])
    names = ("k128_64x32", "k128_128x64", "k256_64x32", "k256_128x64")
    available = 4
    for name in ("auto", *names):
        if name != "auto" and names.index(name) >= available:
            continue
        rows, actual, proc = run(f"g9_{name}", dense, "g9",
                                 opts + ["--bmma-config", name, "--cuda-graph"])
        compare(rows, ref, EQUAL_FIELDS)
        compare(actual, per, REPLICA_EQUAL)
        lines = [line for line in proc.stderr.splitlines() if line.startswith("sbmc_run: g9 call=")]
        require(len(lines) == 2, proc.stderr)
        for i, line in enumerate(lines, 1):
            match = re.fullmatch(rf"sbmc_run: g9 call={i} replicas=9 product=bmma_b1 "
                                 r"candidates=(\d+) chosen=(\d+) tuning_ms=\d+\.\d{3} "
                                 r"algorithm=(\S+)", line)
            require(match is not None, line)
            count, index, tile = match.groups()
            if name == "auto":
                available = int(count)
                require(available in (2, 4), line)
            else:
                require(count == "1" and name == tile, line)
            require(0 <= int(index) < available and names[int(index)] == tile, line)
    bad = invoke(base(GSET, 9, 20) + ["--variant", "g9", "--no-telemetry"])
    require(bad.returncode == 1 and "run_sb_gpu_bmma: the 1-bit encoding" in bad.stderr,
            bad.stderr)
    print("g9 automatic and forced BMMA: PASS")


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


def tile_checks(run, invoke, base, work, strict):
    """F13-R2: the forced configurations of g3 and g3c (all of kSbTileConfigs since F13-R5) and
    their reports on stderr."""
    times = (*TIMES, "timestamp")
    common = base(GSET, 32)
    common[common.index("--warmup") + 1] = "1"
    for variant in ("g3c", "g3"):
        auto, auto_per, proc = run(f"{variant}_config_auto", common, variant, ["--no-telemetry"])
        tile_reports(proc, variant, 3, 32)
        for config in TILE_CONFIGS:
            rows, per, proc = run(f"{variant}_config_{config}", common, variant,
                                  ["--no-telemetry", "--tile-config", config])
            tile_reports(proc, variant, 3, 32, forced=config)
            if variant == "g3c" or strict:
                compare(rows, auto, [c for c in RESULTS_COLUMNS_2 if c not in times])
                compare(per, auto_per, [c for c in REPLICA_COLUMNS if c != "timestamp"])
        print(f"{variant} forced configurations ({len(TILE_CONFIGS)}): PASS")
    # A dense instance: g3c equals g2 in every build, g3 with --strict-fp 1.
    dense = ["--dense", "300", "--instance-seed", "1", "--algo", "dsb", "--replicas", "33",
             "--steps", "100", "--dt", "0.5", "--warmup", "0", "--target", "0"]
    g2, g2_per, _ = run("tile_dense_g2", dense, "g2", ["--no-telemetry"])
    for variant in ("g3c", "g3"):
        rows, per, proc = run(f"{variant}_dense", dense, variant, ["--no-telemetry"])
        tile_reports(proc, variant, 2, 33)
        require(not any(line.startswith("sbmc_run: g4 call=") or line.startswith("sbmc_run: g2 ")
                        for line in proc.stderr.splitlines()), f"{variant}: foreign reports")
        if variant == "g3c" or strict:
            compare(rows, g2, EQUAL_FIELDS)
            compare(per, g2_per, REPLICA_EQUAL)
    print("g3 and g3c dense: PASS")


def tile_probe(invoke, work):
    """Whether g3 and g3c run here: (True, "") or (False, reason) after checking their errors."""
    probe = invoke(["--instance", FOUR, "--algo", "dsb", "--replicas", "1", "--steps", "1",
                    "--dt", "0.5", "--warmup", "0", "--target", "0", "--variant", "g3",
                    "--no-telemetry"])
    if probe.returncode == 0:
        return True, ""
    reason = NO_TILE if NO_TILE in probe.stderr else (
        OTHER_CAPABILITY if OTHER_CAPABILITY in probe.stderr else "")
    require(probe.returncode == 1 and reason, f"g3 probe: exit {probe.returncode}: {probe.stderr}")
    for variant in ("g3", "g3c"):
        path = work / f"{variant}_no_tile.csv"
        path.unlink(missing_ok=True)
        bad = invoke(["--instance", FOUR, "--algo", "dsb", "--replicas", "3", "--steps", "10",
                      "--dt", "0.5", "--warmup", "1", "--target", "0", "--variant", variant,
                      "--no-telemetry", "--out", str(path)])
        require(bad.returncode == 1 and reason in bad.stderr and not path.exists()
                and f"sbmc_run: {variant} call=" not in bad.stderr,
                f"{variant} without the Tile kernels: exit {bad.returncode}: {bad.stderr}")
    print(f"g3 and g3c: exit 1 with '{reason}'")
    return False, reason


def g6_checks(run, invoke, base):
    """Check device zero through the driver, respecting CUDA_VISIBLE_DEVICES."""
    driver = ctypes.CDLL("libcuda.so.1")
    device, major, minor = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    require(driver.cuInit(0) == 0 and driver.cuDeviceGet(ctypes.byref(device), 0) == 0,
            "cannot query CUDA device 0")
    # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR and MINOR.
    for attr, value in ((75, major), (76, minor)):
        require(driver.cuDeviceGetAttribute(ctypes.byref(value), attr, device) == 0,
                "cannot query compute capability")
    common = base(GSET, 33, 20, "0.8")
    common[common.index("dsb")] = "bsb"
    opts = ["--eval-every", "10", "--lt-candidates", "2", "--no-telemetry",
            "--gpu-check", "device", "--threads", "2", "--device", "0"]
    for precision in ("fp32", "fp16", "bf16", "tf32"):
        variant = "g6-" + precision
        if precision in ("tf32", "bf16") and major.value < 8:
            proc = invoke(common + ["--variant", variant] + opts)
            reason = (f"run_sb_gpu_ballistic: {precision} needs compute capability 8.0, "
                      f"device 0 has {major.value}.{minor.value}")
            require(proc.returncode == 1 and reason in proc.stderr, proc.stderr)
            print(f"{variant}: exit 1 with '{reason}'")
            continue
        rows, _, proc = run(variant, common, variant, opts)
        require(all(row["eval_every"] == "10" and row["variant"] == variant for row in rows),
                f"{variant}: invalid evaluation metadata")
        lines = [line for line in proc.stderr.splitlines()
                 if line.startswith(f"sbmc_run: {variant} call=")]
        require(len(lines) == 2, f"{variant}: expected two reports, got {lines}")
        for call, line in enumerate(lines, 1):
            match = re.fullmatch(rf"sbmc_run: {variant} call={call} replicas=33 "
                                 rf"product=lt_{precision} candidates=(\d+) chosen=(\d+) "
                                 r"tuning_ms=\d+\.\d{3} algorithm=id=\d+ tile=\d+ "
                                 r"splitk=\d+ stages=\d+", line)
            require(match is not None, line)
            count, chosen = map(int, match.groups())
            require(0 <= chosen < count <= 2, line)
        print(f"{variant} G1: PASS")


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
    tile, reason = tile_probe(invoke, work)
    if not tile:
        print(f"g3 and g3c checks: SKIP ({reason})")
    gpu_variants = ("g1", "g2", "g4") + (("g3c", "g3") if tile else ())
    strict = args.strict_fp == "1"

    def strict_compare(name, common, rows, per):
        for variant, options in (("c0", []), ("c1", ["--threads", "3"])):
            cpu, cpu_per, _ = run(f"{name}_{variant}", common, variant, options)
            compare(rows, cpu, EQUAL_FIELDS)
            compare(per, cpu_per, [c for c in REPLICA_COLUMNS if c not in ("timestamp", "variant")])

    g2_points = {}
    for variant in gpu_variants:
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
            if variant in TILE_PRODUCTS:
                # g3c: the bits of G2 in every build (same exact field, same update kernels); g3:
                # only in the strict presets (D5 of phase 13).
                tile_reports(proc, variant, 2, 33)
                if variant == "g3c" or strict:
                    compare(rows, g2_points[name][0], EQUAL_FIELDS)
                    compare(per, g2_points[name][1], REPLICA_EQUAL)
            print(f"{variant} {name}: PASS")

        if args.strict_fp == "1":
            common = base(GSET, dt="auto") + ["--c0", "lambda"]
            rows, per, _ = run(f"{variant}_auto", common, variant, ["--no-telemetry"])
            strict_compare(f"{variant}_auto", common, rows, per)
            if variant in ("g2", "g4", "g3", "g3c"):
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

    for variant in gpu_variants:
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
    for layout, instance, warps in (
            ("thread", ["--instance", GSET], 0),
            ("block", ["--dense", "257", "--instance-seed", "1"], 2)):
        common = instance + ["--algo", "sa", "--replicas", "33", "--sweeps", "3",
                             "--beta0", "0.1", "--beta1", "3", "--warmup", "1", "--target", "0"]
        _, reference, _ = run("c2_" + layout, common, "c2", ["--threads", "2"])
        rows, per, proc = run("g8_" + layout, common, "g8",
                              ["--no-telemetry", "--threads", "1", "--sa-warps", "2"])
        require(all(r["threads"] == "1" and r["steps"] == "3" for r in rows), layout)
        require(all(a[c] == b[c] for a, b in zip(reference, per) for c in REPLICA_EQUAL), layout)
        reports = [line for line in proc.stderr.splitlines() if line.startswith("sbmc_run: g8 ")]
        require(len(reports) == 3, proc.stderr)
        bits = 8 if layout == "thread" else 16
        for k, line in enumerate(reports, 1):
            require(re.fullmatch(
                rf"sbmc_run: g8 call={k} replicas=33 layout={layout} warps={warps} "
                rf"acc_bits={bits} table_bytes=[0-9]+ shared_bytes=[0-9]+ device_bytes=[0-9]+",
                line), line)
        print(f"G8 {layout}: PASS")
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
    for variant in gpu_variants:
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
    g9_checks(run, invoke, base)
    dense = ["--dense", "3001", "--instance-seed", "1", *base(GSET, 33, 17)[2:]]
    for name, common, ld in (("G1", base(GSET, 33, 17), 896), ("dense", dense, 3072)):
        ref, _, _ = run(f"o1_ref_{name}", common, "g2", ["--no-telemetry"])
        opts = ["--panel-bytes", "1", "--resident-bytes", "0", "--no-telemetry"]
        rows, _, proc = run(f"o1_{name}", common, "o1", opts)
        compare(rows, ref, ["best_cut", "mean_cut"])
        reports = [line for line in proc.stderr.splitlines()
                   if line.startswith(("sbmc_run: o1 call=", "sbmc_run: stream call="))]
        require(len(reports) == 4, str(reports))
        for call in (1, 2):
            line, detail = reports[2 * call - 2:2 * call]
            match = re.fullmatch(rf"sbmc_run: o1 call={call} replicas=33 product=lt_int8_stream "
                                 r"candidates=([1-8]) chosen=([0-7]) tuning_ms=\d+\.\d{3} "
                                 r"algorithm=id=\S+ tile=\S+ splitk=\S+ stages=\S+", line)
            require(match and int(match[2]) < int(match[1]), line)
            pattern = (rf"sbmc_run: stream call={call} panels={ld // 128} panel_rows=128 "
                       rf"resident_panels=0 buffers=2 pinned_bytes={ld * ld} "
                       r"copy_ms=\d+\.\d{3} panel_ms=\d+\.\d{3}")
            require(re.fullmatch(pattern, detail), detail)

    g6_checks(run, invoke, base)
    for variant in ("g2", "g6-fp16"):
        common = base(GSET, 33, 97)
        opts = ["--no-telemetry"]
        if variant == "g6-fp16":
            common[common.index("dsb")] = "bsb"
            # Separate processes cannot share the G6 algorithm cache.
            opts += ["--eval-every", "0", "--lt-candidates", "1"]
        off, _, normal = run(variant + "_off", common, variant, opts)
        on, _, captured = run(variant + "_on", common, variant, opts + ["--cuda-graph"])
        compare(off, on, ["best_cut", "mean_cut"])
        require("sbmc_run: graph " not in normal.stderr, normal.stderr)
        lines = [line for line in captured.stderr.splitlines() if line.startswith("sbmc_run: ")]
        reports = [line for line in lines if line.startswith("sbmc_run: graph ")]
        require(len(reports) == 2, captured.stderr)
        for k, line in enumerate(reports, 1):
            match = re.fullmatch(rf"sbmc_run: graph call={k} nodes=(\d+) graph_ms=(\d+\.\d+)",
                                 line)
            require(match and int(match[1]) >= 194 and float(match[2]) > 0, line)
            at = lines.index(line)
            require(at > 0 and lines[at - 1].startswith(f"sbmc_run: {variant} call={k} "), line)
        print(f"{variant} G1 graph: PASS")
    diluted = ["--sparse", "1031", "--density", "0.05", "--instance-seed", "7"]
    for name, common in (("G1", base(GSET)), ("diluted", diluted + base(GSET)[2:])):
        ref, _, _ = run(f"g5_ref_{name}", common, "g2", ["--no-telemetry"])
        if strict:
            cpu, _, _ = run(f"g5_cpu_{name}", common, "c0", [])
        for alg in ("auto", "alg2"):
            rows, _, proc = run(f"g5_{name}_{alg}", common, "g5",
                                ["--spmm-alg", alg, "--no-telemetry"])
            compare(rows, ref, ["best_cut"])
            if strict:
                compare(rows, cpu, ["best_cut"])
            reports = [line for line in proc.stderr.splitlines()
                       if line.startswith("sbmc_run: g5 call=")]
            require(len(reports) == 2, str(reports))
            for call, line in enumerate(reports, 1):
                match = re.fullmatch(rf"sbmc_run: g5 call={call} replicas=33 product=spmm_int8 "
                                     r"candidates=([1-3]) chosen=([0-2]) tuning_ms=\d+\.\d{3} "
                                     r"algorithm=ALG([1-3])", line)
                require(match is not None, line)
                count, chosen, number = map(int, match.groups())
                require(chosen + 1 == number and (alg == "auto" or (count, chosen) == (1, 1)),
                        line)
    bad = invoke(["--dense", "32", "--instance-seed", "1", *base(GSET)[2:],
                  "--variant", "g5", "--no-telemetry"])
    require(bad.returncode == 1 and "G5 needs an explicit Graph (use G2)" in bad.stderr,
            bad.stderr)
    wmma_names = re.findall(r'\{"([^"]+)",', SB_TILE_HPP.with_name("sb_wmma.hpp").read_text())
    common = base(GSET, 32)
    common[common.index("--warmup") + 1] = "1"
    reference, replicas, _ = run("wmma_reference", common, "g2", ["--no-telemetry"])
    for variant, product in (("g3b", "wmma_fused"), ("g3bc", "wmma_int8")):
        for config in ("auto", wmma_names[0], wmma_names[5]):
            rows, per, proc = run(f"{variant}_{config}", common, variant,
                                  ["--wmma-config", config, "--no-telemetry"])
            reports = [line for line in proc.stderr.splitlines()
                       if line.startswith(f"sbmc_run: {variant} call=")]
            require(len(reports) == 3, str(reports))
            for call, line in enumerate(reports, 1):
                match = re.fullmatch(rf"sbmc_run: {variant} call={call} replicas=32 "
                                     rf"product={product} candidates=(\d+) chosen=(\d+) "
                                     r"tuning_ms=\d+\.\d{3} algorithm=(\S+)", line)
                require(match is not None, line)
                count, index, shape = match.groups()
                require(wmma_names[int(index)] == shape, line)
                require(int(count) == (len(wmma_names) if config == "auto" else 1), line)
                require(config == "auto" or config == shape, line)
            if variant == "g3bc" or strict:
                compare(rows, reference, EQUAL_FIELDS)
                compare(per, replicas, REPLICA_EQUAL)
    if tile:
        tile_checks(run, invoke, base, work, strict)
    else:
        print(f"g3 and g3c forced configurations: SKIP ({reason})")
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
