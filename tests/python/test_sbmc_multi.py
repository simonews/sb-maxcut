"""Check the rank-zero CLI, CSV rows and replica numbers of the MPI driver."""

import argparse
import csv
import math
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from sbmc_tts import REPLICA_COLUMNS, RESULTS_COLUMNS_2  # noqa: E402


def read_rows(path, expected):
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source, strict=True)
        assert reader.fieldnames == expected, path
        rows = list(reader)
    assert all(None not in row and None not in row.values() for row in rows), path
    return rows


def invoke(argv):
    return subprocess.run(argv, capture_output=True, text=True, timeout=600,
                          env={k: v for k, v in os.environ.items() if not k.startswith("OMP_")})


def completed(proc):
    assert proc.returncode == 0, (proc.args, proc.returncode, proc.stdout, proc.stderr)


def rejected(proc, status, message):
    assert proc.returncode == status and message in proc.stderr, (
        proc.args, proc.returncode, proc.stdout, proc.stderr)
    assert not re.search(r"^rep \d+:", proc.stdout, re.M)


def check_reports(stderr):
    rows = re.findall(r"^sbmc_multi: m1 call=(\d+) rank=(\d+) size=(\d+) "
                      r"local_rank=(\d+) device=(\d+) gpu=(.+?) replicas=(\d+) "
                      r"first_replica=(\d+) product=(.+?) algorithm=(.*?) tuning_ms=(\S+) "
                      r"t_prep_ms=(\S+) t_run_ms=(\S+) t_check_ms=(\S+)$", stderr, re.M)
    assert len(rows) == 6, stderr
    for i, row in enumerate(rows):
        call, rank, size, local, device = map(int, row[:5])
        r, first = map(int, row[6:8])
        assert (call, rank, size, local) == (i // 2 + 1, i % 2, 2, i % 2), row
        assert device >= 0 and row[5] and row[8], row
        base = 33 if call == 3 else 0
        assert (r, first) == ((17, base) if rank == 0 else (16, base + 17)), row
        assert all(math.isfinite(float(x)) and float(x) >= 0 for x in row[10:]), row


def test(args):
    out = args.workdir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    mpi = [str(args.mpiexec), args.np_flag, "2", *shlex.split(args.preflags),
           str(args.multi.resolve()), *shlex.split(args.postflags)]
    run = [str(args.run.resolve())]
    common = ["--instance", str(args.gset.resolve()), "--algo", "dsb", "--variant", "g2",
              "--steps", "100", "--dt", "0.5", "--seed", "7", "--threads", "2"]
    probe = invoke(run + common + ["--replicas", "1", "--no-telemetry"])
    if probe.returncode == 1 and "no CUDA device" in probe.stderr:
        print("SBMC_MULTI_VERDICT: SKIP (no CUDA device)")
        return 77
    completed(probe)
    for name in ("m2.csv", "m2_replicas.csv",
                 "multi.csv", "multi_replicas.csv", "run.csv", "run_replicas.csv"):
        (out / name).unlink(missing_ok=True)
    batch = common + ["--replicas", "33", "--reps", "2", "--warmup", "1", "--target", "0"]
    m1 = mpi + ["--mode", "m1"]
    result = invoke(m1 + batch + ["--out", str(out / "multi.csv"),
                                  "--replica-out", str(out / "multi_replicas.csv")])
    completed(result)
    assert re.findall(r"^rep (\d+): .* ranks 2 t_comm_ms ", result.stdout, re.M) == ["0", "1"]
    check_reports(result.stderr)
    completed(invoke(run + batch + ["--no-telemetry", "--out", str(out / "run.csv"),
                                    "--replica-out", str(out / "run_replicas.csv")]))
    rows = read_rows(out / "multi.csv", RESULTS_COLUMNS_2)
    assert len(rows) == 2, rows
    for k, row in enumerate(rows):
        assert (row["schema_version"], row["variant"], row["ranks"]) == ("2", "m1-g2", "2")
        assert int(row["rep"]) == k and int(row["first_replica"]) == k * 33
        assert math.isfinite(float(row["t_comm_ms"])) and float(row["t_comm_ms"]) >= 0
        assert all(row[field] == "" for field in ("sm_clock_avg_mhz", "temp_max_c", "power_avg_w"))
    replicas = read_rows(out / "multi_replicas.csv", REPLICA_COLUMNS)
    single = read_rows(out / "run_replicas.csv", REPLICA_COLUMNS)
    assert len(replicas) == len(single) == 66
    assert [int(r["replica"]) for r in replicas] == list(range(66))
    for a, b in zip(replicas, single):
        assert a["variant"] == "m1-g2"
        for key in ("rep", "replica", "best_cut", "best_step", "final_cut"):
            assert a[key] == b[key], (key, a, b)

    m2 = mpi + ["--mode", "m2"]
    result = invoke(m2 + ["--exchange", "mpi"] + batch + ["--out", str(out / "m2.csv"),
                                                          "--replica-out",
                                                          str(out / "m2_replicas.csv")])
    completed(result)
    rows = read_rows(out / "m2.csv", RESULTS_COLUMNS_2)
    assert len(rows) == 2, rows
    reports = re.findall(r"^sbmc_multi: m2 call=(\d+) rank=(\d+) size=2 .* replicas=33 "
                         r"first_replica=(\d+) product=lt_int8_blocks .* exchange=mpi "
                         r"rows=(\d+) comm_ms=(\S+) panels=1 panel_rows=512$", result.stderr, re.M)
    assert len(reports) == 6, result.stderr
    for i, (call, rank, first, count, ms) in enumerate(reports):
        assert (int(call), int(rank), int(first)) == (1 + i // 2, i % 2, 33 if i >= 4 else 0)
        assert int(count) == (512 if rank == "0" else 288)
        assert math.isfinite(float(ms)) and float(ms) >= 0
    for k, row in enumerate(rows):
        assert (row["variant"], row["ranks"], row["replicas"]) == ("m2-mpi", "2", "33")
        assert int(row["rep"]) == k and int(row["first_replica"]) == k * 33
        assert float(row["t_comm_ms"]) == max(float(r[-1]) for r in reports[2*k+2:2*k+4])
    replicas = read_rows(out / "m2_replicas.csv", REPLICA_COLUMNS)
    assert len(replicas) == 66
    for a, b in zip(replicas, single):
        assert a["variant"] == "m2-mpi"
        for key in REPLICA_COLUMNS:
            if key not in ("variant", "timestamp"):
                assert a[key] == b[key], (key, a, b)
    m3 = mpi + ["--mode", "m3", "--exchange", "mpi"]
    for c, bits, opts in ((1, 0, []), (3, 0, ["--replica-blocks", "003"]),
                          (3, 1, ["--replica-blocks", "3", "--sign-bits"])):
        variant = f"m3-mpi-c{c}" + ("-bits" if bits else "")
        csv_path = out / f"{variant}.csv"
        rep_path = out / f"{variant}_replicas.csv"
        for path in (csv_path, rep_path):
            path.unlink(missing_ok=True)
        result = invoke(m3 + batch + opts + ["--panel-bytes", "0", "--out", str(csv_path),
                                             "--replica-out", str(rep_path)])
        completed(result)
        overlap = " comm_overlap=possible" if c > 1 else ""
        reports = re.findall(
            r"^sbmc_multi: m3 call=(\d+) rank=(\d+) size=2 .* replicas=33 "
            r"first_replica=(\d+) product=lt_int8_blocks .* t_check_ms=\S+"
            rf"{overlap} exchange=mpi rows=(\d+) comm_ms=(\S+) panels=1 panel_rows=512 "
            rf"replica_blocks={c} sign_bits={bits}$", result.stderr, re.M)
        assert len(reports) == 6, result.stderr
        for i, (call, rank, first, count, ms) in enumerate(reports):
            assert (int(call), int(rank), int(first)) == (1 + i // 2, i % 2, 33 if i >= 4 else 0)
            assert int(count) == (512 if rank == "0" else 288)
            assert math.isfinite(float(ms)) and float(ms) >= 0
        rows = read_rows(csv_path, RESULTS_COLUMNS_2)
        assert len(rows) == 2
        for k, row in enumerate(rows):
            assert (row["variant"], row["ranks"], row["replicas"]) == (variant, "2", "33")
            assert float(row["t_comm_ms"]) == max(float(r[-1]) for r in reports[2*k+2:2*k+4])
        rows = read_rows(rep_path, REPLICA_COLUMNS)
        assert len(rows) == len(single)
        for a, b in zip(rows, single):
            assert a["variant"] == variant
            for key in REPLICA_COLUMNS:
                if key not in ("variant", "timestamp"):
                    assert a[key] == b[key], (key, a, b)

    for cmd in (m1, m2):
        rejected(invoke(cmd + batch + ["--replica-blocks", "1"]), 2,
                 "--replica-blocks requires --mode m3")
        rejected(invoke(cmd + batch + ["--sign-bits"]), 2, "--sign-bits requires --mode m3")
    for value in ("0", "-1"):
        rejected(invoke(m3 + batch + ["--replica-blocks", value]), 2,
                 "--replica-blocks must be >= 1")
    rejected(invoke(m3 + batch + ["--replica-blocks", "0x3"]), 2, "not a decimal integer")
    rejected(invoke(m3 + batch + ["--replica-blocks", "2"]), 2,
             "run_m2: replicas = 33 must be a multiple of replica_blocks = 2")
    version = invoke([str(args.multi.resolve()), "--version"])
    completed(version)
    assert re.search(r"\bnccl=(none|\d+\.\d+\.\d+)\b", version.stdout), version.stdout
    if "nccl=none" in version.stdout:
        rejected(invoke(mpi + ["--mode", "m3", "--exchange", "nccl"] + batch), 2,
                 "requires a build with NCCL")
        rejected(invoke(m2 + batch + ["--exchange", "nccl"]), 2, "requires a build with NCCL")
    rejected(invoke(m1 + batch + ["--exchange", "mpi"]), 2, "--exchange requires --mode m2")
    rejected(invoke(m1 + batch + ["--panel-bytes", "0"]), 2, "--panel-bytes requires --mode m2")
    rejected(invoke(m2 + batch + ["--panel-bytes", "-1"]), 2, "--panel-bytes must be >= 0")
    rejected(invoke(m2 + batch + ["--panel-bytes", "0x80"]), 2, "not a decimal integer")
    tail = invoke(m2 + common + ["--exchange", "mpi", "--replicas", "33",
                                 "--panel-bytes", "0393216"])
    completed(tail)
    assert " panels=2 panel_rows=384 rest=" in tail.stderr, tail.stderr
    invalid_variant = batch.copy()
    invalid_variant[invalid_variant.index("--variant") + 1] = "g3"
    rejected(invoke(m1 + invalid_variant), 2, "--variant")
    invalid_variant[invalid_variant.index("--variant") + 1] = "g4"
    rejected(invoke(m3 + invalid_variant), 2, "--mode m3 supports --variant g2 only")
    rejected(invoke(m2 + invalid_variant), 2, "--mode m2 supports --variant g2 only")
    rejected(invoke(m1 + invalid_variant + ["--lt-candidates", "2"]), 2,
             "--lt-candidates requires --variant g2")
    rejected(invoke(m1 + common + ["--replicas", "1"]), 1,
             "run_m1: replica_range: replicas must be at least size")
    print("SBMC_MULTI_VERDICT: PASS")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("multi", "run", "mpiexec", "gset", "workdir"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--np-flag", default="-n")
    parser.add_argument("--preflags", default="--oversubscribe")
    parser.add_argument("--postflags", default="")
    try:
        sys.exit(test(parser.parse_args()))
    except (AssertionError, OSError, ValueError, subprocess.TimeoutExpired) as error:
        print(f"SBMC_MULTI_VERDICT: FAIL ({error})", file=sys.stderr)
        sys.exit(1)
