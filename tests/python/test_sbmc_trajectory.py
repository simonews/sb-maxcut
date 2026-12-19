#!/usr/bin/env python3
"""Checks of apps/sbmc_trajectory.cpp (F21-C3), with sbmc_trajectory and sbmc_trace of the build:

1. on the same parameters (C0, dSB and bSB, a graph of tests/data and a small dense instance, with
   --first-replica), the positions and momenta of traj.csv are equal bit for bit to the trace of
   sbmc_trace (x0 and y = 0 at step 0), the cuts of cut.csv equal the cuts recomputed here from
   the dense J of the trace and the signs of its states, and best_cut, best_step and final_cut of
   the trace agree with cut.csv under the rule of sbmc/sb_sequential.hpp;
2. on a graph with n <= 32, --spins n, --every 1 and every replica in traj: cut.csv equals the cut
   recomputed from the signs of traj.csv;
3. C1 with 1 and 4 threads gives identical files and the same line on stdout;
4. the line on stdout (check=PASS, dt, c0, a0, W, best_cut), the steps of traj with --every, the
   spins floor(k n / K), hist.csv (B bins of [-1, 1], n positions per step);
5. exit status 1 for a trace above 2^31 bytes ("trace too large") and 2 for invalid options.

Usage: test_sbmc_trajectory.py --tool SBMC_TRAJECTORY --trace-tool SBMC_TRACE --data DIR
                               --gset DIR --workdir DIR
Exit status: 0 passed, 1 failed, 77 when NumPy cannot be imported. The last line is
"TRAJECTORY_VERDICT: PASS|FAIL|SKIP".
"""

from __future__ import annotations

import argparse
import csv
import platform
import shutil
import struct
import subprocess
import sys
from pathlib import Path

EXIT_PASS, EXIT_FAIL, EXIT_SKIP = 0, 1, 77
HEADER = struct.Struct("<8sqiiiiifffQqq")  # the 72 bytes of the header of sbmc_trace


class Report:
    def __init__(self) -> None:
        self.failures = 0

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        print(f"TRAJECTORY {name}: {'PASS' if ok else 'FAIL'}" + (f" ({detail})" if detail else ""))
        if not ok:
            self.failures += 1


def read_trace(path: Path, np) -> dict:
    data = path.read_bytes()
    (magic, n, replicas, steps, record, algorithm, eval_every, dt, a0, c0, seed, first_replica,
     total_weight) = HEADER.unpack_from(data, 0)
    assert magic == b"SBMCTRC1"
    offset = HEADER.size

    def take(dtype: str, count: int, shape=None):
        nonlocal offset
        array = np.frombuffer(data, dtype=dtype, count=count, offset=offset)
        offset += array.nbytes
        return array.reshape(shape) if shape is not None else array

    fields = dict(n=n, replicas=replicas, steps=steps, record=record, algorithm=algorithm,
                  eval_every=eval_every, c0=c0, total_weight=total_weight)
    fields["p"] = take("<f4", steps)
    fields["j"] = take("<i1", n * n, (n, n)).astype(np.int64)
    fields["x0"] = take("<f4", replicas * n, (replicas, n))
    fields["trace_x"] = take("<f4", record * replicas * n, (record, replicas, n))
    fields["trace_y"] = take("<f4", record * replicas * n, (record, replicas, n))
    fields["best_energy"] = take("<i8", replicas)
    fields["best_cut"] = take("<i8", replicas)
    fields["best_step"] = take("<i4", replicas)
    fields["final_cut"] = take("<i8", replicas)
    return fields


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def cut_of(j, signs, np) -> int:
    """C = sum_{i<j} w_ij [s_i != s_j], w = -J, from the dense J."""
    different = signs[:, None] != signs[None, :]
    return int(-(np.triu(j, 1) * different).sum())


def rudy_dense(path: Path, np):
    lines = path.read_text(encoding="utf-8").split()
    n, m = int(lines[0]), int(lines[1])
    j = np.zeros((n, n), dtype=np.int64)
    for k in range(m):
        u, v, w = (int(x) for x in lines[2 + 3 * k: 5 + 3 * k])
        j[u - 1, v - 1] = j[v - 1, u - 1] = -w
    return j


def main() -> int:
    parser = argparse.ArgumentParser(description="Checks of sbmc_trajectory.")
    parser.add_argument("--tool", required=True)
    parser.add_argument("--trace-tool", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--gset", required=True)
    parser.add_argument("--workdir", required=True)
    args = parser.parse_args()
    print(f"python: {platform.python_version()} ({sys.executable})")
    try:
        import numpy as np
    except ImportError as error:
        print(f"missing: {error} (run scripts/setup_python.sh, then configure again)")
        print("TRAJECTORY_VERDICT: SKIP")
        return EXIT_SKIP
    work = Path(args.workdir).resolve()
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    data = Path(args.data).resolve()
    report = Report()

    def tool(*options: str) -> subprocess.CompletedProcess:
        return subprocess.run([args.tool, *options], capture_output=True, text=True,
                              check=False, timeout=600)

    def fields(line: str) -> dict[str, str]:
        return dict(item.split("=", 1) for item in line.split()[1:] if "=" in item)

    # 1. Against sbmc_trace (C0).
    torus = data / "torus_4x6_pm1.rudy"
    cases = [
        ("dsb_torus", ["--instance", str(torus)], ["--rudy", str(torus)], "dsb", []),
        ("bsb_torus", ["--instance", str(torus)], ["--rudy", str(torus)], "bsb",
         ["--eval-every", "4"]),
        ("dsb_dense", ["--dense", "20", "--instance-seed", "3"],
         ["--dense", "20", "--instance-seed", "3"], "dsb", []),
        ("bsb_dense", ["--dense", "20", "--instance-seed", "3"],
         ["--dense", "20", "--instance-seed", "3"], "bsb", ["--eval-every", "0"]),
    ]
    steps, replicas = 30, 3
    common = ["--replicas", str(replicas), "--steps", str(steps), "--dt", "0.5", "--a0", "1",
              "--c0", "auto", "--seed", "7", "--first-replica", "2"]
    for name, mine, theirs, algo, extra in cases:
        trace = work / f"{name}.trc"
        made = subprocess.run([args.trace_tool, *theirs, "--algorithm", algo, *common,
                               "--record", str(steps), *extra, "--out", str(trace)],
                              capture_output=True, text=True, check=False, timeout=600)
        n = 24 if "torus" in name else 20
        result = tool(*mine, "--algo", algo, *common, *extra, "--spins", str(n),
                      "--traj-replicas", str(replicas), "--hist-bins", "8",
                      "--out", str(work / name))
        if made.returncode != 0 or result.returncode != 0:
            report.check(f"{name}: both tools succeed", False,
                         f"{made.stderr.strip()} {result.stderr.strip()}")
            continue
        t = read_trace(trace, np)
        traj = read_csv(work / f"{name}_traj.csv")
        x = np.zeros((steps + 1, replicas, n), dtype=np.float32)
        y = np.zeros((steps + 1, replicas, n), dtype=np.float32)
        for row in traj:
            m, r, i = int(row["step"]), int(row["replica"]), int(row["spin"])
            x[m, r, i] = np.float32(row["x"])
            y[m, r, i] = np.float32(row["y"])
        bits_equal = (len(traj) == (steps + 1) * replicas * n
                      and np.array_equal(x[0].view(np.uint32), t["x0"].view(np.uint32))
                      and not y[0].any()
                      and np.array_equal(x[1:].view(np.uint32), t["trace_x"].view(np.uint32))
                      and np.array_equal(y[1:].view(np.uint32), t["trace_y"].view(np.uint32)))
        report.check(f"{name}: x and y of traj.csv equal to the trace of sbmc_trace bit for bit",
                     bits_equal, f"{len(traj)} rows")
        states = np.concatenate([t["x0"][None], t["trace_x"]])
        cuts = read_csv(work / f"{name}_cut.csv")
        mine_cuts = {(int(c["step"]), int(c["replica"])): int(c["cut"]) for c in cuts}
        expected = {(m, r): cut_of(t["j"], np.where(states[m, r] < 0, -1, 1), np)
                    for m in range(steps + 1) for r in range(replicas)}
        evaluated = [m for m in range(steps + 1) if algo == "dsb" or m == steps
                     or (t["eval_every"] > 0 and m % t["eval_every"] == 0)]
        rule = all(
            max(expected[(m, r)] for m in evaluated) == t["best_cut"][r]
            and min(m for m in evaluated if expected[(m, r)] == t["best_cut"][r])
            == t["best_step"][r] and expected[(steps, r)] == t["final_cut"][r]
            for r in range(replicas))
        line = fields(result.stdout.strip())
        report.check(f"{name}: cut.csv equal to the cuts of the trace, best and final cuts of the "
                     "rule, the line on stdout",
                     mine_cuts == expected and rule and line.get("check") == "PASS"
                     and line.get("W") == str(t["total_weight"])
                     and np.float32(line.get("c0", "nan")) == np.float32(t["c0"])
                     and line.get("dt") == "0.5" and line.get("a0") == "1"
                     and line.get("best_cut") == str(int(t["best_cut"].max()))
                     and line.get("steps") == str(steps) and line.get("algo") == algo,
                     result.stdout.strip())
        hist = read_csv(work / f"{name}_hist.csv")
        per_step = {}
        for row in hist:
            per_step.setdefault(int(row["step"]), []).append(row)
        bins_ok = all(len(rows) == 8 and sum(int(r["count"]) for r in rows) == n
                      and float(rows[0]["lo"]) == -1.0 and float(rows[-1]["hi"]) == 1.0
                      for rows in per_step.values())
        counts0 = np.histogram(states[0, 0], bins=8, range=(-1.0, 1.0))[0]
        report.check(f"{name}: hist.csv with 8 bins of [-1, 1] and n positions per step",
                     bins_ok and sorted(per_step) == list(range(steps + 1))
                     and [int(r["count"]) for r in per_step[0]] == counts0.tolist(),
                     f"{len(hist)} rows")

    # 2. Cut recomputed from the signs of traj (n <= 32, every spin and replica).
    four = data / "sparse_24_unit.rudy"
    j = rudy_dense(four, np)
    n = j.shape[0]
    result = tool("--instance", str(four), "--algo", "dsb", "--replicas", "5", "--steps", "40",
                  "--dt", "auto", "--c0", "lambda", "--seed", "11", "--spins", str(n),
                  "--traj-replicas", "5", "--every", "1", "--out", str(work / "signs"))
    ok = result.returncode == 0
    if ok:
        traj = read_csv(work / "signs_traj.csv")
        signs = {}
        for row in traj:
            signs.setdefault((int(row["step"]), int(row["replica"])), np.zeros(n, dtype=np.int64))
            signs[(int(row["step"]), int(row["replica"]))][int(row["spin"])] = \
                -1 if float(row["x"]) < 0 else 1
        cuts = {(int(c["step"]), int(c["replica"])): int(c["cut"])
                for c in read_csv(work / "signs_cut.csv")}
        ok = len(signs) == 41 * 5 and all(cut_of(j, s, np) == cuts[k] for k, s in signs.items())
    report.check("n <= 32, --spins n, --every 1: cut.csv equal to the cut of the signs of traj",
                 ok, result.stderr.strip()[:200])

    # 3. C1 with 1 and 4 threads.
    outputs = []
    for threads in ("1", "4"):
        result = tool("--instance", str(torus), "--algo", "bsb", "--variant", "c1", "--threads",
                      threads, "--replicas", "40", "--steps", "25", "--dt", "0.25",
                      "--c0", "auto", "--eval-every", "5", "--seed", "3", "--every", "4",
                      "--hist-bins", "10", "--out", str(work / f"c1_t{threads}"))
        files = [(work / f"c1_t{threads}_{kind}.csv").read_bytes()
                 if (work / f"c1_t{threads}_{kind}.csv").exists() else b""
                 for kind in ("traj", "cut", "hist")]
        outputs.append((result.returncode, result.stdout, files))
    report.check("C1 with 1 and 4 threads: identical files and line, check=PASS",
                 outputs[0] == outputs[1] and outputs[0][0] == 0 and all(outputs[0][2])
                 and "check=PASS" in outputs[0][1], outputs[0][1].strip())

    # 4. Steps of traj with --every, the spins floor(k n / K), defaults.
    g11 = Path(args.gset).resolve() / "G11"
    result = tool("--instance", str(g11), "--algo", "dsb", "--variant", "c1", "--replicas", "6",
                  "--steps", "30", "--dt", "auto", "--dt-factor", "0.5", "--c0", "auto",
                  "--seed", "1", "--every", "7", "--out", str(work / "g11"))
    ok = result.returncode == 0
    if ok:
        traj = read_csv(work / "g11_traj.csv")
        steps_seen = sorted({int(r["step"]) for r in traj})
        spins = sorted({int(r["spin"]) for r in traj})
        replicas_seen = sorted({int(r["replica"]) for r in traj})
        ok = (steps_seen == [0, 7, 14, 21, 28, 30] and spins == [k * 800 // 16 for k in range(16)]
              and replicas_seen == [0, 1, 2, 3] and not (work / "g11_hist.csv").exists()
              and len(read_csv(work / "g11_cut.csv")) == 31 * 6)
    report.check("G11: steps 0, E, 2E, ... and M, spins floor(k n / 16), replicas min(R, 4), no "
                 "hist by default", ok, result.stdout.strip() or result.stderr.strip()[:200])

    # 5. Errors.
    result = tool("--dense", "2000", "--instance-seed", "1", "--algo", "dsb", "--replicas",
                  "1000", "--steps", "200", "--dt", "0.5", "--seed", "1", "--out",
                  str(work / "big"))
    report.check("a trace of 8 M R n > 2^31 bytes: exit 1, trace too large, no file",
                 result.returncode == 1 and "trace too large" in result.stderr
                 and not (work / "big_traj.csv").exists(), result.stderr.strip()[:200])
    base = ["--instance", str(torus), "--algo", "dsb", "--replicas", "2", "--steps", "5",
            "--dt", "0.5", "--seed", "1", "--out", str(work / "bad")]
    bad = {
        "--algo sa": [*base[:2], "--algo", "sa", *base[4:]],
        "no --seed": [x for k, x in enumerate(base) if k not in (10, 11)],
        "--threads with c0": [*base, "--threads", "2"],
        "--dt-factor without --dt auto": [*base, "--dt-factor", "2"],
        "--spins above n": [*base, "--spins", "25"],
        "--traj-replicas above R": [*base, "--traj-replicas", "3"],
        "--every 0": [*base, "--every", "0"],
        "--c0 0": [*base, "--c0", "0"],
        "no instance": base[2:],
        "unknown option": [*base, "--colour", "red"],
    }
    codes = {name: tool(*options).returncode for name, options in bad.items()}
    report.check("invalid options: exit 2", all(c == 2 for c in codes.values()), f"{codes}")

    verdict = "PASS" if report.failures == 0 else "FAIL"
    print(f"TRAJECTORY_VERDICT: {verdict}")
    return EXIT_PASS if report.failures == 0 else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
