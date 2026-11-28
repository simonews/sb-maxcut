#!/usr/bin/env python3
"""sbmc_bench (apps/sbmc_bench.cpp): command line, output file and the rows of all --quick.

Run by CTest as:
  <python> -I -B test_sbmc_bench.py --tool <sbmc_bench> --workdir <build>/tests/bench
Checks, as in F08-C2, section 5.5:
1. exit status 2, an empty stdout and a message on stderr that starts with "sbmc_bench: " for
   the errors of the command line: no benchmark, an unknown one, --min-reps 0, --warmup-ms -1,
   --min-time-ms x, --round 0, --device -1, --device 010x, notes with a line break, an unknown
   option;
2. --out on a file with another header, and on a file whose last line is partial: exit status 1,
   the file byte for byte unchanged (no GPU needed: the file is checked first);
3. without a GPU (exit status 77) the test stops here and exits with 77;
4. all --quick --round 2 --notes "test, with a comma": exit status 0; the file starts with the
   exact header of micro schema 1; at least one row per kernel; every check PASS; schema_version
   1, round 2, the notes; reps >= 5; t_median_ms > 0 and t_q1_ms <= t_median_ms <= t_q3_ms;
   gbps > 0 where bytes are given, gops > 0 for the compute kernels; sm_clock_kernel_mhz between
   100 and 4000 for the kernels that measure it, present for the compute kernels and for the
   arrays of 64 MiB (blocks shorter than 20 us are not used, so the smallest bandwidth points may
   have none), and empty for cudaMemcpy and the launches; sizes of at most 64 MiB; the last line
   of stdout "BENCH_DONE ... fail=0";
5. launch --quick --no-telemetry appended to the same file: the header once, the telemetry
   columns empty in the new rows.
The test writes only in --workdir, a folder of the build tree (created when missing).

Standard library only. Exit status: 0 passed, 1 failed, 77 without a GPU or without the tool.
The last line is "BENCH_VERDICT: PASS", "BENCH_VERDICT: FAIL" or "BENCH_VERDICT: SKIP".
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_SKIP = 77
PREFIX = "sbmc_bench: "
COLUMNS = [
    "schema_version", "timestamp", "git_hash", "dirty", "host", "os", "gpu", "cc", "sm_count",
    "driver", "cuda_runtime", "cublas", "compiler", "round", "bench", "kernel", "size_bytes",
    "bytes", "ops", "reps", "t_median_ms", "t_q1_ms", "t_q3_ms", "gbps", "gops",
    "sm_clock_kernel_mhz", "ops_per_clk_sm", "sm_clock_avg_mhz", "sm_clock_min_mhz",
    "temp_max_c", "power_avg_w", "pstates", "clock_event_reasons", "samples", "check", "notes",
]
TELEMETRY = ["sm_clock_avg_mhz", "sm_clock_min_mhz", "temp_max_c", "power_avg_w", "pstates",
             "clock_event_reasons", "samples"]
KERNELS = {
    "bandwidth": ["read", "write", "copy", "memcpy_d2d"],
    "pcie": ["h2d_pinned", "h2d_pageable", "d2h_pinned", "d2h_pageable"],
    "compute": ["ffma", "dp4a", "popc", "imma", "hmma"],
    "launch": ["launch_latency", "launch_batch_10000"],
}
CLOCKED = {"read", "write", "copy", "ffma", "dp4a", "popc", "imma", "hmma"}
NOTES = "test, with a comma"
MAX_QUICK_BYTES = 64 << 20


class Report:
    """One line per check, and the count of failures."""

    def __init__(self) -> None:
        self.failures = 0

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        suffix = f" ({detail})" if detail else ""
        print(f"BENCH {name}: {'PASS' if ok else 'FAIL'}{suffix}")
        if not ok:
            self.failures += 1


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Checks of sbmc_bench.")
    parser.add_argument("--tool", required=True, help="path of the sbmc_bench executable")
    parser.add_argument("--workdir", required=True, help="folder for the files of the test")
    return parser.parse_args()


def run(tool: Path, *args: str, timeout: float = 900.0) -> subprocess.CompletedProcess:
    return subprocess.run([str(tool), *args], capture_output=True, text=True, timeout=timeout,
                          check=False)


def check_usage_errors(report: Report, tool: Path) -> None:
    cases = {
        "no benchmark": [],
        "unknown benchmark": ["nope"],
        "--min-reps 0": ["all", "--min-reps", "0"],
        "--warmup-ms -1": ["all", "--warmup-ms", "-1"],
        "--min-time-ms x": ["all", "--min-time-ms", "x"],
        "--round 0": ["all", "--round", "0"],
        "--device -1": ["all", "--device", "-1"],
        "--device 010x": ["all", "--device", "010x"],
        "notes with a line break": ["all", "--notes", "a\nb"],
        "unknown option": ["all", "--foo"],
    }
    for name, args in cases.items():
        result = run(tool, *args)
        ok = (result.returncode == 2 and result.stdout == ""
              and result.stderr.startswith(PREFIX))
        report.check(f"usage {name}", ok,
                     f"exit {result.returncode}, stderr {result.stderr.strip()[:80]!r}")


def check_protected_files(report: Report, tool: Path, workdir: Path) -> None:
    other = workdir / "other_header.csv"
    other.write_bytes(b"a,b\n1,2\n")
    partial = workdir / "partial_line.csv"
    partial.write_bytes((",".join(COLUMNS) + "\n1,2").encode())
    for name, path in (("another header", other), ("partial last line", partial)):
        before = path.read_bytes()
        result = run(tool, "all", "--quick", "--out", str(path))
        ok = (result.returncode == 1 and path.read_bytes() == before
              and result.stderr.startswith(PREFIX))
        report.check(f"file {name}", ok,
                     f"exit {result.returncode}, stderr {result.stderr.strip()[:100]!r}")


def positive(value: str) -> bool:
    try:
        return float(value) > 0.0
    except ValueError:
        return False


def check_rows(report: Report, rows: list[dict[str, str]]) -> None:
    by_kernel: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_kernel.setdefault(row["kernel"], []).append(row)
    for bench, kernels in KERNELS.items():
        for kernel in kernels:
            found = [row for row in by_kernel.get(kernel, []) if row["bench"] == bench]
            report.check(f"rows {bench} {kernel}", len(found) >= 1, f"{len(found)} rows")
    problems: list[str] = []
    for row in rows:
        name = f"{row['kernel']}@{row['size_bytes'] or '-'}"
        if row["check"] != "PASS":
            problems.append(f"{name}: check {row['check']}")
        if row["schema_version"] != "1" or row["round"] != "2" or row["notes"] != NOTES:
            problems.append(f"{name}: schema_version, round or notes")
        if int(row["reps"]) < 5:
            problems.append(f"{name}: reps {row['reps']}")
        median, q1, q3 = (float(row[c]) for c in ("t_median_ms", "t_q1_ms", "t_q3_ms"))
        if not (median > 0.0 and q1 <= median <= q3):
            problems.append(f"{name}: times {q1} {median} {q3}")
        if row["bytes"] and not positive(row["gbps"]):
            problems.append(f"{name}: gbps {row['gbps']!r}")
        if row["bench"] == "compute" and not (positive(row["gops"])
                                              and positive(row["ops_per_clk_sm"])):
            problems.append(f"{name}: gops {row['gops']!r}, ops_per_clk_sm "
                            f"{row['ops_per_clk_sm']!r}")
        mhz = row["sm_clock_kernel_mhz"]
        if row["kernel"] in CLOCKED:
            # Blocks shorter than 20 us are not used: the smallest bandwidth points may have no
            # value, the compute kernels and the largest arrays must have one.
            required = row["bench"] == "compute" or row["size_bytes"] == str(MAX_QUICK_BYTES)
            if (required and not mhz) or (mhz and not 100.0 <= float(mhz) <= 4000.0):
                problems.append(f"{name}: sm_clock_kernel_mhz {mhz!r}")
        elif mhz:
            problems.append(f"{name}: sm_clock_kernel_mhz {mhz!r} for a kernel without a probe")
        if row["size_bytes"] and int(row["size_bytes"]) > MAX_QUICK_BYTES:
            problems.append(f"{name}: size_bytes {row['size_bytes']} with --quick")
    report.check("row values", not problems, "; ".join(problems[:5]) or f"{len(rows)} rows")


def check_measurement(report: Report, tool: Path, workdir: Path) -> None:
    out = workdir / "micro_quick.csv"
    out.unlink(missing_ok=True)
    result = run(tool, "all", "--quick", "--round", "2", "--notes", NOTES, "--out", str(out))
    lines = result.stdout.strip().splitlines()
    report.check("all --quick exit status", result.returncode == 0,
                 f"exit {result.returncode}, stderr {result.stderr.strip()[:200]!r}")
    report.check("all --quick BENCH_DONE", bool(lines) and lines[-1].startswith("BENCH_DONE ")
                 and " fail=0 " in lines[-1] + " ", lines[-1] if lines else "no output")
    if not out.exists():
        report.check("all --quick file", False, "not written")
        return
    text = out.read_text()
    report.check("header", text.split("\n", 1)[0] == ",".join(COLUMNS))
    with out.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    check_rows(report, rows)

    result = run(tool, "launch", "--quick", "--no-telemetry", "--round", "2", "--notes", NOTES,
                 "--out", str(out))
    with out.open(newline="") as handle:
        appended = list(csv.DictReader(handle))
    headers = out.read_text().count(",".join(COLUMNS))
    new_rows = appended[len(rows):]
    ok = (result.returncode == 0 and headers == 1 and len(new_rows) == 2
          and all(row[c] == "" for row in new_rows for c in TELEMETRY))
    report.check("append --no-telemetry", ok,
                 f"exit {result.returncode}, {headers} header(s), {len(new_rows)} new rows")


def main() -> int:
    options = parse_arguments()
    tool = Path(options.tool)
    workdir = Path(options.workdir)
    if not tool.is_file():
        print(f"skip_reason: {tool} not found")
        print("BENCH_VERDICT: SKIP")
        return EXIT_SKIP
    workdir.mkdir(parents=True, exist_ok=True)
    report = Report()
    check_usage_errors(report, tool)
    check_protected_files(report, tool, workdir)
    probe = run(tool, "launch", "--quick", "--no-telemetry", "--min-reps", "1")
    if probe.returncode == EXIT_SKIP:
        print("skip_reason: no CUDA device (sbmc_bench exits with 77)")
        print("BENCH_VERDICT: SKIP" if report.failures == 0 else "BENCH_VERDICT: FAIL")
        return EXIT_SKIP if report.failures == 0 else EXIT_FAIL
    check_measurement(report, tool, workdir)
    print(f"BENCH_VERDICT: {'PASS' if report.failures == 0 else 'FAIL'}")
    return EXIT_PASS if report.failures == 0 else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
