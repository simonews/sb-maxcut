#!/usr/bin/env python3
"""sbmc_bench (apps/sbmc_bench.cpp): command line, output files and the rows of all --quick and
of layout --quick.

Run by CTest as:
  <python> -I -B test_sbmc_bench.py --tool <sbmc_bench> --gset <root>/data/gset
      --workdir <build>/tests/bench
Checks, as in F08-C2, section 5.5, and F08-C3, section 5.4 (6, 7 and the layout cases of 1 and
2):
1. exit status 2, an empty stdout and a message on stderr that starts with "sbmc_bench: " for
   the errors of the command line: no benchmark, an unknown one, --min-reps 0, --warmup-ms -1,
   --min-time-ms x, --round 0, --device -1, --device 010x, notes with a line break, an unknown
   option; and of the options of layout: --components with an unknown or an empty component,
   --gset or --components with another benchmark;
2. --out on a file with another header, and on a file whose last line is partial: exit status 1,
   the file byte for byte unchanged (no GPU needed: the file is checked first); also for layout,
   with the header of micro schema 1; layout with a --gset folder without G22: exit status 1;
3. without a GPU (exit status 77) the test stops here and exits with 77;
4. all --quick --round 2 --notes "test, with a comma": exit status 0; the file starts with the
   exact header of micro schema 1; at least one row per kernel; PASS (bmma256 may SKIP);
   schema_version
   1, round 2, the notes; reps >= 5; t_median_ms > 0 and t_q1_ms <= t_median_ms <= t_q3_ms;
   gbps > 0 where bytes are given, gops > 0 for the compute kernels; sm_clock_kernel_mhz between
   100 and 4000 for the kernels that measure it, present for the compute kernels and for the
   arrays of 64 MiB (blocks shorter than 20 us are not used, so the smallest bandwidth points may
   have none), and empty for cudaMemcpy and the launches; sizes of at most 64 MiB; the last line
   of stdout "BENCH_DONE ... fail=0";
5. launch --quick --no-telemetry appended to the same file: the header once, the telemetry
   columns empty in the new rows;
6. layout --quick --round 3 --notes ... --gset <data/gset>: exit status 0; the exact header of
   layout schema 1; 87 rows, one per component, kernel, layout, dimension, R and algorithm of the
   quick grid (dense N 1031, N_pad 1056; G22, n 2000, N_pad 2016, nnz 39980; R 1, 4, 33; the
   updates at both N_pad); no FAIL; UNSUPPORTED only for products, with reps 0 and empty times;
   the PASS rows with reps >= 5, ordered quartiles, gbps > 0 and gops > 0 for the products;
   schema_version 1, round 3, the notes; the last line "BENCH_DONE ... fail=0 unsupported=<k>"
   with k the UNSUPPORTED rows;
7. layout --quick --components update,pack: only those rows (24 + 6).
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
    "compute": ["ffma", "dp4a", "popc", "imma", "hmma", "bmma", "bmma256"],
    "launch": ["launch_latency", "launch_batch_10000"],
}
CLOCKED = {"read", "write", "copy", "ffma", "dp4a", "popc", "imma", "hmma", "bmma", "bmma256"}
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


LAYOUT_COLUMNS = [
    "schema_version", "timestamp", "git_hash", "dirty", "host", "os", "gpu", "cc", "sm_count",
    "driver", "cuda_runtime", "cublas", "cusparse", "compiler", "round", "component", "kernel",
    "layout", "n", "n_pad", "replicas", "instance", "nnz", "algorithm", "bytes", "ops", "reps",
    "t_median_ms", "t_q1_ms", "t_q3_ms", "gbps", "gops", "sm_clock_avg_mhz", "sm_clock_min_mhz",
    "temp_max_c", "power_avg_w", "pstates", "clock_event_reasons", "samples", "check", "notes",
]
QUICK_REPLICAS = ("1", "4", "33")


def layout_quick_keys() -> list[tuple[str, ...]]:
    """(component, kernel, layout, n, n_pad, replicas, instance, nnz) of layout --quick, with the
    algorithm of the SpMM rows (the other algorithms depend on the library)."""
    keys = []
    for r in QUICK_REPLICAS:
        dense = ("1031", "1056", r, "", "")
        keys += [("product", "sgemm", "col", *dense), ("product", "sgemm", "row", *dense),
                 ("product", "lt_int8", "col", *dense), ("product", "lt_int8", "row", *dense),
                 ("product", "gemmex_int8", "row", *dense),
                 ("transpose", "transpose_s8", "row", *dense),
                 ("transpose", "transpose_i32", "row", *dense),
                 ("pack", "pack", "col", *dense), ("pack", "pack", "row", *dense)]
        keys += [("update", k, lay, *dense) for k in ("update_f32", "update_i32")
                 for lay in ("col", "row")]
    for r in QUICK_REPLICAS:
        sparse = ("2000", "2016", r, "G22", "39980")
        keys += [("product", f"{k}#{a}", lay, *sparse) for k in ("spmm_fp32", "spmm_int8")
                 for a in ("ALG1", "ALG2", "ALG3") for lay in ("col", "row")]
        keys += [("update", k, lay, "2000", "2016", r, "", "")
                 for k in ("update_f32", "update_i32") for lay in ("col", "row")]
    return keys


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Checks of sbmc_bench.")
    parser.add_argument("--tool", required=True, help="path of the sbmc_bench executable")
    parser.add_argument("--gset", required=True, help="folder of the G-set (data/gset)")
    parser.add_argument("--workdir", required=True, help="folder for the files of the test")
    return parser.parse_args()


def run(tool: Path, *args: str, timeout: float = 900.0) -> subprocess.CompletedProcess:
    return subprocess.run([str(tool), *args], capture_output=True, text=True, timeout=timeout,
                          check=False)


def check_usage_errors(report: Report, tool: Path) -> None:
    cases = {
        "no benchmark": [],
        "pinned limit": ["pinned", "--max-gib", "0"],
        "all limit": ["all", "--max-gib", "1"],
        "unknown benchmark": ["nope"],
        "--min-reps 0": ["all", "--min-reps", "0"],
        "--warmup-ms -1": ["all", "--warmup-ms", "-1"],
        "--min-time-ms x": ["all", "--min-time-ms", "x"],
        "--round 0": ["all", "--round", "0"],
        "--device -1": ["all", "--device", "-1"],
        "--device 010x": ["all", "--device", "010x"],
        "notes with a line break": ["all", "--notes", "a\nb"],
        "unknown option": ["all", "--foo"],
        "layout --components foo": ["layout", "--components", "product,foo"],
        "layout --components ''": ["layout", "--components", ""],
        "all --gset": ["all", "--gset", "data/gset"],
        "compute --components": ["compute", "--components", "pack"],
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
    micro = workdir / "micro_header.csv"
    micro.write_bytes((",".join(COLUMNS) + "\n").encode())
    before = micro.read_bytes()
    result = run(tool, "layout", "--quick", "--out", str(micro))
    report.check("file layout --out with the header of micro schema 1",
                 result.returncode == 1 and micro.read_bytes() == before
                 and result.stderr.startswith(PREFIX) and "layout schema 1" in result.stderr,
                 f"exit {result.returncode}, stderr {result.stderr.strip()[:100]!r}")
    empty = workdir / "empty_gset"
    empty.mkdir(exist_ok=True)
    result = run(tool, "layout", "--quick", "--gset", str(empty))
    report.check("layout --gset without G22", result.returncode == 1
                 and result.stderr.startswith(PREFIX) and "G22" in result.stderr,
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
        if row["kernel"] == "bmma256" and row["check"] == "SKIP":
            if (row["reps"] != "0" or row["gops"] or row["t_median_ms"] or
                    not row["notes"].startswith(NOTES + " skip=bmma256 needs sm_80") or
                    not row["notes"].endswith("loaded sm_75")):
                problems.append(f"{name}: malformed skip")
            continue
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


def layout_key(row: dict[str, str]) -> tuple[str, ...]:
    kernel = row["kernel"] + (f"#{row['algorithm']}" if row["kernel"].startswith("spmm") else "")
    return (row["component"], kernel, row["layout"], row["n"], row["n_pad"], row["replicas"],
            row["instance"], row["nnz"])


def check_layout(report: Report, tool: Path, gset: Path, workdir: Path) -> None:
    out = workdir / "layout_quick.csv"
    out.unlink(missing_ok=True)
    result = run(tool, "layout", "--quick", "--round", "3", "--notes", NOTES, "--gset", str(gset),
                 "--out", str(out))
    lines = result.stdout.strip().splitlines()
    report.check("layout --quick exit status", result.returncode == 0,
                 f"exit {result.returncode}, stderr {result.stderr.strip()[:200]!r}")
    if not out.exists():
        report.check("layout --quick file", False, "not written")
        return
    report.check("layout header", out.read_text().split("\n", 1)[0] == ",".join(LAYOUT_COLUMNS))
    with out.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = sorted(layout_quick_keys())
    got = sorted(layout_key(row) for row in rows)
    missing = sorted(set(expected) - set(got))[:3]
    extra = sorted(set(got) - set(expected))[:3]
    report.check("layout rows: one per point of the quick grid", got == expected,
                 f"{len(got)} rows, {len(expected)} expected; missing {missing}, extra {extra}")
    problems: list[str] = []
    unsupported = 0
    for row in rows:
        name = "/".join(layout_key(row)[:3]) + f"@R{row['replicas']}"
        if row["schema_version"] != "1" or row["round"] != "3" or row["notes"] != NOTES:
            problems.append(f"{name}: schema_version, round or notes")
        if row["check"] == "UNSUPPORTED":
            unsupported += 1
            if row["component"] != "product":
                problems.append(f"{name}: UNSUPPORTED outside the products")
            if row["reps"] != "0" or row["t_median_ms"] or row["gbps"] or row["gops"]:
                problems.append(f"{name}: UNSUPPORTED with times")
            continue
        if row["check"] != "PASS":
            problems.append(f"{name}: check {row['check']}")
            continue
        if int(row["reps"]) < 5:
            problems.append(f"{name}: reps {row['reps']}")
        median, q1, q3 = (float(row[c]) for c in ("t_median_ms", "t_q1_ms", "t_q3_ms"))
        if not (median > 0.0 and q1 <= median <= q3):
            problems.append(f"{name}: times {q1} {median} {q3}")
        if not positive(row["gbps"]):
            problems.append(f"{name}: gbps {row['gbps']!r}")
        if (row["component"] == "product") != positive(row["gops"]):
            problems.append(f"{name}: gops {row['gops']!r}")
    report.check("layout row values", not problems,
                 "; ".join(problems[:5]) or f"{len(rows)} rows, {unsupported} UNSUPPORTED")
    report.check("layout BENCH_DONE", bool(lines) and lines[-1].startswith("BENCH_DONE ")
                 and " fail=0 " in lines[-1] and f" unsupported={unsupported} " in lines[-1],
                 lines[-1] if lines else "no output")

    part = workdir / "layout_components.csv"
    part.unlink(missing_ok=True)
    result = run(tool, "layout", "--quick", "--no-telemetry", "--components", "update,pack",
                 "--gset", str(gset), "--out", str(part))
    rows = []
    if part.exists():
        with part.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
    kinds = sorted({row["component"] for row in rows})
    report.check("layout --components update,pack", result.returncode == 0
                 and kinds == ["pack", "update"] and len(rows) == 24 + 6,
                 f"exit {result.returncode}, {len(rows)} rows of {kinds}")


def check_pinned(report: Report, tool: Path, workdir: Path) -> None:
    out = workdir / "pinned.csv"
    out.unlink(missing_ok=True)
    result = run(tool, "pinned", "--quick", "--max-gib", "1", "--no-telemetry",
                 "--notes", NOTES, "--out", str(out))
    report.check("pinned exit", result.returncode == 0, result.stderr[:200])
    if result.returncode != 0:
        return
    with out.open(newline="") as src:
        reader = csv.DictReader(src)
        report.check("pinned header", reader.fieldnames == COLUMNS)
        rows = list(reader)
    keys = ["alloc_chunks", "alloc_single", "h2d_alone", "gemm_alone",
            "h2d_during_gemm", "gemm_during_h2d"]
    actual = [x["kernel"] for x in rows]
    report.check("pinned kernels", actual == keys, str(actual))
    if actual != keys:
        return
    for i, row in enumerate(rows):
        ok = (row["schema_version"] == "1" and row["bench"] == "pinned"
              and row["check"] == "PASS" and row["reps"] == ("1" if i < 2 else "5")
              and row["notes"] == (NOTES if i else NOTES + " stop=cap"))
        size = int(row["size_bytes"])
        if i < 2:
            ok = ok and size == 1 << 30
        elif keys[i].startswith("h2d"):
            ok = ok and size == 256 << 20 and positive(row["gbps"])
        else:
            ok = ok and size == 4096 ** 2 and positive(row["gops"])
        report.check("pinned " + keys[i], ok, str(row))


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
    check_pinned(report, tool, workdir)
    check_measurement(report, tool, workdir)
    check_layout(report, tool, Path(options.gset), workdir)
    print(f"BENCH_VERDICT: {'PASS' if report.failures == 0 else 'FAIL'}")
    return EXIT_PASS if report.failures == 0 else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
