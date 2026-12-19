#!/usr/bin/env python3
"""E10 synthetic pairs and a full analysis in a temporary build directory."""
import argparse
import csv
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
import sbmc_e10 as e10  # noqa: E402


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def stderr_of(process):
    """Ignore only the two known Kaggle sitecustomize diagnostic lines."""
    ignored = {"Error in sitecustomize; set PYTHONVERBOSE for traceback:",
               "ModuleNotFoundError: No module named 'wrapt'"}
    return "".join(line for line in process.stderr.splitlines(keepends=True)
                   if line.strip() not in ignored)


def test(root):
    out = root / e10.OUTPUT
    data = []
    for i, instance in enumerate(e10.INSTANCES):
        for variant in e10.VARIANTS:
            for r in e10.REPLICAS:
                for graph in (1, 0):
                    rows = [dict(instance=instance, n=800 + i, nnz=1000, variant=variant,
                                 replicas=r, steps=2000, rep=k, best_cut=100+k, mean_cut=80+k,
                                 t_run_ms=t * r * (2-graph))
                            for k, t in enumerate([20, 10, 40, 30, 500])]
                    reports = [(6004, t) for t in (2, 1, 4, 3, 500)] if graph else []
                    data.append(e10.aggregate(rows, reports))
    require(math.isclose(data[0][7], 0.01), "inclusive IQR")
    other = [dict(x) for x in rows]
    other[1]["mean_cut"] += 1
    other[3]["best_cut"] += 1
    require(e10.differences(rows, other) == [(1, "mean_cut", 81, 82), (3, "best_cut", 103, 104)],
            "per-repetition comparison")
    path = out / "e10.csv"
    e10.sc.write_csv(path, e10.COLUMNS, reversed(data))
    cmd = [sys.executable, "-I", "-B", str(ROOT / "python/sbmc_e10.py")]
    analyze = cmd + ["analyze", "--root", str(root)]
    proc = subprocess.run(analyze, capture_output=True, text=True)
    require(proc.returncode == 0, proc.stderr)
    lines = proc.stdout.splitlines()
    require(len(lines) == 57 and lines[-1] == "E10_DONE", proc.stdout)
    require(lines[0] == "E10 G1 g2 R=1 off_ms=0.03 on_ms=0.015 speedup=2 graph_ms=3", lines[0])
    with (out / "e10_summary.csv").open(newline="") as src:
        summary = list(csv.DictReader(src))
    require(len(summary) == 140, "pair count")
    for row in summary:
        require(float(row["speedup"]) == 2 and float(row["graph_ms_per_step"]) == 0.0015,
                str(row))
    for variant in e10.VARIANTS:
        for ext, magic in (("png", b"\x89PNG"), ("pdf", b"%PDF")):
            file = out / "plots" / f"e10_{variant}.{ext}"
            require(file.read_bytes().startswith(magic), str(file))
    for bad in (data[:-1], data + data[:1], [data[0][:6] + ["nan"] + data[0][7:], data[1]]):
        e10.sc.write_csv(path, e10.COLUMNS, bad)
        proc = subprocess.run(analyze, capture_output=True, text=True)
        require(proc.returncode == 1 and stderr_of(proc).startswith("sbmc_e10: "), proc.stderr)
    require(subprocess.run(cmd, capture_output=True).returncode == 2, "usage exit")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", required=True, type=Path)
    folder = parser.parse_args().workdir
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        test(Path(temp))
    print("E10_TEST_VERDICT: PASS")


if __name__ == "__main__":
    main()
