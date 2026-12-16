"""Synthetic C4 batches, replica identity, rates, paired medians and the speedup plot."""

import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "python"
sys.path.insert(0, str(ROOT))
import sbmc_tts as st  # noqa: E402


def write(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def call(*args, code=0):
    proc = subprocess.run([sys.executable, "-I", "-B", ROOT / "sbmc_c4.py", *args],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == code, (args, proc.returncode, proc.stderr, proc.stdout)
    return proc.stdout


def check(root):
    a, b = root / "c1.csv", root / "c4.csv"
    left = [dict(schema_version=1, instance="K", algo="dsb", variant="c1", replicas=2, steps=5,
                 seed=9, rep=i//2, replica=i, best_cut=30+i, best_step=i, final_cut=20)
            for i in range(4)]
    right = [dict(x, variant="c4") for x in left]
    write(a, st.REPLICA_COLUMNS, left)
    write(b, st.REPLICA_COLUMNS, reversed(right))
    args = ("eq", "--a", a, "--b", b)
    assert "rows=4 mismatches=0 PASS" in call(*args)
    for key in ("best_cut", "best_step", "final_cut"):
        write(b, st.REPLICA_COLUMNS, [dict(right[0], **{key: 1}), *right[1:]])
        assert "mismatches=1" in call(*args, code=1)
    for bad in (right[:-1], right[:2], right + right[:1], [dict(x, seed=7) for x in right],
                [dict(x, instance="other") for x in right], left):
        write(b, st.REPLICA_COLUMNS, bad)
        call(*args, code=1)

    runs, out = root / "runs", root / "out"
    args = ("summary", "--runs", runs, "--out", out)
    call(*args, code=1)
    for variant, factor in (("c1", 2), ("c4", 1)):
        for t in (1, 16):
            for name, n in (("K", 2000), ("D", 10000)):
                m = 25 if t == 1 and n == 10000 else 50
                times = [8, 10, 20] if n == 2000 else [5]
                rows = [dict(schema_version=2, algo="dsb", variant=variant, instance=name, n=n,
                             threads=t, replicas=64, steps=m, rep=k, seed=1, first_replica=k*64,
                             t_run_ms=ms*factor) for k, ms in enumerate(times)]
                path = runs / variant / f"{name}_{t}.csv"
                write(path, st.RESULTS_COLUMNS_2, rows)
    assert call(*args).count("MEASURE ") == 8
    with (out / "c4_summary.csv").open(newline="", encoding="utf-8") as file:
        summary = list(csv.DictReader(file))
    assert len(summary) == 8
    for row in summary:
        factor = 2 if row["variant"] == "c1" else 1
        n = int(row["n"])
        ms = (10 if n == 2000 else 5) * factor
        assert float(row["t_run_ms"]) == ms
        assert float(row["iqr_ms"]) == (6 * factor if n == 2000 else 0)
        m = 25 if row["threads"] == "1" and n == 10000 else 50
        assert float(row["ms_per_step"]) == ms / m
        assert float(row["gops"]) == 2 * n**2 * 64 * m / (ms * 1e6)
        assert float(row["speedup_c1_over_c4"]) == 2
    assert (out / "plots/c4_speedup.png").read_bytes().startswith(b"\x89PNG")
    for bad in (rows * 2, [dict(rows[0], t_run_ms="nan")], [dict(rows[0], t_run_ms=0)],
                [dict(rows[0], steps=123)]):
        write(path, st.RESULTS_COLUMNS_2, bad)
        call(*args, code=1)
    path.unlink()
    call(*args, code=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", required=True, type=Path)
    work = parser.parse_args().workdir
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as directory:
        check(Path(directory))
    print("C4_ANALYSIS_VERDICT: PASS")
