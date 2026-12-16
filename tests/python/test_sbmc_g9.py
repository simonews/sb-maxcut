"""Synthetic G9 batches, replica identity, rates, paired medians and the speedup plot."""

import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "python"
sys.path.insert(0, str(ROOT))
import sbmc_tts as st  # noqa: E402
import sbmc_micro as micro  # noqa: E402


def write(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def call(*args, code=0):
    proc = subprocess.run([sys.executable, "-I", "-B", ROOT / "sbmc_g9.py", *args],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == code, (args, proc.returncode, proc.stderr, proc.stdout)
    return proc.stdout


def check(root):
    paths = [root / f"{v}.csv" for v in ("g2", "g4", "g9")]
    for path in paths:
        data = [dict(schema_version=1, instance="K", algo="dsb", variant=path.stem, replicas=2,
                     steps=5, seed=9, rep=i//2, replica=i, best_cut=30+i, best_step=i, final_cut=20)
                for i in range(4)]
        write(path, st.REPLICA_COLUMNS, reversed(data))
    args = ("eq", "--files", *paths)
    assert "files=3 rows=4 mismatches=0 PASS" in call(*args)
    assert "files=2 rows=4 mismatches=0 PASS" in call(*args[:-1])
    call(*args[:-2], code=1)
    for key in ("best_cut", "best_step", "final_cut"):
        write(path, st.REPLICA_COLUMNS, [dict(data[0], **{key: 1}), *data[1:]])
        assert "mismatches=1" in call(*args, code=1)
    for bad in (data[:-1], data[:2], data + data[:1], [dict(x, seed=7) for x in data]):
        write(path, st.REPLICA_COLUMNS, bad)
        call(*args, code=1)

    runs, out, roofs = root / "runs", root / "out", root / "roofs.csv"
    args = ("summary", "--runs", runs, "--out", out)
    call(*args, code=1)
    write(roofs, micro.MICRO_COLUMNS,
          [dict(schema_version=1, bench="compute", kernel=k, gops=g, check="PASS")
           for k, g in (("bmma", 600000), ("bmma256", 300000))])
    for n in (2000, 40000):
        for v, factor in (("g2", 4), ("g4", 2), ("g9", 1), ("g9_k256_64x32", 2)):
            if n == 40000 and v == "g2":
                continue
            path = runs / f"{n}_{v}.csv"
            rows = [dict(schema_version=2, algo="dsb", variant=v[:2], instance=str(n), n=n,
                         replicas=64, steps=50, rep=k, seed=1, first_replica=k*64,
                         t_run_ms=ms*factor) for k, ms in enumerate((8, 10, 20))]
            if v == "g9":
                path.with_suffix(".log").write_text("".join(
                    f"sbmc_run: g9 call={k} replicas=64 product=bmma_b1 candidates=4 "
                    f"chosen={j} tuning_ms={k} algorithm=k{128 if j == 0 else 256}_64x32\n"
                    for k, j in enumerate((2, 0, 0, 2), 1)))
            if v.startswith("g9_"):
                rows = [dict(x, algorithm=v[3:], tuning_ms=0) for x in rows]
                write(path, st.RESULTS_COLUMNS_2 + ["algorithm", "tuning_ms"], rows)
            else:
                write(path, st.RESULTS_COLUMNS_2, rows)
    assert call(*args).count("MEASURE ") == 7
    assert call(*args, "--roofs", roofs).count("MEASURE ") == 7
    with (out / "g9_summary.csv").open(newline="", encoding="utf-8") as file:
        summary = list(csv.DictReader(file))
    assert len(summary) == 7
    for row in summary:
        if not row["variant"].startswith("g9"):
            continue
        auto = row["variant"] == "g9"
        factor = 1 if auto else 2
        n = int(row["n"])
        ms = 10*factor
        assert float(row["t_run_ms"]) == ms and float(row["iqr_ms"]) == 6*factor
        assert float(row["ms_per_step"]) == ms/50
        assert float(row["tuning_ms"]) == (3 if auto else 0)
        assert float(row["tops"]) == 2*n**2*64*50 / (ms*1e9)
        assert float(row["roof_fraction"]) == float(row["tops"]) / (600 if auto else 300)
        assert float(row["speedup_g9_over_g4"]) == 2/factor
        if n == 40000:
            assert not row["speedup_g9_over_g2"]
        else:
            assert float(row["speedup_g9_over_g2"]) == 4/factor
    assert (out / "plots/g9_speedup.png").read_bytes().startswith(b"\x89PNG")
    for bad in (rows*2, [dict(rows[0], t_run_ms="nan")], [dict(rows[0], t_run_ms=0)],
                [dict(rows[0], steps=123)], rows[:2], [dict(rows[0], algorithm="bad")]):
        write(path, st.RESULTS_COLUMNS_2 + ["algorithm", "tuning_ms"], bad)
        call(*args, code=1)
    path.unlink()
    (runs / "2000_g9.log").unlink()
    call(*args, code=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", required=True, type=Path)
    work = parser.parse_args().workdir
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as directory:
        check(Path(directory))
    print("G9_ANALYSIS_VERDICT: PASS")
