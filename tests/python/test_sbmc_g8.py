"""F20 synthetic SA series, including unequal batch partitions and endpoint probabilities."""

import argparse
import csv
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "python"
sys.path.insert(0, str(ROOT))
import sbmc_tts as st  # noqa: E402


def write(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def series(root, name, size, times, hits, change=-1):
    path = root / name
    results, replicas = [], []
    for k, time in enumerate(times):
        fields = dict(timestamp=str(k), instance="G23", algo="sa", variant=name.split("_")[0],
                      replicas=size, steps=3, seed=1, rep=k)
        cuts = []
        for j in range(size):
            i = k * size + j
            cut = 13344 if i < hits else 13343
            cuts.append(cut)
            replicas.append(dict(fields, schema_version=1, replica=i, best_cut=cut,
                                 best_step=2, final_cut=cut - (i == change)))
        results.append(dict(fields, schema_version=2, n=2000, first_replica=k * size,
                            target=13344, t_run_ms=time, t_solve_ms=999, best_cut=max(cuts),
                            n_success=cuts.count(13344), mean_cut=f"{sum(cuts) / size:.3f}"))
    write(path / "G23.csv", st.RESULTS_COLUMNS_2, results)
    write(path / "G23_replicas.csv", st.REPLICA_COLUMNS, replicas)
    return path


def call(*args, code=0):
    p = subprocess.run([sys.executable, ROOT / "sbmc_g8.py", *args], text=True,
                       capture_output=True, check=False)
    assert p.returncode == code, (p.returncode, p.stdout, p.stderr)
    return p.stdout


def check(root):
    a = series(root, "c2_a", 3, [1, 2], 2)
    b = series(root, "g8_b", 3, [1, 2], 2)
    eq = ("eq", "--a", a, "--b", b)
    assert "rows=6 mismatches=0 PASS" in call(*eq)
    series(root, "g8_b", 3, [1, 2], 2, 4)
    assert "rows=6 mismatches=1 FAIL" in call(*eq, code=1)
    assert "rows=3 mismatches=0 PASS" in call(*eq, "--first-reps", "1")
    call(*eq, "--first-reps", "0", code=2)
    series(root, "g8_b", 8, [1], 2)
    assert "rows=6 mismatches=0 PASS" in call(*eq)
    series(root, "g8_b", 8, [1], 2, 5)
    assert "rows=6 mismatches=1 FAIL" in call(*eq, code=1)
    runs, out = root / "runs", root / "analysis"
    series(runs, "c2_r1024", 1024, [10, 30, 20], 1)
    series(runs, "g8_r1024", 1024, [5], 1024)
    last = series(runs, "g8_r8192", 8192, [7], 0)
    summary = ("summary", "--runs", runs, "--out", out)
    call(*summary)
    with (out / "g8_summary.csv").open(encoding="utf-8") as f:
        cpu, all_hits, none = list(csv.DictReader(f))
    assert float(cpu["t_batch_ms"]) == 20 and float(cpu["iqr_ms"]) == 10
    assert float(cpu["p_s"]) == 1 / 3072 and float(cpu["proposals_s"]) == 307200000
    expected = 20 * math.log(0.01) / (1024 * math.log1p(-1 / 3072))
    assert math.isclose(float(cpu["tts99_ms"]), expected)
    assert float(cpu["tts99_lo_ms"]) < expected < float(cpu["tts99_hi_ms"])
    assert float(all_hits["p_s"]) == 1 and float(all_hits["tts99_ms"]) == 5
    assert math.isclose(float(all_hits["c2_over_g8"]), expected / 5)
    assert float(none["p_s"]) == 0 and not none["tts99_ms"] and not none["tts99_hi_ms"]
    assert float(none["tts99_lo_ms"]) >= 7 and not none["c2_over_g8"]
    assert (out / "plots/tts_g8.png").read_bytes().startswith(b"\x89PNG")
    assert not cpu["speedup_per_replica"] and not cpu["previous_t_batch_ms"]
    assert float(all_hits["speedup_per_replica"]) == 4 and not all_hits["previous_over_new"]
    assert not (out / "plots/speedup_g8.png").exists()
    previous = root / "previous"
    series(previous, "g8_r1024", 1024, [15, 5, 10], 2)
    series(previous, "g8_r16", 16, [3], 0)
    series(previous, "c2_r1024", 1024, [40], 1)
    series(runs, "g8_r32", 32, [8], 1)
    series(runs, "c2_r128", 128, [4], 1)
    call(*summary, "--previous", previous)
    with (out / "g8_summary.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["series"] for r in rows] == [
        "c2_r128", "c2_r1024", "g8_r32", "g8_r1024", "g8_r8192"]
    assert not rows[0]["speedup_per_replica"]
    assert float(rows[1]["speedup_per_replica"]) == 1.6
    assert float(rows[1]["previous_over_new"]) == 2
    assert float(rows[2]["speedup_per_replica"]) == 0.125
    assert float(rows[3]["speedup_per_replica"]) == 6.4
    assert float(rows[3]["previous_t_batch_ms"]) == 10
    assert float(rows[3]["previous_over_new"]) == 2
    assert not rows[4]["previous_t_batch_ms"] and not rows[4]["previous_over_new"]
    assert (out / "plots/speedup_g8.png").read_bytes().startswith(b"\x89PNG")
    call(*summary, "--previous", root / "missing", code=1)
    call("summary", "--runs", a, "--out", out, code=1)
    (last / "G23.csv").write_text("bad\n", encoding="utf-8")
    call(*summary, code=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", required=True, type=Path)
    work = parser.parse_args().workdir
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as directory:
        check(Path(directory))
    print("G8_ANALYSIS_VERDICT: PASS")
