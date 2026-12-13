"""E11 end-to-end checks with hand-computed timings and no GPU requirements."""
import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import sbmc_e11 as e  # noqa: E402


def exercise(root):
    out = root / "analysis"
    rows, logs = [], []
    for group, n, p, run, comm in [
        ("g2", 20000, 1, 80, ""), ("strong", 20000, 1, 100, 1),
        ("strong", 20000, 2, 60, 12), ("mpi", 20000, 2, 90, 45),
        ("strong", 80000, 1, 200, 1), ("weak", 113137, 2, 250, 10),
        ("capacity", 150000, 2, 400, 20), ("m1", 20000, 1, 90, 1),
        ("m1", 20000, 2, 50, 2)
    ]:
        variant = e.VARIANTS[group]
        logs.append(f"# E11 {group} {variant} {n} 256 {p}")
        for rep in range(3):
            rows.append(dict(schema_version=2, run_tag="e11_" + group, n=n, replicas=256,
                             ranks=p, steps=20, variant=variant, t_run_ms=run+rep-1,
                             t_comm_ms=comm, rep=rep))
            if group == "g2":
                continue
            for h in range(p):
                loc = ((n+128*p-1)//(128*p))*128
                line = (f"sbmc_multi: {variant[:2]} call={rep+1} rank={h} size={p} "
                        f"device={h} replicas=256 first_replica={rep*256}")
                if group != "m1":
                    line += (f" exchange={variant[3:]} rows={min(loc, n-h*loc)}"
                             f" comm_ms={comm-h}")
                    if n == 80000:
                        line += " panels=7 panel_rows=13312 rest=same"
                logs.append(line)
    (root / "ranks.txt").write_text("\n".join(logs))
    (root / "gpu_log.csv").write_text(
        "index, timestamp, clocks.current.sm, clocks.current.memory, temperature.gpu, power.draw\n"
        "0, now, 900 MHz, 5000 MHz, 56, 67 W\n0, now, 1100 MHz, 5000 MHz, 60, 69 W\n"
        "1, now, 1050 MHz, 5000 MHz, 52, 60 W\n1, now, [N/A], 5000 MHz, 53, 61 W\n"
        "1, now, 1100 MHz, , 54, 60 W\n")
    (root / "all_gather_perf.txt").write_text(
        "# size count type redop root time algbw busbw #wrong time algbw busbw #wrong\n"
        "4194304 2097152 float none -1 310 13.53 6.76 0 300 13.98 6.99 0\n"
        "8388608 4194304 float none -1 500 16.78 8.39 0 490 17.12 8.56 0\n")

    def invoke(error=None, columns=e.RESULTS_COLUMNS_2):
        e.write(root / "e11.csv", columns, rows)
        proc = subprocess.run([sys.executable, "-I", "-B", e.__file__, "--e11", root,
                               "--out", out], capture_output=True, text=True)
        if error:
            assert proc.returncode == 1 and "sbmc_e11: " + error in proc.stderr, proc
        else:
            assert proc.returncode == 0 and proc.stdout.endswith("E11_DONE\n"), proc

    def load(name):
        with (out / f"e11_{name}.csv").open() as src:
            return list(csv.DictReader(src))

    invoke()
    pairs = {x["type"]: x for x in load("scaling")}
    assert float(pairs["strong"]["ratio"]) == 100 / 60
    assert float(pairs["strong"]["efficiency"]) == 5 / 6
    assert float(pairs["weak"]["efficiency"]) == .8
    assert float(pairs["nccl_vs_mpi"]["ratio"]) == 1.5
    assert float(pairs["m1"]["ratio"]) == 1.8
    assert float(pairs["m2_vs_g2"]["ratio"]) == 1.25
    row = next(x for x in load("summary") if x["group"] == "strong" and x["ranks"] == "2")
    assert abs(float(row["comm_share"]) - .2) < 1e-10
    assert float(row["effective_gbps"]) == (10112 + 8)*256 / 600000
    assert row["busbw_gbps"] == "6.99" and row["rows_1"] == "9888"
    assert float(row["comm_ms_1"]) == 11 and float(row["step_q1_ms"]) == 2.975
    assert row["panels"] == row["panel_rows"] == ""
    large = next(x for x in load("summary") if x["n"] == "80000")
    assert (large["panels"], large["panel_rows"]) == ("7", "13312")
    for name in ("summary", "scaling", "telemetry"):
        assert b"\r" not in (out / f"e11_{name}.csv").read_bytes()
    telemetry = load("telemetry")
    assert float(telemetry[0]["sm_mhz"]) == 1000 and telemetry[1]["ignored"] == "2"
    assert "Omitted strong" in (out / "analysis.txt").read_text()
    assert (out / "plots/comm_share.png").stat().st_size > 1000
    (root / "all_gather_perf.txt").unlink()
    invoke()
    assert not (out / "plots/allgather.png").exists()
    invoke("expected schema 2 columns", [k for k in e.RESULTS_COLUMNS_2 if k != "host"])
    for key, bad, error in [("run_tag", "bad", "unknown tag"), ("steps", 5, "inconsistent steps"),
                            ("variant", "g1", "inconsistent variant")]:
        old = rows[1][key]
        rows[1][key] = bad
        invoke(error)
        rows[1][key] = old
    (root / "ranks.txt").write_text("\n".join(logs).replace("rows=9888", "rows=9889"))
    invoke("inconsistent rank rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", type=Path, required=True)
    work = parser.parse_args().workdir
    try:
        import numpy  # noqa: F401
        import matplotlib  # noqa: F401
    except ImportError:
        sys.exit(77)
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as folder:
        exercise(Path(folder))
    print("test_sbmc_e11: PASS")
