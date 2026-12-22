"""E11 end-to-end checks with hand-computed timings and no GPU requirements.

Phase 21: a synthetic tree with the groups m3 (replica files, one of them different), long and
p2p, --previous and --micro, and the regression on the phase-16 folder of the repository (the
files of its analysis/ folder, plots excluded).
"""
import argparse
import csv
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
import sbmc_e11 as e  # noqa: E402
from sbmc_micro import MICRO_COLUMNS  # noqa: E402
from sbmc_tts import REPLICA_COLUMNS  # noqa: E402

PHASE16 = REPO / "results/f16/kaggle/sbmc_f16k_fase-16_20261213-160024/e11"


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


def split_rows():
    """The nccl-tests table with NCCL_DEBUG=INFO: a row cut after the root by the messages."""
    text = """# nccl-tests version 2.22.0
6896ebec12a1:7162:7162 [0] NCCL INFO Bootstrap: Using eth0:172.19.2.2<0>
#       size count type redop root time algbw busbw #wrong time algbw busbw #wrong
 1048576 131072 float none      -16896ebec12a1:7162:7174 [1] NCCL INFO Channel 00 : 1[1] -> 0[0]
6896ebec12a1:7162:7175 [0] NCCL INFO Connected all rings, use ring PXN 0 GDR 1
   151.79    6.91    3.45       0   145.52    7.21    3.60       0
 2097152 262144 float none -1 242.07 8.66 4.33 0 236.39 8.87 4.44 0
6896ebec12a1:7162:7162 [0] NCCL INFO comm 0x5abc rank 0 nranks 2 - Destroy COMPLETE
# Out of bounds values : 0 OK
"""
    assert e.performance(text.splitlines()) == {1048576: 3.60, 2097152: 4.44}
    for old, new, error in [("7.21    3.60       0", "7.21    3.60       2", "validation failed"),
                            ("4.44 0", "4.44 1", "validation failed"),
                            ("   151.79    6.91    3.45       0   145.52    7.21    3.60       0\n",
                             "", "incomplete row of 1048576 bytes")]:
        assert old in text
        try:
            e.performance(text.replace(old, new).splitlines())
        except ValueError as found:
            assert error in str(found), found
        else:
            raise AssertionError(f"accepted: {error}")


def close(a, b):
    return math.isclose(float(a), b, rel_tol=1e-12)


def run(root, out, *options, error=None):
    proc = subprocess.run([sys.executable, "-I", "-B", e.__file__, "--e11", root, "--out", out,
                           *options], capture_output=True, text=True)
    if error:
        assert proc.returncode == 1 and "sbmc_e11: " + error in proc.stderr, proc
    else:
        assert proc.returncode == 0 and proc.stdout.endswith("E11_DONE\n"), proc
    return proc


def m3_tree(root):
    """The groups of phase 21 at N=20000, R=256 with times in ms per step."""
    n, r = 20000, 256
    loc = 10112
    rows, logs = [], []
    times = {"m3-nccl-c1": 2.0, "m3-nccl-c1-bits": 1.6, "m3-nccl-c2": 1.8,
             "m3-nccl-c2-bits": 1.5, "m3-nccl-c4": 2.5, "m3-nccl-c4-bits": 1.25,
             "m3-mpi-c1": 3.0, "m3-mpi-c1-bits": 2.4, "m3-mpi-c2": 2.25, "m3-mpi-c2-bits": 2.0,
             "m3-mpi-c4": 3.75, "m3-mpi-c4-bits": 2.5}
    configs = [("g2", "g2", 1, 2.3, 20), ("strong", "m2-nccl", 1, 2.5, 20),
               ("strong", "m2-nccl", 2, 2.0, 20), ("mpi", "m2-mpi", 2, 3.0, 20)]
    configs += [("m3", v, 2, t, 20) for v, t in times.items()]
    configs += [("long", "m2-nccl", 1, 2.4, 400), ("long", "m2-nccl", 2, 1.6, 500),
                ("p2p", "m2-nccl", 2, 1.6, 20), ("p2p", "m3-nccl-c4-bits", 2, 1.2, 20)]
    for group, variant, p, ms, m in configs:
        logs.append(f"# E11 {group} {variant} {n} {r} {p}")
        for rep in range(3):
            total = ms*m
            rows.append(dict(schema_version=2, run_tag="e11_" + group, n=n, replicas=r, ranks=p,
                             steps=m, variant=variant, t_run_ms=total + rep - 1,
                             t_comm_ms="" if variant == "g2" else 10, rep=rep))
            if variant == "g2":
                continue
            for h in range(p):
                line = (f"sbmc_multi: {variant[:2]} call={rep + 2} rank={h} size={p} device={h} "
                        f"replicas={r} first_replica={rep*r}")
                rows_h = min(n, loc) if p == 2 else n
                if p == 2 and h == 1:
                    rows_h = n - loc
                if variant.startswith("m3-"):
                    exchange, blocks = variant.split("-")[1], variant.split("-")[2][1:]
                    if blocks != "1":
                        line += " comm_overlap=possible"
                    line += (f" exchange={exchange} rows={rows_h} comm_ms={10 - h}"
                             f" replica_blocks={blocks} sign_bits={int(variant.endswith('bits'))}")
                else:
                    line += f" exchange={variant[3:]} rows={rows_h} comm_ms={10 - h}"
                logs.append(line)
    e.write(root / "e11.csv", e.RESULTS_COLUMNS_2, rows)
    (root / "ranks.txt").write_text("\n".join(logs) + "\n")
    (root / "gpu_log.csv").write_text(
        "index, timestamp, clocks.current.sm, clocks.current.memory, temperature.gpu, power.draw\n"
        "0, now, 1590 MHz, 5000 MHz, 60, 70 W\n1, now, 1590 MHz, 5000 MHz, 58, 69 W\n")
    (root / "transport.txt").write_text("nccl_tests SHM\np2p_m2-nccl P2P/IPC\n"
                                        "p2p_m3-nccl-c4-bits P2P/IPC\n")
    folder = root / "raw/replicas"
    folder.mkdir(parents=True)
    labels = [e.replica_label("m3", v, n, r, 2) for v in times]
    labels += ["E11_g2_20000_256_np1", "E11_strong_20000_256_np1", "E11_strong_20000_256_np2",
               "E11_mpi_20000_256_np2"]
    for label in labels:
        data = []
        for i in range(3*r):
            final = 990 + i
            if label == "E11_m3_20000_256_mpi_c2_bits" and i == 261:
                final += 2
            data.append(dict(schema_version=1, timestamp="now", instance="dense_n20000_s1",
                             algo="dsb", variant="x", replicas=r, steps=20, seed=1, rep=i // r,
                             replica=i, best_cut=1000 + i, best_step=i % 20, final_cut=final))
        e.write(folder / f"{label}.csv", REPLICA_COLUMNS, data[::-1])
    return rows, logs, times


def phase21(root):
    rows, logs, times = m3_tree(root)
    out = root / "analysis"
    previous = root / "previous.csv"
    previous.write_text("group,variant,n,replicas,ranks,step_ms\n"
                        "strong,m2-nccl,20000,256,1,2.0\ng2,g2,20000,256,1,4.6\n"
                        "weak,m2-nccl,113137,256,2,9.0\n")
    micro = root / "micro.csv"
    base = dict.fromkeys(MICRO_COLUMNS, "")
    base.update(schema_version=1, bench="compute", check="PASS")
    micro_rows = [dict(base, round=k, kernel="imma", gops=g) for k, g in ((1, 40000),
                                                                          (2, 44000))]
    micro_rows.append(dict(base, round=1, kernel="bmma256", gops="", check="SKIP"))
    e.write(micro, MICRO_COLUMNS, micro_rows)
    proc = run(root, out, "--previous", previous, "--micro", micro)
    text = (out / "analysis.txt").read_text()
    stdout = proc.stdout.splitlines()

    def load(name):
        with (out / f"e11_{name}.csv").open() as src:
            return list(csv.DictReader(src))

    m3 = load("m3")
    assert len(m3) == 12 and [x["exchange"] for x in m3] == ["nccl"]*6 + ["mpi"]*6
    assert [(x["blocks"], x["bits"]) for x in m3[:6]] == [
        ("1", "0"), ("1", "1"), ("2", "0"), ("2", "1"), ("4", "0"), ("4", "1")]
    row = next(x for x in m3 if x["variant"] == "m3-nccl-c2-bits")
    assert close(row["step_ms"], 1.5) and close(row["ratio_vs_c1"], 2/1.5)
    assert close(row["ratio_bits"], 1.8/1.5) and close(row["ratio_overlap"], 1.6/1.5)
    assert close(row["nccl_over_mpi"], 2/1.5) and close(row["comm_share"], .5/1.5)
    assert row["recv_bytes"] == str(10112*256//8 + 8*256)
    tops = 2*20000**2*256/(1.5*1e9)
    assert close(row["tops"], tops) and close(row["imma_fraction"], tops/(2*42))
    first = m3[0]
    assert first["ratio_bits"] == first["ratio_overlap"] == "" and close(first["ratio_vs_c1"], 1)
    assert first["recv_bytes"] == str(10112*256 + 8*256)
    mpi4 = next(x for x in m3 if x["variant"] == "m3-mpi-c4")
    assert close(mpi4["ratio_vs_c1"], .8) and close(mpi4["nccl_over_mpi"], 1.5)
    assert "E11_M3 n=20000 R=256 exchange=nccl C=2 bits=1 ms=1.5 comm=0.3333 vs_c1=1.3333" \
        in stdout
    assert "upper bound of the exposed part" in text
    equal = load("equal")
    assert len(equal) == 15 and sum(x["equal"] == "1" for x in equal) == 14
    kinds = [x["kind"] for x in equal]
    assert kinds == ["m3"]*11 + ["m3_vs_m2", "mpi_vs_m2", "m2_vs_g2", "m2_vs_g2"]
    diff = next(x for x in equal if x["equal"] == "0")
    assert (diff["a"], diff["b"]) == ("E11_m3_20000_256_mpi_c2_bits", "E11_m3_20000_256_nccl_c1")
    assert (diff["first_diff"], diff["rep"], diff["replica"]) == ("261", "1", "261")
    assert "E11_EQUAL compared=15 equal=14" in stdout
    assert ("E11_EQUAL_DIFF E11_m3_20000_256_mpi_c2_bits vs E11_m3_20000_256_nccl_c1 first=261 "
            "rows=768/768") in stdout
    assert "long runs use other step counts" in text
    long = load("long")
    assert [(x["ranks"], x["steps_long"], x["steps_short"]) for x in long] == [
        ("1", "400", "20"), ("2", "500", "20")]
    assert close(long[0]["short_over_long"], 2.5/2.4) and close(long[1]["short_over_long"], 1.25)
    assert "E11_LONG n=20000 R=256 p=2 short_over_long=1.25" in stdout
    assert "E11_P2P m2-nccl ms=1.6 transport=P2P/IPC vs_default=1.25" in stdout
    assert "E11_P2P m3-nccl-c4-bits ms=1.2 transport=P2P/IPC vs_default=1.0417" in stdout
    prev = load("previous")
    assert [(x["group"], x["ranks"]) for x in prev] == [("g2", "1"), ("strong", "1")]
    assert close(prev[0]["new_over_old"], .5) and close(prev[1]["new_over_old"], 1.25)
    assert "E11_PREVIOUS common=2 median=0.875 min=0.5 max=1.25" in stdout
    roof = load("roof")
    assert len(roof) == 20 and all(close(x["imma_tops"], 42) for x in roof)
    best = 2*20000**2*256/(2.3*1e9)/42
    assert any(line.startswith(f"E11_ROOF imma=42 TOPS best={best:.4g} g2 g2 N=20000")
               for line in stdout)
    index = {line: k for k, line in enumerate(stdout)}
    assert index["E11_DONE"] == len(stdout) - 1
    assert sum(x.startswith("E11_") for x in stdout) == 12 + 2 + 2 + 2 + 3
    for line in stdout[:-1]:
        if line.startswith(("E11_M3", "E11_EQUAL", "E11_LONG", "E11_P2P", "E11_PREV")):
            assert line in text.splitlines(), line
    assert (out / "plots/m3_20000.png").stat().st_size > 1000
    assert (out / "plots/long.png").stat().st_size > 1000
    summary = load("summary")
    assert len(summary) == 20 and "E11   20 configurations, 20 steps" in text
    assert next(x for x in summary if x["group"] == "long" and x["ranks"] == "2")["steps"] \
        == "500"

    # A missing replica file, then no replica folder.
    (root / "raw/replicas/E11_mpi_20000_256_np2.csv").unlink()
    proc = run(root, out)
    assert "E11_EQUAL compared=14 equal=13" in proc.stdout
    assert "E11_EQUAL_MISSING E11_mpi_20000_256_np2 vs E11_strong_20000_256_np2" in proc.stdout
    assert not (out / "e11_previous.csv").exists() or "E11_PREVIOUS" not in proc.stdout
    shutil.rmtree(root / "raw")
    proc = run(root, out)
    assert "E11_EQUAL compared=0 equal=0" in proc.stdout and "no replica files" in proc.stderr
    assert "No replica files" in (out / "analysis.txt").read_text()

    # Errors of the new groups.
    def broken(edit, error, text=None):
        changed = [dict(x) for x in rows]
        edit(changed)
        e.write(root / "e11.csv", e.RESULTS_COLUMNS_2, changed)
        if text is not None:
            (root / "ranks.txt").write_text(text)
        run(root, out, error=error)
        e.write(root / "e11.csv", e.RESULTS_COLUMNS_2, rows)
        (root / "ranks.txt").write_text("\n".join(logs) + "\n")

    def first_long(changed, key, value):
        next(x for x in changed if x["run_tag"] == "e11_long")[key] = value

    broken(lambda c: first_long(c, "steps", 10), "inconsistent steps")
    broken(lambda c: first_long(c, "variant", "m2-mpi"), "inconsistent variant")
    broken(lambda c: [x.update(variant="m3-nccl-c3") for x in c if x["run_tag"] == "e11_m3"],
           "inconsistent variant")
    broken(lambda c: [x.update(ranks=1) for x in c if x["variant"] == "m3-nccl-c1"],
           "invalid dimensions")
    broken(lambda c: None, "inconsistent rank rows",
           "\n".join(logs).replace("replica_blocks=2 sign_bits=1", "replica_blocks=2 sign_bits=0"))
    run(root, out, "--micro", root / "missing.csv", error="cannot read")


def regression(work):
    """The phase-16 folder: the files of its analysis/ folder, plots excluded."""
    out = work / "phase16"
    proc = run(PHASE16, out)
    assert "E11_EQUAL" not in proc.stdout and "E11_M3" not in proc.stdout
    committed = sorted(x.name for x in (PHASE16 / "analysis").iterdir() if x.name != "plots")
    produced = sorted(x.name for x in out.iterdir() if x.name != "plots")
    assert committed == produced, (committed, produced)
    for name in committed:
        assert (out / name).read_bytes() == (PHASE16 / "analysis" / name).read_bytes(), name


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
    split_rows()
    with tempfile.TemporaryDirectory(dir=work) as folder:
        exercise(Path(folder))
    with tempfile.TemporaryDirectory(dir=work) as folder:
        phase21(Path(folder))
    with tempfile.TemporaryDirectory(dir=work) as folder:
        regression(Path(folder))
    print("test_sbmc_e11: PASS")
