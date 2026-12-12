"""Integration checks for E7 stopping, profile measurements and E2 time to solution."""

import argparse
import csv
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PYROOT = Path(__file__).resolve().parents[2] / "python"
sys.path.insert(0, str(PYROOT))
import sbmc_g5 as g5  # noqa: E402
from sbmc_tts import JOIN_KEY, REPLICA_COLUMNS, RESULTS_COLUMNS_2  # noqa: E402


def row_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    g5.write_csv(path, columns, rows)


def rows_of(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def micro_rows():
    return [
        dict(schema_version="1", round=1, bench="bandwidth", kernel="read",
             size_bytes=1024**3, gbps=200, check="PASS"),
        dict(schema_version="1", round=1, bench="compute", kernel="imma",
             gops=20000, sm_clock_kernel_mhz=1000, ops_per_clk_sm=128, check="PASS"),
    ]


def launches(variant):
    cols = list(g5.NCU_COLUMNS)
    step = "void sb_rows_kernel<Work::update>(int)" if variant == "g5" else "step_kernel<int>"
    names = ["setup", "out_of_window", "balance_kernel", "spmm_a", "spmm_b", step,
             "balance_kernel", "out_of_window"]
    units = ["", "", "nsecond", "byte", "byte", "%", "%", "sector"]
    rows = [dict(zip(cols, units))]
    for k, name in enumerate(names):
        rows.append(dict(zip(cols, [k, name, 1000 * (k + 1), 100 + k, 20 + k, 40, 50, 2])))
    return rows


def step_inputs(work):
    rows = {"e7": [], "real": []}
    algorithms = []

    def point(prefix, name, v, r, ms, edges):
        tag = f"{prefix}_{v}"
        for k, factor in enumerate((1.1, 0.9, 1)):
            rows[prefix].append(dict(schema_version=2, algo="dsb", variant=v, instance=name,
                                     n=100, nnz=edges, steps=20, rep=k, replicas=r, run_tag=tag,
                                     t_run_ms=20 * ms * factor))
        for call in range(1, 5):
            extra = "product=spmm_int8 " if v == "g5" else ""
            chosen = 0 if v == "g2" or call == 1 else 1
            alg = f"ALG{chosen + 1}" if v == "g5" else "tile=32x32 stages=3"
            algorithms.append(f"{tag} {name} R={r} sbmc_run: {v} call={call} replicas={r} "
                              f"{extra}candidates=3 chosen={chosen} tuning_ms=0.1 algorithm={alg}")

    for r in (1, 16):
        point("e7", "dense_n100_s1", "g2", r, 2, 4950)
        densities = ("0.001", "0.01", "0.02", "0.05")
        ratios = (0.5, 2, 2.2, 2.3) if r == 1 else (2.1, 2.2, 2.3)
        for k, (p, ratio) in enumerate(zip(densities, ratios), 1):
            point("e7", f"sparse_n100_p{p}_s1", "g5", r, 2 * ratio, k * 5)
        point("real", "G1", "g2", r, 1, 250)
        point("real", "G1", "g5", r, 0.5, 250)
    point("e7", "sparse_n100_p0.01_s1", "g2", 1, 2.5, 10)
    for prefix in rows:
        row_csv(work / f"{prefix}.csv", RESULTS_COLUMNS_2, rows[prefix])
    row_csv(work / "skipped.csv", g5.SKIP_COLUMNS,
            [dict(n=100, replicas=16, density=0.05, reason="stop_rule")])
    (work / "algorithms.txt").write_text("\n".join(algorithms) + "\n", encoding="utf-8")
    row_csv(work / "micro.csv", g5.micro.MICRO_COLUMNS, micro_rows())
    ncu = []
    for series, name, edges in (("g2", "dense_n100_s1", 4950),
                                ("g5_p0.1", "sparse_n100_p0.1_s1", 490)):
        launch = launches(series[:2])
        if not ncu:
            ncu.append(launch[0])
        ncu.extend(dict(row, series=series, instance=name, replicas=1, edges=edges)
                   for row in launch[1:])
    row_csv(work / "ncu.csv", [*g5.NCU_KEYS, *g5.NCU_COLUMNS, "edges"], ncu)


def invoke(work, cmd, expected=None):
    run = subprocess.run([sys.executable, "-I", "-B", str(PYROOT / "sbmc_g5.py"), *cmd],
                         cwd=work, text=True, capture_output=True)
    if expected is None:
        assert run.returncode == 0, (run.stdout, run.stderr)
    else:
        assert run.returncode == 1 and "sbmc_g5:" in run.stderr, run
        assert expected in run.stderr, run.stderr
    return run.stdout


def with_option(cmd, flag, value):
    out = cmd.copy()
    out[out.index(flag) + 1] = str(value)
    return out


def check_e7(work):
    step_inputs(work)
    inputs = {"steps": "e7.csv", "real": "real.csv", "skipped": "skipped.csv",
              "algorithms": "algorithms.txt", "micro": "micro.csv", "ncu": "ncu.csv",
              "out": "out"}
    cmd = ["e7", *(arg for key, name in inputs.items() for arg in ("--" + key, name))]
    stdout = invoke(work, cmd)
    assert stdout.splitlines()[-1] == "E7_DONE" and "threshold=<0.001" in stdout
    out = work / "out"
    a, b = rows_of(out / "g5_threshold.csv")
    assert a["status"] == "interpolated" and b["status"] == "below_min"
    assert abs(float(a["threshold"]) - math.sqrt(0.001 * 0.01)) < 1e-9
    assert float(a["g2_spread"]) == 1.25
    assert g5.threshold([(0.001, 0.5), (0.01, 1)]) == (None, "above_max")
    assert math.isclose(g5.threshold([(0.001, 1), (0.01, 2)])[0], 0.001)
    assert g5.model_bytes("g5", 100, 1, 5) == 4 * 129 + 50 + 27 * 128
    assert all(row["algorithm"] == "ALG2" and float(row["ratio"]) == 0.5
               for row in rows_of(out / "g5_real.csv"))
    raw = rows_of(out / "g5_ncu.csv")
    assert len(raw) == 2 and raw[1]["edges"] == "490"
    assert float(raw[1]["product_time_us"]) == 9
    assert float(raw[1]["update_time_us"]) == 6 and float(raw[1]["balance_time_us"]) == 7
    assert float(raw[1]["l2_read_bytes"]) == 256
    assert len((out / "analysis.txt").read_text().splitlines()) <= 30
    assert len(list((out / "plots").glob("*.png"))) == 3

    def invalid_csv(key, rows, columns, error):
        name = f"broken_{key}.csv"
        row_csv(work / name, columns, rows)
        invoke(work, with_option(cmd, "--" + key, name), error)

    steps = rows_of(work / "e7.csv")
    invalid_csv("steps", [row for row in steps if not (
        row["instance"] == "dense_n100_s1" and row["replicas"] == "1")],
        RESULTS_COLUMNS_2, "missing dense G2")
    invalid_csv("steps", [dict(steps[0], variant="g5"), *steps[1:]], RESULTS_COLUMNS_2,
                "disagrees with variant")
    broken = work / "broken_algorithms.txt"
    broken.write_text("\n".join((work / "algorithms.txt").read_text().splitlines()[:-1]) + "\n")
    invoke(work, with_option(cmd, "--algorithms", broken.name), "wrong number of algorithm reports")
    invalid_csv("skipped", [dict(n=100, replicas=1, density=0.01, reason="stop_rule")],
                g5.SKIP_COLUMNS, "measured G5 row for skipped density")
    invalid_csv("micro", micro_rows()[:1], g5.micro.MICRO_COLUMNS, "missing point")
    columns = [*g5.NCU_KEYS, *g5.NCU_COLUMNS, "edges"]
    rows = rows_of(work / "ncu.csv")
    invalid_csv("ncu", [{k: v for k, v in row.items() if k != "Kernel Name"} for row in rows],
                [c for c in columns if c != "Kernel Name"], "raw page lacks column 'Kernel Name'")


def batch_rows(name, variant, config, steps, reps, replicas, seed, target, time):
    rows, cuts = [], []
    for rep in range(reps):
        best = [target - (i % 4) * max(1, target // 200) for i in range(replicas)]
        if variant == "g5" and name == "DemoB":
            best.reverse()
        common = dict(timestamp="test", instance=name, variant=variant, algo="dsb",
                      replicas=replicas, steps=steps, rep=rep, seed=seed)
        rows.append(dict(common, schema_version=2, run_tag=config, first_replica=rep * replicas,
                         target=target, best_cut=max(best), n_success=best.count(target),
                         t_run_ms=time + rep, mean_cut=f"{sum(best) / replicas:.3f}"))
        for k, cut in enumerate(best):
            cuts.append(dict(common, schema_version=1, replica=rep * replicas + k, best_cut=cut))
    assert set(JOIN_KEY) <= rows[0].keys()
    return rows, cuts


def tts_config(work, v, names, selection=None):
    definition = f'''
[campaign]
name = "test_{v}"
output = "measure_{v}"
sbmc_run = "sbmc_run"
sbmc_spectrum = "sbmc_spectrum"
replicas = 4
threads = 2
reps = 2
warmup = 1
seed = 1
'''
    for name in names:
        definition += f'''
[[instance]]
id = "{name}"
args = ["--instance", "data/{name}"]
target = 1000
'''
    definition += f'\n[[method]]\nid = "dsb"\nvariant = "{v}"\n'
    if selection is None:
        steps = ", ".join(f"{name} = [21]" for name in names)
        definition += f'f = [0.5]\nc0 = ["sigma"]\nsteps = {{ {steps} }}\n'
    else:
        definition += f'selection = "{selection}"\nsteps = "selected"\n'
    path = work / f"{v}.toml"
    path.write_text(definition, encoding="utf-8")
    return path


def populate_tts(path, work, targets):
    campaign = g5.sc.load_campaign(path)
    for cfg in g5.sc.expand_configs(campaign, work):
        rows, cuts = batch_rows(cfg.instance.id, cfg.variant, cfg.id, cfg.steps, cfg.reps,
                                campaign.replicas, campaign.seed, targets[cfg.instance.id],
                                10 if cfg.variant == "g5" else 20)
        row_csv(work / cfg.results_path(campaign), RESULTS_COLUMNS_2, rows)
        row_csv(work / cfg.replica_path(campaign), REPLICA_COLUMNS, cuts)


def check_tts(work):
    e2 = work / "e2"
    names = ["DemoA", "DemoB"]
    selected, summary = [], []
    config = g5.sc.config_id("dsb", 20, f=0.5, c0="sigma")
    for name in names:
        for method, v, ident, level in (("dsb", "g2", config, 1000), ("sa", "c2", "sa_demo", 995)):
            selected.append(dict(tuning_instance=name, method=method, level_permille=level,
                                 config_id=ident, steps=20, f=0.5, c0_rule="sigma", target=1000))
            for f, p in zip(g5.e2.LEVELS, (0.25, 0.5, 0.75)):
                summary.append(dict(instance=name, method=method, variant=v, config_id=ident,
                                    level_permille=f, target=1000, p_s=p, tts99_ms=30,
                                    tts99_lo_ms=20, tts99_hi_ms=60))
        # F15-R2b: an SA configuration not chosen in E2, faster at 990 and without success at 1000.
        for f, p, t in zip(g5.e2.LEVELS, (0.0, 0.5, 0.9), ("", 40, 12)):
            summary.append(dict(instance=name, method="sa", variant="c2", config_id="sa_fast",
                                level_permille=f, target=1000, p_s=p, tts99_ms=t,
                                tts99_lo_ms=t and t / 2, tts99_hi_ms=t and t * 2))
    row_csv(e2 / "instances.csv", g5.sc.INSTANCE_COLUMNS,
            [dict(instance=name, target=1000) for name in names])
    row_csv(e2 / "selected.csv", g5.e2.SELECTED_COLUMNS, selected)
    row_csv(e2 / "e2_summary.csv", g5.e2.SUMMARY_COLUMNS, summary)
    for v in ("g5", "g2"):
        path = tts_config(work, v, names, "e2/selected.csv")
        populate_tts(path, work, {name: 1000 for name in names})
    cmd = ["tts", "--g5", "g5.toml", "--g2", "g2.toml", "--e2", "e2", "--out", "tts",
           "--bootstrap", "8"]
    stdout = invoke(work, cmd)
    assert stdout.splitlines()[-1] == "TTS_DONE"
    rows = rows_of(work / "tts/g5_tts.csv")
    assert len(rows) == 6
    for row in rows:
        assert row["p_s_g5"] == row["p_s_g2"] and row["repro"] == "1"
        assert int(row["equal_cuts"]) == int(row["instance"] == "DemoA")
        assert math.isclose(float(row["speedup"]), 20.5 / 10.5)
        assert math.isclose(float(row["ratio_sa_g5"]), 30 / float(row["tts99_ms_g5"]))
        assert (row["dsb_level"], row["sa_level"]) == ("1000", "995")
        best_id, best_ms = ("sa_fast", 12) if row["level_permille"] == "990" else ("sa_demo", 30)
        assert row["sa_best_config_id"] == best_id
        assert math.isclose(float(row["ratio_sa_best_g5"]), best_ms / float(row["tts99_ms_g5"]))
    assert (work / "tts/plots/tts_g5.png").is_file()
    shutil.copyfile(work / "g2.toml", work / "original_g2.toml")
    tts_config(work, "g2", names)
    invoke(work, cmd, "disagree on config_id")
    shutil.copyfile(work / "original_g2.toml", work / "g2.toml")
    row_csv(e2 / "e2_summary.csv", g5.e2.SUMMARY_COLUMNS,
            [r for r in summary if not (r["instance"] == "DemoB" and r["method"] == "sa")])
    invoke(work, cmd, "missing SA row for DemoB")


if __name__ == "__main__":
    try:
        import numpy  # noqa: F401
        import matplotlib  # noqa: F401
    except ImportError as exc:
        print(f"G5_VERDICT: SKIP ({exc})")
        sys.exit(77)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", required=True, type=Path)
    workdir = parser.parse_args().workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=workdir) as temporary:
        check_e7(Path(temporary))
        check_tts(Path(temporary))
    print("G5_VERDICT: PASS")
