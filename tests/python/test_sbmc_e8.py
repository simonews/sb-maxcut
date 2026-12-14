#!/usr/bin/env python3
"""E8 synthetic schema-2 campaigns, including a graph without a common level."""
import argparse
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tests/python")]
import sbmc_campaign as sc  # noqa: E402
import sbmc_e2 as e2  # noqa: E402
import sbmc_e8 as e8  # noqa: E402
from test_sbmc_e2 import read, write_config  # noqa: E402


def fixtures(work):
    out = work / e8.OUTPUT
    pairs = [("G23", "G22"), ("G58", "G63"), ("G60", "G55")]
    sc.write_csv(work / "data/best_known.csv", ["instance", "best_known"],
                 [[name, 200] for _, name in pairs])
    tune, old = [], []
    for src, dst in pairs:
        for method in ("bsb", "dsb", "sa"):
            tag = f"{method}_f1.0_csigma_M1000" if method != "sa" else "sa_a1.0_b2.0_S1000"
            values = [src, dst, method, 995, tag, "", "", "1.0", "sigma", 1000,
                      0.5, 0.2, 0.8, 10, 20, 10, 50, 15, 35, 200, "best_known"]
            (tune if method == "bsb" else old).append(values)
    sc.write_csv(out / "tune/selected.csv", e2.SELECTED_COLUMNS, tune)
    sc.write_csv(work / "results/f11/e2/selected.csv", e2.SELECTED_COLUMNS, old)
    folder = work / "bench/configs"
    folder.mkdir(parents=True)
    for p in e8.PRECISIONS:
        path = folder / f"f18_e8_{p}.toml"
        spec = (ROOT / "bench/configs" / path.name).read_text()
        path.write_text(spec.replace("1024", "4").replace("reps = 5", "reps = 2"))
        campaign = sc.load_campaign(path)
        for c in sc.expand_configs(campaign, work):
            best = 200
            if p == "bf16":
                best = {"G22": 199, "G63": 200, "G55": 196}[c.instance.id]
            values = [best, 198, 195, 191] if best >= 198 else [196] * 4
            times = [10., 30.] if p == "fp32" else [5., 15.]
            write_config(sc, work / campaign.output, c.instance.id, c.id, c.steps, times,
                         [values, values], 200, 1, method="bsb", variant=c.variant)
    sc.write_csv(out / "timing/timing.csv", e8.TIMING[:5],
                 [[n, v, r, r * t, "test"] for n in (8000, 20000) for v in e8.WIDTH
                  for r in (1, 4, 16, 64, 256, 1024, 2048) for t in (0.25, 0.75)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", type=Path, required=True)
    base = parser.parse_args().workdir.resolve()
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as directory:
        exercise(Path(directory))


def exercise(work):
    d, lo, hi = e8.newcombe(0.6, 0.3, 0.8, 0.4, 0.3, 0.8)
    assert math.isclose(d, 0.2) and math.isclose(lo, -0.3)
    assert math.isclose(hi, 0.2 + math.sqrt(0.05))
    assert e8.ops_per_s(129, 5, 10) == 2 * 256**2 * 500
    for v, width in (("g1", 4), ("g6-tf32", 4), ("g6-bf16", 2), ("g2", 1)):
        assert e8.bandwidth(8000, v, 2) == width * 8064**2 * 500
    fixtures(work)
    cmd = [sys.executable, "-I", "-B", str(ROOT / "python/sbmc_e8.py"), "analyze",
           "--root", str(work)]
    bad = subprocess.run(cmd + ["--bootstrap", "20"], capture_output=True)
    assert bad.returncode == 2
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    assert run.returncode == 0 and run.stdout.strip().endswith("E8_DONE"), run.stderr
    assert "E8 G55 bf16 level=none" in run.stdout
    out = work / e8.OUTPUT
    summary = read(out / "e8_summary.csv")
    comparison = read(out / "e8_compare.csv")
    assert len(summary) == len(comparison) == 36
    assert summary[0]["successes"] == "2" and summary[0]["tts99_boot_lo_ms"]
    assert float(summary[0]["ms_per_step"]) == 0.02
    common = [(r["instance"], r["level_permille"]) for r in comparison if r["common_level"] == "1"]
    assert common == [("G22", "995")] * 4 + [("G63", "1000")] * 4
    bf = next(r for r in comparison if r["precision"] == "bf16")
    assert bf["tts99_ratio"] == "" and float(bf["delta_p_s"]) == -0.25
    assert float(bf["speedup_vs_fp32"]) == 2 and float(bf["D"]) == 0.25
    assert float(comparison[3]["tts99_ratio"]) == 0.5
    tuned = read(out / "e8_bsb_dsb.csv")
    assert len(tuned) == 3 and tuned[0]["sa_tts99_ms"] == "20"
    times = read(out / "e8_timing.csv")
    assert len(times) == 84 and float(times[0]["ms_per_step"]) == 0.5
    assert all(bool(r["bandwidth_B_s"]) == (r["R"] == "1") for r in times)
    for stem in ("p_s", "tts99", "timing"):
        for ext in ("pdf", "png"):
            assert (out / f"plots/{stem}.{ext}").stat().st_size > 1000
    print("E8_VERDICT: PASS")


if __name__ == "__main__":
    main()
