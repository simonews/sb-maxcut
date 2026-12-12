"""Integration checks for WMMA reports, paired layouts and Tile baseline ratios."""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_sbmc_g3 as fixture  # noqa: E402
import sbmc_g3b as analysis  # noqa: E402


def inputs(work):
    work.mkdir(parents=True, exist_ok=True)
    name = "dense_n20000_s1"
    r = 1
    form, single = analysis.FORMS[:2]
    shapes = (form, form + "p", single)
    steps, configs, reports = [], [], []
    for series, shape, t in [("g2", None, 12), ("g3bc", None, 9), ("g3b", None, 6),
                             *[(f"cfg_{s}", s, v) for s, v in zip(shapes, (8, 4, 10))]]:
        forced = shape is not None
        variant = "g3b" if forced else series
        tag = "f14r2_" + series
        for rep in range(3):
            row = fixture.result(tag, variant, "C", r, t, rep)
            row.update(instance=name, n=20000, nnz=199990000)
            (configs if forced else steps).append(row)
        if series != "g2":
            chosen = shape or shapes[1]
            count = 1 if forced else len(analysis.CONFIGS)
            for call in range(1, 5):
                reports.append(f"{tag} {name} R={r} sbmc_run: {variant} call={call} replicas={r} "
                               f"product={analysis.PRODUCTS[variant]} candidates={count} "
                               f"chosen={analysis.CONFIGS.index(chosen)} tuning_ms=0.100 "
                               f"algorithm={chosen}")
    fixture.write_csv(work / "steps.csv", fixture.RESULTS_COLUMNS_2, steps)
    fixture.write_csv(work / "configs.csv", fixture.RESULTS_COLUMNS_2, configs)
    fixture.write_csv(work / "micro.csv", fixture.MICRO_COLUMNS, fixture.campaign()[2])
    (work / "algorithms.txt").write_text("\n".join(reports) + "\n", encoding="utf-8")
    profiles = {("g3bc", r): fixture.launches(["wmma_kernel"]),
                ("g3b", r): fixture.launches([], fused=True),
                ("cfg_" + form, r): fixture.launches([], fused=True)}
    raw = fixture.ncu_rows(profiles=profiles)
    for row in raw[2:]:
        row[1] = name
        if row[6] == fixture.FUSED:
            row[6] = "void wmma_kernel<5, true>(int)"
    fixture.write_ncu(work / "ncu.csv", raw)
    return name


def main(work):
    name = inputs(work)
    out = work / "out"
    cmd = [sys.executable, "-I", "-B", str(fixture.PYROOT / "sbmc_g3b.py"), "analyze"]
    for key in ("steps", "configs", "micro", "algorithms", "ncu"):
        cmd += ["--" + key, str(work / (key + (".txt" if key == "algorithms" else ".csv")))]
    cmd += ["--out", str(out)]
    subprocess.run(cmd, check=True)
    row, = fixture.read_csv(out / "g3b_compare.csv")
    fixture.expect(row, fusion=1.5, total=2)
    assert "t_g2_base" not in row
    layout, = fixture.read_csv(out / "g3b_configs.csv")
    fixture.expect(layout, panel_gain_64x64x64s3=2, match=1)
    assert "panel_gain_64x64x128s2" not in layout
    ncu = fixture.read_csv(out / "g3b_ncu.csv")
    roles = {(v["series"], v["role"]): v for v in ncu}
    fixture.expect(roles["g3bc", "product"], time_us=6)
    fixture.expect(roles["g3b", "step"], time_us=8)
    fixture.expect(roles["cfg_" + analysis.FORMS[0], "step"], time_us=8)
    baseline = work / "baseline.csv"
    fixture.write_csv(baseline, analysis.tile.BASELINE_FIELDS,
                      [dict(instance=name, series=s, n=20000, replicas=1, t_step_us=t)
                       for s, t in zip(("g2", "g3c", "g3"), (10, 18, 30))])
    subprocess.run(cmd + ["--baseline", str(baseline)], check=True)
    row, = fixture.read_csv(out / "g3b_compare.csv")
    fixture.expect(row, noise_g2=10/12, vs_tile_product=2, vs_tile_fused=5)
    assert len((out / "analysis.txt").read_text().splitlines()) <= 24
    assert len(list((out / "plots").glob("*.png"))) == 4

    def invalid(option, filename, content, message):
        path = work / filename
        path.write_text(content, encoding="utf-8")
        args = cmd.copy()
        if option in args:
            args[args.index(option) + 1] = str(path)
        else:
            args.extend([option, str(path)])
        result = subprocess.run(args, text=True, capture_output=True)
        assert result.returncode == 1 and message in result.stderr, result.stderr

    steps = (work / "steps.csv").read_text()
    invalid("--steps", "missing_series.csv",
            "\n".join(line for line in steps.splitlines() if "f14r2_g3bc" not in line),
            "missing series g3bc")
    raw = (work / "ncu.csv").read_text()
    invalid("--ncu", "missing_column.csv", raw.replace("Kernel Name", "unknown", 1),
            "raw page lacks column 'Kernel Name'")
    reports = (work / "algorithms.txt").read_text()
    invalid("--algorithms", "bad_report.txt", reports.replace("chosen=", "chosen=9", 1),
            "disagree")
    invalid("--baseline", "bad_baseline.csv", "instance,n,series,replicas\n",
            "missing column 't_step_us'")


if __name__ == "__main__":
    try:
        import numpy  # noqa: F401
        import matplotlib  # noqa: F401
    except ImportError as exc:
        print(f"G3B_VERDICT: SKIP ({exc})")
        sys.exit(77)
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", required=True, type=Path)
    main(parser.parse_args().workdir)
