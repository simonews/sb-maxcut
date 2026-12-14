#!/usr/bin/env python3
"""Synthetic E12 analysis in an isolated work directory, without CUDA or laptop results.

Use known copy bandwidth and linear auto times to check log interpolation, the model,
the ten-percent criterion, overlap, panel ratios, G4 ratios and pinned MiB. Check the
CLI, both plot formats, missing files and columns, empty groups, skipped configurations,
duplicate points, invalid timings and crossings outside the sampled range.
"""
import argparse
import contextlib
import csv
import io
import math
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import sbmc_e12 as e  # noqa: E402


def sample():
    def point(g, v, r, t, b=2):
        return dict(group=g, variant=v, replicas=r, ms_per_step=t, buffers=b,
                    n=dict(A=32000, B=80000, C=100000, S=32000)[g],
                    resident="none" if v == "o1" else "-", panel_bytes=256 << 20,
                    pinned_bytes=32000**2, panel_rows=8000, copy_ms=20,
                    status="ok" if t else "skip", panels=4, resident_panels=0)
    for r in (16, 64):
        yield point("A", "g2", r, 39 if r == 16 else None)
        yield point("A", "o1", r, 100 if r == 16 else 170)
        yield dict(point("A", "o1", r, 2.5 * r), resident="auto")
    yield point("S", "o1", 1024, 80)
    yield point("S", "o1", 1024, 60, 3)
    yield point("B", "o1", 64, 500)
    yield dict(point("B", "o1", 64, 250), resident="auto")
    yield point("B", "g4", 64, 125)
    yield dict(point("C", "o1", 1, 520), resident="auto", pinned_bytes=5000 << 20)


def check(root):
    path = root / e.OUTPUT / "e12.csv"
    path.parent.mkdir(parents=True)

    def invoke(expected, rows=None, cols=e.COLUMNS):
        if rows is not None:
            e.sc.write_csv(path, cols, ([x.get(k) for k in cols] for x in rows))
        log = io.StringIO()
        with contextlib.redirect_stderr(log), contextlib.redirect_stdout(log):
            status = e.main(["analyze", "--root", str(root)])
        assert status == expected, log.getvalue()
        return log.getvalue()

    data = list(sample())
    invoke(1)
    invoke(1, data, e.COLUMNS[:-1])
    invoke(1, data[:-1])
    invoke(1, data + data[:1])
    invoke(1, [dict(data[0], ms_per_step="nan")] + data[1:])
    assert "E12_DONE" in invoke(0, data)
    with path.with_name("e12_summary.csv").open() as f:
        a, a2, s, s2, b, c = csv.DictReader(f)
    assert a["t_copy"] == "80.0" and float(a["overlap"]) == 0.8
    assert math.isclose(float(a["rstar"]), 32) and float(a["r10"]) == 64
    assert float(a["model"]) == 32 and float(a["B_GBs"]) == 12.8
    assert a2["t_g2"] == "" and float(s2["ratio_base"]) == 0.75
    assert float(b["gain"]) == 2 and float(b["g4_over_auto"]) == 0.5
    assert float(c["pinned_mib"]) == 5000
    for g in "abs":
        for ext in ("pdf", "png"):
            assert (path.parent / "plots" / f"e12_{g}.{ext}").stat().st_size > 1000
    data[5]["ms_per_step"] = 60
    assert "E12_RSTAR_OUTSIDE_GRID" in invoke(0, data)
    assert e.crossing([(1, 10), (4, 20)], 5) is None
    assert e.crossing([(1, 10), (4, 20)], 20) == 4


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", required=True, type=Path)
    folder = parser.parse_args().workdir
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        check(Path(temp))
    print("E12_TEST: PASS")
