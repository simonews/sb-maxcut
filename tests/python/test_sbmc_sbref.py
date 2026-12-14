#!/usr/bin/env python3
"""Exercise the reference math and configuration even without the optional CPU packages."""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
import sbmc_sbref as ref  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", type=Path, required=True)
    base = parser.parse_args().workdir.resolve()
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as directory:
        exercise(Path(directory))


def exercise(work):
    path = ROOT / "bench/configs/f18_sbref.toml"
    campaign = ref.sc.load_campaign(path)
    assert ref.settings(path) == (1, 16)
    assert campaign.methods[0].eval_every == 50 and campaign.methods[0].variant == "g6-fp32"
    assert [i.id for i in campaign.instances] == ["G23", "G22"]
    graph = work / "small.rudy"
    graph.write_text("12 5\n1 2 3\n2 1 -1\n3 4 -5\n1 12 1\n5 6 4\n", encoding="ascii")
    n, m, pairs = ref.dw.read_graph(graph)
    q = ref.matrix(n, pairs)
    assert m == 5 and q.shape == (12, 12) and q.dtype == np.float32
    assert np.array_equal(q, q.T) and not q.diagonal().any()
    assert q[0, 1] == 1 and q[2, 3] == -2.5
    spins = np.ones((3, n), dtype=np.int64)
    spins[1, 0] = spins[2, 3] = -1
    assert ref.cuts(spins, pairs) == [0, 3, -5]
    assert ref.cuts([[1, -1]], {(0, 1): 2**32}) == [2**32]
    modules = ref.packages()
    if modules is None:
        proc = subprocess.run([sys.executable, "-I", "-B", str(ROOT / "python/sbmc_sbref.py"),
                               "--root", str(work), "check", str(path), "--notes", "test"],
                              text=True, capture_output=True, timeout=120)
        assert proc.returncode == 0 and not (work / campaign.output).exists(), proc.stderr
        assert proc.stdout.strip() == "SBREF_VERDICT: SKIP (simulated-bifurcation not installed)"
        print(proc.stdout.strip())
    else:
        for setting in ref.SETTINGS:
            values, ms, slope = ref.sample(modules, q, pairs, 8, 40, 1, 1, setting)
            assert len(values) == 8 and all(-5 <= c <= 7 for c in values)
            assert ms > 0 and slope == (0.01 if setting == "default" else 0.25)
    print("SBREF_TEST_VERDICT: PASS")


if __name__ == "__main__":
    main()
