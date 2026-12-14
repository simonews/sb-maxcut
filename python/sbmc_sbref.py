#!/usr/bin/env python3
"""sbmc_sbref: the external check of our bSB against the package simulated-bifurcation
(reference document, section 8.4; decision D3 of phase 18). Informational only.

Usage (from the repository root, or with --root):
  python3 python/sbmc_sbref.py check CONFIG --notes TEXT

CONFIG is a campaign (bench/configs/f18_sbref.toml) with the method bsb and exactly one
configuration per instance (rudy files, target none), and a table [sbref] with seed and threads.
Without torch or simulated_bifurcation importable (scripts/setup_python.sh --sbref: torch
2.15.0+cpu and simulated-bifurcation 2.0.0) the tool writes "SBREF_VERDICT: SKIP
(simulated-bifurcation not installed)", writes no file and exits with 0.

For every instance:
- our side: the configuration run by python/sbmc_campaign.py (resumable), the final cuts of rep 0
  from the replica file and t_run_ms / M;
- the package: simulated_bifurcation.minimize(Q, domain="spin", dtype=torch.float32,
  device="cpu", agents=R, max_steps=M, best_only=False, mode="ballistic", heated=False,
  verbose=False, early_stopping=False), with Q = W / 2 dense in float32 (W symmetric, weights of
  a repeated pair added, zero diagonal), so that s^T Q s = sum_{u<v} w_uv s_u s_v; before it
  torch.manual_seed([sbref] seed) and torch.set_num_threads([sbref] threads), reset_env() after.
  Two settings: "default", set_env(time_step=0.1, pressure_slope=0.01), the constants of the
  authors; "scaled", time_step 0.1 and pressure_slope = 1 / (0.1 M), the pressure going from 0 to
  1 in exactly M steps as ours (the two coincide at M = 1000). Our time step is not usable: their
  integrator updates the position before the field and diverges at 0.82, our dt on G1 (all spins
  equal); it is stable up to 0.5 (phase 18). The cuts are computed here in int64 from the
  returned spins (C = sum of w over the edges with different spins); the time per step is the
  wall time of minimize / M (the whole call).
- statistics as python/sbmc_dwave.py (z, D, D_crit), informative: the dynamics differ (order of
  the updates, increasing pressure, initial positions and momenta in [-1, 1]).

Files in the output folder: sbref_check.csv (one row per instance and setting, with the versions
of torch and simulated-bifurcation), final_cuts_<instance>.csv (columns ours, default, scaled),
plots/final_cuts_<instance> (empirical CDFs, PDF and PNG) and the manifest of raw/. Lines on
stdout: "SBREF_VERSIONS ...", "SBREF <instance> <setting>: mean ours=... package=... best
ours=... package=... z=... D=... D_crit=... ms_per_step ours=... package=...", then
"SBREF_VERDICT: INFO". Exit status 0 (also for any difference), 1 error in the data or in
sbmc_run, 2 error of the command line or of the configuration; messages on stderr start with
"sbmc_sbref: ". Standard library, NumPy and matplotlib; torch and simulated_bifurcation only
inside packages() and sample().
"""
from __future__ import annotations

import statistics
import sys
import time
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sbmc_campaign as sc  # noqa: E402
import sbmc_dwave as dw  # noqa: E402
import sbmc_e2 as e2  # noqa: E402

PROG = "sbmc_sbref"
SETTINGS = ("default", "scaled")
COLUMNS = ["instance", "setting", "steps", "replicas", "eval_every", "seed", "threads",
           "time_step", "pressure_slope", "mean_ours", "mean_package", "best_ours",
           "best_package", "z", "D", "D_crit", "ms_per_step_ours", "ms_per_step_package",
           "torch_version", "simulated_bifurcation_version"]


def settings(path):
    with path.open("rb") as handle:
        table = tomllib.load(handle).get("sbref")
    check = sc._Checker(path, "[sbref]", table)
    check.keys(["seed", "threads"])
    return check.integer("seed", 0), check.integer("threads", 1)


def packages():
    try:
        import torch
        import simulated_bifurcation as sb
    except (ImportError, OSError):
        return None
    return torch, sb


def matrix(n, pairs):
    """The symmetric Q of the spin objective. read_graph has already summed duplicates."""
    import numpy as np

    q = np.zeros((n, n), dtype=np.float32)
    for (u, v), w in pairs.items():
        q[u, v] = q[v, u] = w / 2
    return q


def cuts(spins, pairs):
    """One exact weighted cut per row. Avoid allocating an agents-by-edges tensor."""
    import numpy as np

    s = np.asarray(spins)
    if s.ndim != 2 or not np.all((s == 1) | (s == -1)):
        raise sc.DataError("invalid spin matrix returned by simulated-bifurcation")
    out = np.zeros(s.shape[0], dtype=np.int64)
    for (u, v), w in pairs.items():
        out += np.int64(w) * (s[:, u] != s[:, v])
    return out.tolist()


def sample(modules, q, pairs, agents, steps, seed, threads, setting):
    torch, sb = modules
    slope = 0.01 if setting == "default" else 1 / (0.1 * steps)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    tensor = torch.from_numpy(q.copy())
    try:
        sb.set_env(time_step=0.1, pressure_slope=slope)
        start = time.perf_counter()
        spins, _ = sb.minimize(tensor, domain="spin", dtype=torch.float32, device="cpu",
                               agents=agents, max_steps=steps, best_only=False, mode="ballistic",
                               heated=False, verbose=False, early_stopping=False)
        elapsed = (time.perf_counter() - start) * 1000 / steps
    finally:
        sb.reset_env()
    s = spins.detach().cpu().numpy()
    if s.shape != (agents, len(q)):
        if s.shape != (len(q), agents):
            raise sc.DataError(f"unexpected spin matrix shape {s.shape}")
        s = s.T
    return cuts(s, pairs), elapsed, slope


def plot(stem, name, samples):
    plt = e2.pyplot()
    fig, ax = plt.subplots(figsize=e2.FIGURE_SIZE)
    for label, series in samples.items():
        x = sorted(series)
        ax.step(x, [(i + 1) / len(x) for i in range(len(x))], where="post", label=label)
    ax.set(title=f"{name} ballistic final cuts", xlabel="Final cut", ylabel="Empirical CDF")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    e2.save_figure(fig, stem)


def check(campaign, root, notes):
    modules = packages()
    if modules is None:
        print("SBREF_VERDICT: SKIP (simulated-bifurcation not installed)")
        return sc.EXIT_OK
    seed, threads = settings(campaign.path)
    configs = sc.expand_configs(campaign, root)
    if (campaign.stages or campaign.series or campaign.replicas < 2
            or any(c.method != "bsb" for c in configs)):
        raise sc.UsageError("expected a bSB grid with at least two replicas and no stages")
    for instance in campaign.instances:
        if (instance.target != "none" or instance.dense
                or sum(c.instance.id == instance.id for c in configs) != 1):
            raise sc.UsageError(f"{instance.id}: expected one rudy configuration with target none")
    status = sc.run_campaign(campaign, root, notes, None, False)
    if status != sc.EXIT_OK:
        return status
    versions = [module.__version__ for module in modules]
    print(f"SBREF_VERSIONS torch={versions[0]} simulated-bifurcation={versions[1]}")
    out, rows = root / campaign.output, []
    agents = campaign.replicas
    for c in configs:
        name = c.instance.id
        n, _, pairs = dw.read_graph(root / c.instance.file)
        q = matrix(n, pairs)
        ours, ms = dw.our_cuts(c, campaign, root)
        if len(ours) != agents:
            raise sc.DataError(f"{name}: wrong replica count for rep 0")
        ours_ms = ms / c.steps
        samples = {"ours": ours}
        for setting in SETTINGS:
            other, package_ms, slope = sample(modules, q, pairs, agents, c.steps, seed, threads,
                                              setting)
            samples[setting] = other
            a, b = statistics.mean(ours), statistics.mean(other)
            z, d = dw.z_score(ours, other), dw.ks_statistic(ours, other)
            crit = dw.ks_critical(agents, agents)
            rows.append([name, setting, c.steps, agents, c.eval_every, seed, threads, 0.1, slope,
                         a, b, max(ours), max(other), z, d, crit, ours_ms, package_ms, *versions])
            print(f"SBREF {name} {setting}: mean ours={a:.6f} package={b:.6f} "
                  f"best ours={max(ours)} package={max(other)} z={z:.6g} D={d:.6g} "
                  f"D_crit={crit:.6g} ms_per_step ours={ours_ms:.6g} package={package_ms:.6g}")
        sc.write_csv(out / f"final_cuts_{name}.csv", list(samples), zip(*samples.values()))
        plot(out / "plots" / f"final_cuts_{name}", name, samples)
    sc.write_csv(out / "sbref_check.csv", COLUMNS, rows)
    sc.write_manifest(campaign, root)
    print("SBREF_VERDICT: INFO")
    return sc.EXIT_OK


def main(argv=None):
    parser = e2.Parser(prog=PROG, description="External check of ballistic simulated bifurcation.")
    parser.add_argument("--root", type=Path, default=Path("."))
    cmd = parser.add_subparsers(dest="command", required=True).add_parser("check")
    cmd.add_argument("config", type=Path)
    cmd.add_argument("--notes", required=True)
    try:
        args = parser.parse_args(argv)
        if not args.notes or "\n" in args.notes or "\r" in args.notes:
            raise sc.UsageError("--notes must be one non-empty line")
        root = args.root.resolve()
        return check(sc.load_campaign(root / args.config), root, args.notes)
    except sc.UsageError as error:
        print(f"{PROG}: {error}", file=sys.stderr)
        return sc.EXIT_USAGE
    except (sc.DataError, OSError, KeyError, ValueError, RuntimeError, TypeError) as error:
        print(f"{PROG}: {error}", file=sys.stderr)
        return sc.EXIT_DATA


if __name__ == "__main__":
    sys.exit(main())
