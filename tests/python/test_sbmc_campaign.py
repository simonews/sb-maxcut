#!/usr/bin/env python3
"""python/sbmc_campaign.py, the runner of the campaigns (F07-C3, sections 5.2 and 5.7).

Run by CTest from the repository root as:
  <python> -I -B test_sbmc_campaign.py --pyroot <root>/python --root <root>
           --sbmc-run <sbmc_run> --sbmc-spectrum <sbmc_spectrum> --workdir <build>/tests/campaign
Checks (reference values of cldArchitect, verifica/f07/c3_ref.py; floats with a relative
tolerance of 1e-12):
1. scales: h and w of four_nodes.rudy, torus_4x6_pm1.rudy, sparse_24_unit.rudy,
   weighted_isolated_13.rudy, data/gset/G2, G12, G15 and of --dense 200; beta0 of G12 with a 0.5
   (0.25) and of G2 with a 1 (0.1444278629379538) in the commands of --dry-run;
2. validation: wrong configurations, including an empty steps table and dSB variant c3:
   exit status 2, a message that starts with "sbmc_campaign: " and names the file, no file written;
3. --dry-run on torus_4x6_pm1.rudy with sa 2 x 2 x 2 and dsb 2 x 2 x 2: 16 lines "run: ..." in
   the order of section 5.2 with the expected parameters, nothing written; a grid with G2 and
   an omitted SA instance retains the instance and method order;
4. real runs with sbmc_run (R 8, 2 threads, 2 repetitions, no warm-up, S and M 10 and 20) on
   sparse_24_unit.rudy: 4 complete configurations, instances.csv with the expected row; a second
   run: every configuration "skip"; after truncating the last row of a results file and removing
   a replica file, a third run repeats only those two configurations; MANIFEST.sha256 equal to
   the SHA-256 of the files of raw/ (and its copy raw_manifest.sha256); status: 4 done;
5. failure: an instance id that is not in data/best_known.csv with the target best-known: exit
   status 1, the second configuration not started, one line "fail" in the log;
6. family and selection (F21-C1): the key family as a string or as an array of distinct ids,
   five wrong forms (exit status 2), the column family of instances.csv with ids joined by ";",
   and the choice of the row of a selection by _selected_row: the evaluation instance first, then
   the equal rows of the tuning instance, else an error with the count.
7. several methods of the same algorithm (F21-C2): the keys algo, selection as an array,
   replicas (an integer or an array with the suffix _R<R>), reps, warmup, instances and compare of
   [[method]]: 28 wrong forms (exit status 2), the commands, ids and result paths of --dry-run, the
   order of the configurations, the selection among several files (exactly one file gives the
   row; three errors of exit status 1), a real run with sbmc_run (resumed, one configuration
   repeated) and the status estimate with several numbers of replicas.
The files go to --workdir only (a folder of the build tree, emptied first).

Exit status: 0 passed, 1 failed, 77 when the executables are missing. The last line is
"CAMPAIGN_VERDICT: PASS", "CAMPAIGN_VERDICT: FAIL" or "CAMPAIGN_VERDICT: SKIP".
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import platform
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

EXIT_PASS, EXIT_FAIL, EXIT_SKIP = 0, 1, 77
TOLERANCE = 1e-12
SCALES = {  # file (relative to the root) -> (h, w)
    "tests/data/four_nodes.rudy": (1.5811388300841898, 1),
    "tests/data/torus_4x6_pm1.rudy": (2.0, 1),
    "tests/data/sparse_24_unit.rudy": (2.0, 1),
    "tests/data/weighted_isolated_13.rudy": (1883467753.9321375, 1),
    "data/gset/G2": (6.923871749245504, 1),
    "data/gset/G12": (2.0, 1),
    "data/gset/G15": (3.413575837739657, 1),
}
DENSE_200 = (14.106735979665885, 1)
# sparse_24_unit.rudy with 100 iterations (F07-C2, section 5.7).
SPARSE_24 = {"lambda_min": -4.359170003893492, "lambda_max": 3.121268901575628,
             "dt_auto": 1.1418973, "c0_lambda": 0.32038254}


class Report:
    def __init__(self) -> None:
        self.failures = 0

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        print(f"CAMPAIGN {name}: {'PASS' if ok else 'FAIL'}" + (f" ({detail})" if detail else ""))
        if not ok:
            self.failures += 1


def stderr_of(process):
    """Ignore only the two known Kaggle sitecustomize diagnostic lines."""
    ignored = {"Error in sitecustomize; set PYTHONVERBOSE for traceback:",
               "ModuleNotFoundError: No module named 'wrapt'"}
    return "".join(line for line in process.stderr.splitlines(keepends=True)
                   if line.strip() not in ignored)


def close(a: float, b: float) -> bool:
    return abs(a - b) <= TOLERANCE * max(abs(a), abs(b))


def campaign_text(name: str, output: Path, tools: dict[str, str], instances: str, methods: str,
                  replicas: int = 8, extra: str = "") -> str:
    return (f'[campaign]\nname = "{name}"\noutput = "{output}"\nsbmc_run = "{tools["run"]}"\n'
            f'sbmc_spectrum = "{tools["spectrum"]}"\nreplicas = {replicas}\nthreads = 2\n'
            f"reps = 2\nwarmup = 0\nseed = 1\n{extra}\n{instances}\n{methods}\n")


def instance_text(instance_id: str, path: Path, target: str = "40", family: str = "") -> str:
    """The family is one id, or a TOML array written as it is (a value that starts with "[")."""
    text = f'[[instance]]\nid = "{instance_id}"\nargs = ["--instance", "{path}"]\n'
    text += f"target = {target}\n"
    if family:
        text += f"family = {family}\n" if family.startswith("[") else f'family = "{family}"\n'
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description="Checks of python/sbmc_campaign.py.")
    parser.add_argument("--pyroot", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--sbmc-run", required=True)
    parser.add_argument("--sbmc-spectrum", required=True)
    parser.add_argument("--workdir", required=True)
    args = parser.parse_args()
    print(f"python: {platform.python_version()} ({sys.executable})")
    root = Path(args.root).resolve()
    tools = {"run": str(Path(args.sbmc_run).resolve()),
             "spectrum": str(Path(args.sbmc_spectrum).resolve())}
    tool = Path(args.pyroot).resolve() / "sbmc_campaign.py"
    missing = [p for p in (tools["run"], tools["spectrum"], str(tool)) if not Path(p).exists()]
    if missing:
        print(f"missing: {', '.join(missing)}")
        print("CAMPAIGN_VERDICT: SKIP")
        return EXIT_SKIP
    sys.path.insert(0, str(Path(args.pyroot).resolve()))
    import sbmc_campaign as sc

    work = Path(args.workdir).resolve()
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    report = Report()

    def run(*arguments: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-I", "-B", str(tool), "--root", str(root),
                               *arguments], capture_output=True, text=True, check=False,
                              timeout=600)

    # 1. Scales, then beta0 in the commands of --dry-run.
    for name, (h, w) in SCALES.items():
        _, _, got_h, got_w = sc.rudy_scales(root / name)
        report.check(f"scales of {name}", close(got_h, h) and got_w == w,
                     f"h {got_h!r} (expected {h!r}), w {got_w} (expected {w})")
    dense = sc.Instance("dense_n200_s1", ("--dense", "200", "--instance-seed", "1"), "none", (),
                        None)
    got = sc.instance_scales(dense, root)
    report.check("scales of --dense 200", close(got[0], DENSE_200[0]) and got[1] == DENSE_200[1],
                 f"h {got[0]!r}, w {got[1]}")
    toml = work / "beta.toml"
    toml.write_text(campaign_text(
        "beta", work / "beta_out", tools,
        instance_text("G12", root / "data/gset/G12", '"best-known"')
        + instance_text("G2", root / "data/gset/G2", '"best-known"'),
        '[[method]]\nid = "sa"\nvariant = "c2"\na = [0.5, 1.0]\nb = [2.0]\n'
        "steps = { G12 = [10], G2 = [10] }\n"), encoding="utf-8")
    result = run("run", str(toml), "--notes", "beta", "--dry-run")
    lines = [shlex.split(line[len("run: "):]) for line in result.stdout.splitlines()]
    beta0 = {(words[words.index("--name") + 1], words[words.index("--tag") + 1]):
             float(words[words.index("--beta0") + 1]) for words in lines}
    ok = (result.returncode == 0 and len(lines) == 4
          and close(beta0.get(("G12", "sa_a0.5_b2.0_S10"), 0), 0.25)
          and close(beta0.get(("G2", "sa_a1.0_b2.0_S10"), 0), 0.1444278629379538))
    report.check("beta0 of G12 with a 0.5 and of G2 with a 1 in --dry-run", ok,
                 f"exit {result.returncode}, {beta0}")

    # 2. Validation: exit status 2, no file written.
    base_instance = instance_text("fx", root / "tests/data/torus_4x6_pm1.rudy")
    sa = '[[method]]\nid = "sa"\nvariant = "c2"\na = [1.0]\nb = [2.0]\nsteps = { fx = [10] }\n'
    dsb = '[[method]]\nid = "dsb"\nvariant = "g2"\nf = [1.0]\nc0 = ["sigma"]\n'
    bsb = dsb.replace('"dsb"', '"bsb"').replace('"g2"', '"g6-fp16"') + 'steps = { fx = [10] }\n'
    cases = {
        "missing eval_every": (base_instance, bsb, "", ""),
        "negative eval_every": (base_instance, bsb + "eval_every = -1\n", "", ""),
        "boolean eval_every": (base_instance, bsb + "eval_every = true\n", "", ""),
        "dsb eval_every": (base_instance, dsb + "steps = { fx = [5] }\neval_every = 0\n", "", ""),
        "sa eval_every": (base_instance, sa + "eval_every = 0\n", "", ""),
        "unknown key": (base_instance, sa, "", "x = 1"),
        "missing key": (base_instance, sa, "", "DROP seed"),
        "wrong type": (base_instance, sa.replace("a = [1.0]", 'a = ["1"]'), "", ""),
        "a <= 0": (base_instance, sa.replace("a = [1.0]", "a = [0.0]"), "", ""),
        "empty steps": (base_instance, sa.replace("fx = [10]", "fx = []"), "", ""),
        "empty steps table": (base_instance, dsb + "steps = {}\n", "", ""),
        "invalid dSB variant": (base_instance, dsb.replace('"g2"', '"c3"')
                                + "steps = { fx = [10] }\n", "", ""),
        "repeated configuration id": (base_instance, sa.replace("a = [1.0]", "a = [1.0, 1.0]"),
                                      "", ""),
        "unknown method": (base_instance, sa.replace('id = "sa"', 'id = "xyz"'), "", ""),
        "variant of another method": (base_instance, sa.replace('"c2"', '"c1"'), "", ""),
        "unknown target": (base_instance.replace("target = 40", 'target = "best"'), sa, "", ""),
        "empty family array": (base_instance + "family = []\n", sa, "", ""),
        "repeated family id": (base_instance + 'family = ["fa", "fa"]\n', sa, "", ""),
        "family element not a string": (base_instance + 'family = ["fa", 3]\n', sa, "", ""),
        "family of the wrong type": (base_instance + "family = 3\n", sa, "", ""),
        "family id not valid": (base_instance + 'family = ["fa", "b c"]\n', sa, "", ""),
        "stage called grid": (base_instance, sa, '[[stage]]\nname = "grid"\ninstance = "fx"\n'
                              'runs = [ { method = "sa", a = 1.0, b = 2.0, steps = 5 } ]\n', ""),
        "best-found without a stage": (base_instance.replace("target = 40",
                                                             'target = "best-found"'), sa, "", ""),
        "repeated instance id": (base_instance + base_instance, sa, "", ""),
    }
    ref = sa.replace('id = "sa"', 'id = "ref"')  # F21-C2: a method with a free id
    both = base_instance + instance_text("fy", root / "tests/data/torus_4x6_pm1.rudy")
    fragments = {"invalid dSB variant": "allowed: c1, c4, g1, g2, g4, g5, g9"}
    for name, (instances, methods, fragment) in {
            "unknown algo": (base_instance, ref + 'algo = "xyz"\n', "unknown algorithm"),
            "algo not a string": (base_instance, ref + "algo = 3\n", "unknown algorithm"),
            "free id without algo": (base_instance, ref, "another id with the key 'algo'"),
            "free id with a bad form": (base_instance, sa.replace('id = "sa"', 'id = "Ref-1"')
                                        + 'algo = "sa"\n', "does not match"),
            "algo dsb with the keys of sa": (base_instance, ref + 'algo = "dsb"\n',
                                             "unknown key 'a'"),
            "variant of another algo": (base_instance, dsb.replace('id = "dsb"', 'id = "ref"')
                                        .replace('"g2"', '"c2"') + 'algo = "dsb"\n'
                                        "steps = { fx = [5] }\n", "is invalid for dsb"),
            "repeated method id": (base_instance, ref + 'algo = "sa"\n'
                                   + dsb.replace('id = "dsb"', 'id = "ref"')
                                   + 'algo = "dsb"\nsteps = { fx = [5] }\n', "repeated method"),
            "replicas zero": (base_instance, sa + "replicas = 0\n", "must be >= 1"),
            "replicas empty array": (base_instance, sa + "replicas = []\n", "non-empty array"),
            "replicas repeated": (base_instance, sa + "replicas = [4, 4]\n", "repeated value 4"),
            "replicas boolean": (base_instance, sa + "replicas = true\n", "expected an integer"),
            "replicas array with a float": (base_instance, sa + "replicas = [4, 8.0]\n",
                                            "not an integer >= 1"),
            "reps zero": (base_instance, sa + "reps = 0\n", "must be >= 1"),
            "reps a float": (base_instance, sa + "reps = 2.5\n", "expected an integer"),
            "warmup negative": (base_instance, sa + "warmup = -1\n", "must be >= 0"),
            "instances empty": (base_instance, sa + "instances = []\n", "non-empty array"),
            "instances unknown id": (base_instance, sa + 'instances = ["zz"]\n',
                                     "'zz' is not the id of an instance"),
            "instances repeated": (base_instance, sa + 'instances = ["fx", "fx"]\n',
                                   "repeated value 'fx'"),
            "steps outside instances": (both, sa.replace("fx = [10]", "fx = [10], fy = [10]")
                                        + 'instances = ["fx"]\n', "'fy' is not the id"),
            "compare unknown method": (base_instance, sa + 'compare = "nope"\n',
                                       "'nope' is not among the [[method]] tables"),
            "compare itself": (base_instance, sa + 'compare = "sa"\n', "the method itself"),
            "compare another algo": (base_instance, sa + 'compare = "dsb"\n' + dsb
                                     + "steps = { fx = [5] }\n", "runs dsb, not sa"),
            "compare empty array": (base_instance, sa + "compare = []\n", "non-empty array"),
            "compare element not a string": (base_instance, sa + "compare = [3]\n",
                                             "non-empty strings"),
            "compare repeated": (base_instance, sa + 'compare = ["a", "a"]\n',
                                 "repeated value 'a'"),
            "selection empty array": (base_instance, '[[method]]\nid = "sa"\nvariant = "c2"\n'
                                      'selection = []\nsteps = "selected"\n', "non-empty array"),
            "selection element not a string": (
                base_instance, '[[method]]\nid = "sa"\nvariant = "c2"\nselection = [3]\n'
                'steps = "selected"\n', "non-empty strings"),
            "selection repeated": (
                base_instance, '[[method]]\nid = "sa"\nvariant = "c2"\n'
                'selection = ["x.csv", "x.csv"]\nsteps = "selected"\n', "repeated value"),
    }.items():
        cases[name] = (instances, methods, "", "")
        fragments[name] = fragment
    for k, (name, (instances, methods, stages, campaign_change)) in enumerate(cases.items()):
        output = work / f"bad_{k}"
        text = campaign_text("bad", output, tools, instances, methods + stages)
        if campaign_change == "x = 1":
            text = text.replace("seed = 1\n", "seed = 1\nx = 1\n", 1)
        elif campaign_change == "DROP seed":
            text = text.replace("seed = 1\n", "", 1)
        path = work / f"bad_{k}.toml"
        path.write_text(text, encoding="utf-8")
        result = run("run", str(path), "--notes", "bad")
        first = stderr_of(result).strip().splitlines()[0:1]
        ok = (result.returncode == 2 and bool(first) and first[0].startswith("sbmc_campaign: ")
              and str(path) in first[0] and not output.exists() and result.stdout == "")
        if name in fragments:
            ok = ok and fragments[name] in first[0]
        report.check(f"validation, {name}: exit 2, no file", ok,
                     f"exit {result.returncode}: {first}")

    selection = work / "bsb.csv"
    selection.write_text("tuning_instance,evaluation_instance,method,config_id,a,b,f,c0_rule,"
                         "steps\nfy,fx,bsb,bsb_f0.5_clambda_M20,,,0.5,lambda,20\n")
    selected = ('[[method]]\nid = "bsb"\nvariant = "c1"\neval_every = 0\n'
                f'selection = "{selection}"\nsteps = "selected"\n')
    stage = ('[[stage]]\nname = "start"\ninstance = "fx"\n'
             'runs = [{method="bsb", f=0.25, c0="sigma", steps=5}]\n')
    for name, spec, variant, every, ids in (
            ("grid", bsb + "eval_every = 50\n" + stage, "g6-fp16", 50,
             ["start_bsb_f0.25_csigma_M5", "bsb_f1.0_csigma_M10"]),
            ("selection", selected, "c1", 0, ["bsb_f0.5_clambda_M20"])):
        path = work / f"bsb_{name}.toml"
        path.write_text(campaign_text("ballistic", work / "ballistic", tools, base_instance, spec))
        result = run("run", str(path), "--dry-run", "--notes", "bsb")
        commands = [shlex.split(line[5:]) for line in result.stdout.splitlines()]
        ok = result.returncode == 0 and len(commands) == len(ids)
        for args_run, tag in zip(commands, ids):
            point = tag.removeprefix("start_").split("_")
            params = ["--algo", "bsb", "--variant", variant, "--steps", point[3][1:],
                      "--dt", "auto", "--dt-factor", point[1][1:], "--c0",
                      "auto" if "sigma" in tag else "lambda", "--eval-every", str(every)]
            start = args_run.index("--algo")
            ok = (ok and args_run[start:start + len(params)] == params
                  and args_run[args_run.index("--tag") + 1] == tag)
        report.check(f"bsb {name} commands and ids", ok, result.stderr or result.stdout)

    c4 = work / "c4.toml"
    dense = instance_text("fx", root / "tests/data/four_nodes.rudy")
    method = dsb.replace('"g2"', '"c4"') + "steps = { fx = [10] }\n"
    c4.write_text(campaign_text("c4", output, tools, dense, method))
    result = run("run", str(c4), "--dry-run", "--notes", "c4")
    report.check("C4 command", result.returncode == 0 and
                 "--algo dsb --variant c4 --steps 10 --dt auto" in result.stdout and
                 "--replicas 8 --threads 2" in result.stdout, result.stderr or result.stdout)

    g9 = work / "g9.toml"
    dense = instance_text("fx", root / "tests/data/four_nodes.rudy")
    method = dsb.replace('"g2"', '"g9"') + "steps = { fx = [10] }\n"
    g9.write_text(campaign_text("g9", output, tools, dense, method))
    result = run("run", str(g9), "--dry-run", "--notes", "g9")
    report.check("G9 command", result.returncode == 0 and
                 "--algo dsb --variant g9 --steps 10 --dt auto" in result.stdout and
                 "--replicas 8 --threads 2" in result.stdout, result.stderr or result.stdout)

    g4 = work / "g4.toml"  # F21-C2: G4 with the default encoding of sbmc_run (auto)
    method = dsb.replace('"g2"', '"g4"') + "steps = { fx = [10] }\n"
    g4.write_text(campaign_text("g4", output, tools, dense, method))
    result = run("run", str(g4), "--dry-run", "--notes", "g4")
    report.check("G4 command", result.returncode == 0 and
                 "--algo dsb --variant g4 --steps 10 --dt auto" in result.stdout and
                 "--bit-encoding" not in result.stdout and
                 "--replicas 8 --threads 2" in result.stdout, result.stderr or result.stdout)

    g8 = work / "g8.toml"
    g8.write_text(campaign_text("g8", output, tools, base_instance, sa.replace('"c2"', '"g8"')))
    result = run("run", str(g8), "--dry-run", "--notes", "g8")
    report.check("G8 command", result.returncode == 0 and
                 "--algo sa --variant g8 --sweeps 10 --beta0 0.5 --beta1 2.0 "
                 "--replicas 8 --threads 2" in result.stdout, result.stderr or result.stdout)

    # 3. --dry-run: 16 lines in the order of section 5.2.
    output = work / "dry_out"
    toml = work / "dry.toml"
    toml.write_text(campaign_text(
        "dry", output, tools, base_instance,
        '[[method]]\nid = "sa"\nvariant = "c2"\na = [1.0, 2.0]\nb = [2.0, 3.0]\n'
        "steps = { fx = [10, 20] }\n"
        '[[method]]\nid = "dsb"\nvariant = "c1"\nf = [0.5, 1.0]\nc0 = ["sigma", "lambda"]\n'
        "steps = { fx = [10, 20] }\n"), encoding="utf-8")
    result = run("run", str(toml), "--notes", "dry run", "--dry-run")
    lines = result.stdout.splitlines()
    expected = []
    for a in (1.0, 2.0):
        for b in (2.0, 3.0):
            for s in (10, 20):
                expected.append((f"sa_a{a!r}_b{b!r}_S{s}",
                                 ["--algo", "sa", "--variant", "c2", "--sweeps", str(s),
                                  "--beta0", repr(a / 2.0), "--beta1", repr(b)]))
    for f in (0.5, 1.0):
        for c0, value in (("sigma", "auto"), ("lambda", "lambda")):
            for m in (10, 20):
                expected.append((f"dsb_f{f!r}_c{c0}_M{m}",
                                 ["--algo", "dsb", "--variant", "c1", "--steps", str(m), "--dt",
                                  "auto", "--dt-factor", repr(f), "--c0", value]))
    wrong = []
    for k, (config, parameters) in enumerate(expected):
        if k >= len(lines) or not lines[k].startswith("run: "):
            wrong.append(f"line {k + 1} missing")
            continue
        words = shlex.split(lines[k][len("run: "):])
        tail = ["--replicas", "8", "--threads", "2", "--seed", "1", "--reps", "2", "--warmup",
                "0", "--target", "40", "--notes", "dry run", "--tag", config]
        method = config.split("_")[0]
        want = ([tools["run"], "--instance", str(root / "tests/data/torus_4x6_pm1.rudy"), "--name",
                 "fx"] + parameters + tail
                + ["--out", f"{output}/fx/{method}/{config}.csv", "--replica-out",
                   f"{output}/raw/fx/{method}/{config}_replicas.csv"])
        if words != want:
            wrong.append(f"line {k + 1}: {lines[k]}")
    report.check("--dry-run: 16 lines in the order of section 5.2, with --beta0 1.0 for a 2",
                 result.returncode == 0 and len(lines) == 16 and not wrong
                 and "--beta0 1.0 " in lines[4] and not output.exists(),
                 f"exit {result.returncode}, {len(lines)} lines; " + "; ".join(wrong[:3]))

    toml = work / "gpu_grid.toml"
    instance_file = root / "tests/data/torus_4x6_pm1.rudy"
    toml.write_text(campaign_text(
        "gpu_grid", work / "gpu_out", tools,
        base_instance + instance_text("middle", instance_file)
        + instance_text("last", instance_file),
        sa.replace("fx = [10]", "last = [20], fx = [10]")
        + dsb + "steps = { last = [30], middle = [20], fx = [10] }\n"),
        encoding="utf-8")
    result = run("run", str(toml), "--notes", "gpu grid", "--dry-run")
    order = []
    for line in result.stdout.splitlines():
        if line.startswith("run: "):
            words = shlex.split(line.removeprefix("run: "))
            order.append(tuple(words[words.index(key) + 1]
                               for key in ("--name", "--algo", "--variant", "--tag")))
    report.check("G2 dry run and omitted SA instance in section 5.2 order",
                 result.returncode == 0 and order == [
                     ("fx", "sa", "c2", "sa_a1.0_b2.0_S10"),
                     ("fx", "dsb", "g2", "dsb_f1.0_csigma_M10"),
                     ("middle", "dsb", "g2", "dsb_f1.0_csigma_M20"),
                     ("last", "sa", "c2", "sa_a1.0_b2.0_S20"),
                     ("last", "dsb", "g2", "dsb_f1.0_csigma_M30"),
                 ], f"exit {result.returncode}, {order}")

    # 4. Real runs on sparse_24_unit.rudy.
    output = work / "real_out"
    toml = work / "real.toml"
    sparse = root / "tests/data/sparse_24_unit.rudy"
    toml.write_text(campaign_text(
        "real", output, tools, instance_text("sparse_24_unit", sparse, "40", '["fam", "fam2"]'),
        '[[method]]\nid = "sa"\nvariant = "c2"\na = [1.0]\nb = [2.0]\n'
        "steps = { sparse_24_unit = [10, 20] }\n"
        '[[method]]\nid = "dsb"\nvariant = "c1"\nf = [1.0]\nc0 = ["sigma"]\n'
        "steps = { sparse_24_unit = [10, 20] }\n"), encoding="utf-8")
    log = output / "campaign.log"

    def events(text: str, event: str) -> list[str]:
        return [line for line in text.splitlines() if line.split(" ")[1:2] == [event]]

    result = run("run", str(toml), "--notes", "real runs")
    done = events(result.stdout, "done")
    report.check("first run: exit 0, 4 configurations done", result.returncode == 0
                 and len(done) == 4 and not events(result.stdout, "fail"),
                 f"exit {result.returncode}, {len(done)} done; {stderr_of(result).strip()[:200]}")
    spectrum = subprocess.run([tools["spectrum"], "--instance", str(sparse)], capture_output=True,
                              text=True, check=False).stdout.split()
    fields = dict(w.split("=", 1) for w in spectrum[1:])
    try:
        with open(output / "instances.csv", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    except OSError:
        rows = []
    row = rows[0] if len(rows) == 1 else {}
    ok = (bool(row) and row["instance"] == "sparse_24_unit" and row["n"] == "24"
          and row["m"] == "48" and row["h"] == "2.0" and row["w"] == "1"
          and all(abs(float(row[k]) - v) <= 1e-9 * abs(v) for k, v in SPARSE_24.items())
          and row["c0_sigma"] == fields.get("c0_sigma") and row["target"] == "40"
          and row["target_source"] == "given" and row["family"] == "fam;fam2")
    report.check("instances.csv: the row of sparse_24_unit, family fam;fam2", ok, f"{row}")
    result = run("run", str(toml), "--notes", "real runs")
    report.check("second run: every configuration skip", result.returncode == 0
                 and len(events(result.stdout, "skip")) == 4
                 and not events(result.stdout, "run"), f"exit {result.returncode}")
    results_file = output / "sparse_24_unit/sa/sa_a1.0_b2.0_S20.csv"
    replica_file = output / "raw/sparse_24_unit/dsb/dsb_f1.0_csigma_M10_replicas.csv"
    lines = results_file.read_text(encoding="utf-8").splitlines(keepends=True)
    results_file.write_text("".join(lines[:-1]), encoding="utf-8")
    replica_file.unlink()
    result = run("run", str(toml), "--notes", "real runs")
    repeated = sorted(line.split(" ")[3] for line in events(result.stdout, "run"))
    report.check("third run: only the two incomplete configurations repeated",
                 result.returncode == 0 and repeated == ["config=dsb_f1.0_csigma_M10",
                                                         "config=sa_a1.0_b2.0_S20"]
                 and len(events(result.stdout, "skip")) == 2
                 and all("incomplete files removed" in line
                         for line in events(result.stdout, "run")), f"{repeated}")
    raw = output / "raw"
    expected_manifest = "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(raw).as_posix()}\n"
        for p in sorted(raw.rglob("*_replicas.csv"), key=lambda p: p.relative_to(raw).as_posix()))
    manifest = (raw / "MANIFEST.sha256").read_text(encoding="utf-8")
    copy = (output / "raw_manifest.sha256").read_text(encoding="utf-8")
    report.check("MANIFEST.sha256: the SHA-256 of the 4 replica files, and its copy",
                 manifest == expected_manifest and copy == manifest
                 and manifest.count("\n") == 4, manifest.replace("\n", " | "))
    result = run("status", str(toml))
    report.check("status: 4 done", result.returncode == 0 and
                 "STATUS_TOTAL configurations=4 done=4 partial=0 todo=0" in result.stdout,
                 result.stdout.strip().splitlines()[-1] if result.stdout.strip() else "")
    log_text = log.read_text(encoding="utf-8") if log.exists() else ""
    report.check("campaign.log: the events of the three runs",
                 len(events(log_text, "done")) == 6 and len(events(log_text, "start")) == 3
                 and len(events(log_text, "stop")) == 3, f"{len(log_text.splitlines())} lines")

    # 5. Failure: sbmc_run exits with 1 on the first configuration.
    output = work / "fail_out"
    toml = work / "fail.toml"
    toml.write_text(campaign_text(
        "fail", output, tools, instance_text("not_in_table", sparse, '"best-known"'),
        '[[method]]\nid = "sa"\nvariant = "c2"\na = [1.0]\nb = [2.0]\n'
        "steps = { not_in_table = [10, 20] }\n"), encoding="utf-8")
    result = run("run", str(toml), "--notes", "failure")
    log_text = (output / "campaign.log").read_text(encoding="utf-8") if output.exists() else ""
    ok = (result.returncode == 1 and len(events(log_text, "fail")) == 1
          and len(events(log_text, "run")) == 1
          and "config=sa_a1.0_b2.0_S10" in events(log_text, "fail")[0]
          and not (output / "not_in_table/sa/sa_a1.0_b2.0_S20.csv").exists()
          and "best_known" in stderr_of(result))
    report.check("failure: exit 1, the next configuration not started, one fail line", ok,
                 f"exit {result.returncode}, {stderr_of(result).strip()[:200]}")

    # 6. Family and selection (F21-C1).
    families = {}
    for name, text in (("absent", ""), ("string", "fa"), ("array", '["fa", "fb"]'),
                       ("array of one", '["fa"]')):
        path = work / f"family_{len(families)}.toml"
        path.write_text(campaign_text(
            "family", work / "family_out", tools,
            instance_text("fx", root / "tests/data/torus_4x6_pm1.rudy", family=text), sa),
            encoding="utf-8")
        families[name] = sc.load_campaign(path).instances[0].family
    report.check("family: absent (), string ('fa',), array ('fa', 'fb'), array of one",
                 families == {"absent": (), "string": ("fa",), "array": ("fa", "fb"),
                              "array of one": ("fa",)}, f"{families}")
    report.check("family_text: ids joined by ';', empty without family",
                 [sc.family_text(sc.Instance("x", (), "none", family, None))
                  for family in ((), ("fa",), ("fa", "fb"))] == ["", "fa", "fa;fb"])

    def row(method: str, tuning: str, evaluation: str, config: str = "c1") -> dict[str, str]:
        return {"tuning_instance": tuning, "evaluation_instance": evaluation, "method": method,
                "config_id": config, "steps": "10"}

    path = Path("selected.csv")
    rows = [row("sa", "G60", "G55"), row("sa", "G60", "G70"), row("dsb", "G60", "G55", "c2"),
            row("sa", "G23", "G22", "c3"), row("sa", "G77", "G81"), row("sa", "G77", "G81", "c4"),
            row("sa", "G49", "G48", "c5"), row("sa", "G49", "G50", "c6"),
            row("sa", "G11", ""), row("sa", "G44", "G43", "c7")]
    expected = {("sa", "G55"): "c1", ("sa", "G70"): "c1", ("sa", "G22"): "c3",
                ("sa", "G60"): "c1", ("dsb", "G55"): "c2", ("sa", "G23"): "c3",
                ("sa", "G11"): "c1", ("sa", "G44"): "c7", ("sa", "G43"): "c7"}
    got = {}
    for method, instance in expected:
        try:
            got[(method, instance)] = sc._selected_row(rows, path, method, instance)["config_id"]
        except sc.DataError as error:
            got[(method, instance)] = str(error)
    report.check("_selected_row: evaluation instance first, then the equal tuning rows",
                 got == expected, f"{got}")
    errors = {}
    for key, method, instance in (("two evaluation rows", "sa", "G81"),
                                  ("tuning rows that differ", "sa", "G49"),
                                  ("no row", "sa", "G99"), ("no row of the method", "dsb", "G23")):
        try:
            sc._selected_row(rows, path, method, instance)
            errors[key] = "no error"
        except sc.DataError as error:
            errors[key] = str(error)
    ok = (errors["two evaluation rows"] == "selected.csv: 2 rows for the method sa and the "
          "instance G81 (one expected)"
          and "differ in config_id" in errors["tuning rows that differ"]
          and "2 rows for the method sa and the instance G49" in errors["tuning rows that differ"]
          and errors["no row"] == "selected.csv: 0 rows for the method sa and the instance G99 "
          "(one expected)" and errors["no row of the method"].startswith("selected.csv: 0 rows"))
    report.check("_selected_row: errors with the count of the rows", ok, f"{errors}")

    # 7. Several methods of the same algorithm (F21-C2).
    torus = root / "tests/data/torus_4x6_pm1.rudy"
    both = base_instance + instance_text("fy", torus)

    def dry_commands(name: str, instances: str, methods: str):
        output = work / f"{name}_out"
        path = work / f"{name}.toml"
        path.write_text(campaign_text(name, output, tools, instances, methods), encoding="utf-8")
        result = run("run", str(path), "--notes", "n", "--dry-run")
        commands = [shlex.split(line.split(": ", 1)[1]) for line in result.stdout.splitlines()
                    if line.startswith(("run: ", "skip: ")) and "--algo" in line]
        return result, commands, output, path

    def option(words: list[str], key: str) -> str:
        return words[words.index(key) + 1]

    def method_text(method: str, algo: str, variant: str, steps: str, extra: str = "") -> str:
        keys = ('a = [1.0]\nb = [2.0]\n' if algo == "sa" else 'f = [1.0]\nc0 = ["sigma"]\n')
        return (f'[[method]]\nid = "{method}"\nalgo = "{algo}"\nvariant = "{variant}"\n{keys}'
                f"steps = {steps}\n{extra}")

    fx10 = "{ fx = [10] }"
    result, commands, output, path = dry_commands("algo", base_instance, "".join([
        method_text("dsb_ref", "dsb", "g2", fx10),
        method_text("dsb_alt", "dsb", "c4", fx10, 'compare = "dsb_ref"\n'),
        method_text("sa_big", "sa", "g8", fx10, "replicas = 16\n")]))
    got = [(option(c, "--algo"), option(c, "--variant"), option(c, "--tag"), option(c, "--out"),
            option(c, "--replica-out"), option(c, "--replicas")) for c in commands]
    want = [("dsb", "g2", "dsb_f1.0_csigma_M10", "dsb_ref", "8"),
            ("dsb", "c4", "dsb_f1.0_csigma_M10", "dsb_alt", "8"),
            ("sa", "g8", "sa_a1.0_b2.0_S10", "sa_big", "16")]
    want = [(algo, variant, tag, f"{output}/fx/{method}/{tag}.csv",
             f"{output}/raw/fx/{method}/{tag}_replicas.csv", replicas)
            for algo, variant, tag, method, replicas in want]
    ok = (result.returncode == 0 and got == want and "--sweeps 10 --beta0 0.5 --beta1 2.0"
          in " ".join(commands[2]) and "--steps 10 --dt auto --dt-factor 1.0 --c0 auto"
          in " ".join(commands[0]) and not output.exists())
    report.check("algo: free ids, the algorithm decides the command and the id, one folder per "
                 "method, equal ids for equal configurations", ok, f"{got}")
    compare = sc.load_campaign(path).methods
    report.check("compare: the ids of the other methods, algo kept in the methods",
                 [m.compare for m in compare] == [(), ("dsb_ref",), ()]
                 and [m.algo for m in compare] == ["dsb", "dsb", "sa"]
                 and [m.id for m in compare] == ["dsb_ref", "dsb_alt", "sa_big"],
                 f"{[(m.id, m.algo, m.compare) for m in compare]}")

    result, commands, output, path = dry_commands("replicas", base_instance, "".join([
        method_text("sa_r", "sa", "c2", "{ fx = [10, 20] }",
                    "replicas = [4, 8]\nreps = 3\nwarmup = 1\n"),
        method_text("sa_p", "sa", "c2", fx10, "replicas = 4\n"),
        method_text("sa_q", "sa", "c2", fx10, "replicas = [4]\n")]))
    got = [(option(c, "--tag"), option(c, "--replicas"), option(c, "--reps"),
            option(c, "--warmup"), option(c, "--out").rsplit("/", 2)[1]) for c in commands]
    want = [("sa_a1.0_b2.0_S10_R4", "4", "3", "1", "sa_r"),
            ("sa_a1.0_b2.0_S10_R8", "8", "3", "1", "sa_r"),
            ("sa_a1.0_b2.0_S20_R4", "4", "3", "1", "sa_r"),
            ("sa_a1.0_b2.0_S20_R8", "8", "3", "1", "sa_r"),
            ("sa_a1.0_b2.0_S10", "4", "2", "0", "sa_p"),
            ("sa_a1.0_b2.0_S10_R4", "4", "2", "0", "sa_q")]
    report.check("replicas, reps and warmup of a method: the array gives _R<R> (after the steps), "
                 "an integer gives no suffix, the other methods keep those of [campaign]",
                 result.returncode == 0 and got == want, f"{got}")

    second = '[[method]]\nid = "m2"\nalgo = "sa"\nvariant = "c2"\na = [1.0]\nb = [2.0]\n'
    result, commands, output, path = dry_commands("instances", both, "".join([
        method_text("m1", "sa", "c2", "{ fy = [10] }", 'instances = ["fy"]\n'),
        second + "steps = { fx = [10], fy = [20] }\n"]))
    got = [(option(c, "--name"), option(c, "--out").rsplit("/", 2)[1], option(c, "--tag"))
           for c in commands]
    report.check("instances: the method runs only on its instances, in the order of the "
                 "campaign", result.returncode == 0 and got == [
                     ("fx", "m2", "sa_a1.0_b2.0_S10"), ("fy", "m1", "sa_a1.0_b2.0_S10"),
                     ("fy", "m2", "sa_a1.0_b2.0_S20")], f"{got}")

    header = "tuning_instance,evaluation_instance,method,config_id,a,b,f,c0_rule,steps\n"
    files = {"sel_a": header + "ta,fx,sa,sa_a1.0_b2.0_S10,1.0,2.0,,,10\n"
             "ta,fy,dsb,dsb_f0.5_clambda_M30,,,0.5,lambda,30\n",
             "sel_b": header + "tb,fy,sa,sa_a2.0_b3.0_S20,2.0,3.0,,,20\ntb,fx,dsb,none,,,,,\n",
             "sel_c": header + "tc,fx,sa,sa_a1.0_b2.0_S10,1.0,2.0,,,10\n",
             "sel_d": header + "td,fy,dsb,dsb_f0.5_clambda_M30,,,0.5,lambda,30\n",
             "sel_e": header + "te,fz,sa,sa_a1.0_b2.0_S10,1.0,2.0,,,10\n"}
    for stem, text in files.items():
        (work / f"{stem}.csv").write_text(text, encoding="utf-8")
    sel = {stem: str(work / f"{stem}.csv") for stem in files}

    def selection_methods(names: list[str]) -> str:
        listing = ", ".join(f'"{sel[n]}"' for n in names)
        return ('[[method]]\nid = "m_sa"\nalgo = "sa"\nvariant = "c2"\n'
                f'selection = [{listing}]\nsteps = "selected"\n'
                '[[method]]\nid = "m_dsb"\nalgo = "dsb"\nvariant = "c1"\n'
                f'selection = [{listing}]\nsteps = "selected"\n')

    result, commands, output, path = dry_commands("selection", both,
                                                  selection_methods(["sel_a", "sel_b"]))
    got = [(option(c, "--name"), option(c, "--out").rsplit("/", 2)[1], option(c, "--tag"))
           for c in commands]
    want = [("fx", "m_sa", "sa_a1.0_b2.0_S10"), ("fy", "m_sa", "sa_a2.0_b3.0_S20"),
            ("fy", "m_dsb", "dsb_f0.5_clambda_M30")]
    skip_line = f"skip: instance fx, method m_dsb: no selection in {sel['sel_b']}"
    ok = (result.returncode == 0 and got == want and skip_line in result.stdout.splitlines()
          and "--beta0 0.5 --beta1 2.0" in " ".join(commands[0])
          and "--beta0 1.0 --beta1 3.0" in " ".join(commands[1])
          and "--steps 30 --dt auto --dt-factor 0.5 --c0 lambda" in " ".join(commands[2]))
    report.check("selection as an array: exactly one file gives the row, a row none is skipped "
                 "and named with its file", ok, f"{got}; {result.stderr.strip()[:200]}")
    errors = {}
    for key, names in (("two files", ["sel_a", "sel_c"]), ("no file", ["sel_d", "sel_e"]),
                       ("missing file", ["sel_a", "missing"])):
        sel["missing"] = str(work / "missing.csv")
        result, _, output, _ = dry_commands("selection_" + key.replace(" ", "_"), both,
                                            selection_methods(names))
        errors[key] = (result.returncode, stderr_of(result).strip(), result.stdout)
    two = errors["two files"]
    none = errors["no file"]
    two_text = ("sbmc_campaign: 2 of the 2 selection files give a row for the method m_sa (sa) "
                "and the instance fx (exactly one expected): "
                f"{sel['sel_a']}: 1 rows, {sel['sel_c']}: 1 rows")
    none_text = ("sbmc_campaign: 0 of the 2 selection files give a row for the method m_sa (sa) "
                 "and the instance fx")
    missing_text = f"sbmc_campaign: cannot read the selection {sel['missing']}"
    ok = (two[0] == 1 and two[2] == "" and two[1].startswith(two_text)
          and none[0] == 1 and none[1].startswith(none_text)
          and f"{sel['sel_d']}: 0 rows, {sel['sel_e']}: 0 rows" in none[1]
          and errors["missing file"][0] == 1
          and errors["missing file"][1].startswith(missing_text))
    report.check("selection as an array: two files, no file and a missing file are errors of "
                 "exit status 1 with the files and their counts", ok,
                 f"{[(k, v[0], v[1][:160]) for k, v in errors.items()]}")

    # Real runs: several methods, an array of replicas, reps and warmup per method, selection.
    sel_x = work / "sel_x.csv"
    sel_x.write_text(header + "tx,sparse_24_unit,sa,sa_a1.0_b2.0_S10,1.0,2.0,,,10\n",
                     encoding="utf-8")
    sel_y = work / "sel_y.csv"
    sel_y.write_text(header + "ty,sparse_24_unit,dsb,dsb_f1.0_csigma_M10,,,1.0,sigma,10\n",
                     encoding="utf-8")
    steps10 = "{ sparse_24_unit = [10] }"
    output = work / "multi_out"
    toml = work / "multi.toml"
    toml.write_text(campaign_text(
        "multi", output, tools, instance_text("sparse_24_unit", sparse, "40"), "".join([
            method_text("sa_ref", "sa", "c2", steps10, "replicas = 8\n"),
            method_text("sa_arr", "sa", "c2", steps10,
                        'replicas = [4, 8]\nreps = 1\nwarmup = 0\ncompare = "sa_ref"\n'),
            '[[method]]\nid = "sa_sel"\nalgo = "sa"\nvariant = "c2"\n'
            f'selection = ["{sel_y}", "{sel_x}"]\nsteps = "selected"\n',
            '[[method]]\nid = "dsb_sel"\nalgo = "dsb"\nvariant = "c1"\n'
            f'selection = ["{sel_y}", "{sel_x}"]\nsteps = "selected"\n'])), encoding="utf-8")
    result = run("run", str(toml), "--notes", "multi")
    done = events(result.stdout, "done")
    report.check("real run: 5 configurations of 4 methods done", result.returncode == 0
                 and len(done) == 5 and not events(result.stdout, "fail"),
                 f"exit {result.returncode}, {len(done)} done; {stderr_of(result).strip()[:200]}")

    def table(path: Path) -> list[dict[str, str]]:
        with open(path, newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    folder = output / "sparse_24_unit"
    plan = [("sa_ref", "sa_a1.0_b2.0_S10", 2, 8), ("sa_arr", "sa_a1.0_b2.0_S10_R4", 1, 4),
            ("sa_arr", "sa_a1.0_b2.0_S10_R8", 1, 8), ("sa_sel", "sa_a1.0_b2.0_S10", 2, 8),
            ("dsb_sel", "dsb_f1.0_csigma_M10", 2, 8)]
    problems = []
    for method, tag, reps, size in plan:
        try:
            rows = table(folder / method / f"{tag}.csv")
            replica_rows = table(output / "raw/sparse_24_unit" / method / f"{tag}_replicas.csv")
        except OSError as error:
            problems.append(f"{method}/{tag}: {error}")
            continue
        if not (len(rows) == reps and all(r["run_tag"] == tag and r["replicas"] == str(size)
                                          for r in rows)
                and len(replica_rows) == reps * size):
            problems.append(f"{method}/{tag}: {len(rows)} rows, {len(replica_rows)} replica rows")
    report.check("real run: the files of every configuration, with reps x R replica rows, the "
                 "tag with _R<R> and the replicas of the row", not problems, "; ".join(problems))

    def cuts(method: str, tag: str) -> dict[int, tuple[str, str, str]]:
        rows = table(output / "raw/sparse_24_unit" / method / f"{tag}_replicas.csv")
        return {int(r["replica"]): (r["best_cut"], r["best_step"], r["final_cut"]) for r in rows}

    same = cuts("sa_ref", "sa_a1.0_b2.0_S10") == cuts("sa_sel", "sa_a1.0_b2.0_S10")
    small, large, reference = (cuts("sa_arr", "sa_a1.0_b2.0_S10_R4"),
                               cuts("sa_arr", "sa_a1.0_b2.0_S10_R8"),
                               cuts("sa_ref", "sa_a1.0_b2.0_S10"))
    report.check("equal configurations of two methods give the same replicas, and C2 gives the "
                 "same replica for the same global index at R 4 and 8",
                 same and all(reference[i] == large[i] for i in large)
                 and all(reference[i] == small[i] for i in small), f"{same}")
    result = run("run", str(toml), "--notes", "multi")
    report.check("real run, second launch: every configuration skip", result.returncode == 0
                 and len(events(result.stdout, "skip")) == 5 and not events(result.stdout, "run"),
                 f"exit {result.returncode}")
    (output / "raw/sparse_24_unit/sa_arr/sa_a1.0_b2.0_S10_R4_replicas.csv").unlink()
    result = run("status", str(toml))
    last = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
    estimate = [line for line in result.stdout.splitlines()
                if "sa_a1.0_b2.0_S10_R4: partial" in line]
    report.check("status: a partial configuration is estimated from another number of replicas "
                 "of the same method (scaled by R)", result.returncode == 0 and "done=4 partial=1 "
                 "todo=0" in last and last.endswith("unknown=0") and len(estimate) == 1
                 and "(estimate " in estimate[0], f"{last} | {estimate}")
    result = run("run", str(toml), "--notes", "multi")
    repeated = [line.split(" ")[3] for line in events(result.stdout, "run")]
    report.check("real run, third launch: only the configuration with a missing replica file "
                 "is repeated", result.returncode == 0
                 and repeated == ["config=sa_a1.0_b2.0_S10_R4"]
                 and len(events(result.stdout, "skip")) == 4, f"{repeated}")

    verdict = "PASS" if report.failures == 0 else "FAIL"
    print(f"CAMPAIGN_VERDICT: {verdict}")
    return EXIT_PASS if report.failures == 0 else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
