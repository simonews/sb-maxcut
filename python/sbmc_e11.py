"""Analyze E11 strong scaling, weak scaling, exchange cost and dense capacity.

Usage: python -I -B python/sbmc_e11.py --e11 DIR --out DIR [--previous CSV] [--micro CSV]
DIR contains schema-2 e11.csv, ranks.txt (one E11 marker before each invocation),
gpu_log.csv and optionally the nccl-tests all_gather_perf.txt. Check tags, variants,
rank counts, common step count (20, or 5 in smoke), times and the 128*p row layout.
Rank medians omit warm-ups. panels and panel_rows are from rank zero when logged.
Missing comparison partners are reported and skipped.

e11_summary.csv contains per-configuration medians and linear quartiles in ms per
step, communication share (ratio of medians), per-rank rows and median call times.
G2 has no exchange (empty t_comm_ms means zero).
M1 communication is the gather outside run. For M2 the receive model is
(p-1)*N_loc*R + 8*R bytes per step. Compare GB/s to in-place busbw at the nearest
total sign buffer size. Equivalent TOPS count two operations per matrix element
and replica. e11_scaling.csv reports strong and m1 speedup (one/two) and half
that speedup as efficiency, weak efficiency (small one/large two), mpi/nccl and
M2/G2 time ratios. Smoke uses MPI for two ranks on a single GPU and labels it.
e11_telemetry.csv covers all valid samples per device. analysis.txt and plots/
summarize the available comparisons. CLI errors exit 2, data errors exit 1.

Phase 21 adds three tags, all with two ranks except long. e11_m3: the variants
m3-<nccl|mpi>-c<1|2|4>[-bits] of sbmc_multi --mode m3 (rank lines as M2 plus
replica_blocks and sign_bits). e11_long: m2-nccl (m2-mpi on two ranks in smoke, or
g2) as strong, with any step count not below the common one. e11_p2p: m2-nccl and
m3-nccl-c4-bits with NCCL_P2P_LEVEL=SYS. The receive model of M3 with sign bits is
(p-1)*N_loc*R/8 + 8*R bytes per step, INT8 that of M2. With C > 1 the exchange of a
block can overlap the product of the next one and comm_ms includes it, so the
communication share of M3 is an upper bound of the exposed part.
e11_m3.csv has one row per (n, R, exchange, C, bits): ratio_vs_c1 = t(C1, no bits,
same exchange) / t, ratio_bits = t(same C, no bits) / t (bits rows), ratio_overlap
= t(C1, same bits) / t (C > 1) and nccl_over_mpi = t(mpi) / t(nccl) of the form.
e11_equal.csv compares best_cut, best_step and final_cut of every (rep, replica)
of raw/replicas/<label>.csv (label as in replica_label): every M3 variant with
m3-nccl-c1 (m3-mpi-c1 when absent, smoke), m3-nccl-c1 and mpi with strong p=2, and
strong p=1 and p=2 with g2 at the same (n, R). long has other step counts, hence
another trajectory, and is not compared. Without raw/replicas there is no
comparison (a note on stderr, and in analysis.txt when phase-21 groups exist).
e11_long.csv: t_short / t_long of every long configuration against strong (or g2).
e11_p2p lines give vs_default = t(default transport) / t(P2P) and the transport of
transport.txt (lines "<context> <transport>", contexts p2p_<variant>) if present.
--previous CSV (an older e11_summary.csv): e11_previous.csv with t_new / t_old per
common (group, variant, n, R, p). --micro CSV (sbmc_bench micro schema 1): the
imma roof (median of the compute imma rows) and e11_roof.csv with the equivalent
TOPS of every configuration divided by p times that roof.
Without phase-21 groups and options the outputs are those of phase 16.
"""
import argparse
import csv
import math
import re
import statistics as stats
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sbmc_tts import REPLICA_COLUMNS, RESULTS_COLUMNS_2  # noqa: E402

VARIANTS = dict(g2="g2", strong="m2-nccl", m1="m1-g2", mpi="m2-mpi",
                weak="m2-nccl", capacity="m2-nccl")
NEW_GROUPS = ("m3", "long", "p2p")
M3_VARIANT = re.compile(r"m3-(nccl|mpi)-c([124])(-bits)?")
NCCL_MESSAGE = re.compile(r"([^\s:]+):\d+:\d+ \[\d+\] NCCL ")
P2P_VARIANTS = ("m2-nccl", "m3-nccl-c4-bits")
SCALING = ("type", "n", "replicas", "base_n", "base_variant", "variant", "base_ms", "step_ms",
           "ratio", "efficiency", "base_share", "comm_share")
M3_COLUMNS = ("n", "replicas", "exchange", "blocks", "bits", "variant", "step_ms", "comm_ms",
              "comm_share", "recv_bytes", "effective_gbps", "tops", "imma_fraction",
              "ratio_vs_c1", "ratio_bits", "ratio_overlap", "nccl_over_mpi")
EQUAL_COLUMNS = ("kind", "n", "replicas", "a", "b", "rows_a", "rows_b", "equal", "first_diff",
                 "rep", "replica")
LONG_COLUMNS = ("n", "replicas", "ranks", "variant", "steps_long", "steps_short", "long_ms",
                "short_ms", "short_over_long")
PREVIOUS_COLUMNS = ("group", "variant", "n", "replicas", "ranks", "old_ms", "new_ms",
                    "new_over_old")
ROOF_COLUMNS = ("group", "variant", "n", "replicas", "ranks", "tops", "imma_tops",
                "imma_fraction")


def number(value):
    x = float(value)
    if not math.isfinite(x) or x < 0:
        raise ValueError(f"invalid measurement {value}")
    return x


def variant_ok(group, variant, m, p, common):
    if group == "m3":
        return bool(M3_VARIANT.fullmatch(variant))
    if group == "p2p":
        return variant in P2P_VARIANTS
    smoke = common == 5 and p == 2
    if group == "long":
        return (variant == "m2-nccl" or (variant == "g2" and p == 1)
                or (smoke and variant == "m2-mpi"))
    fallback = m == 5 and p == 2 and group in ("strong", "weak", "capacity")
    return variant == VARIANTS[group] or (fallback and variant == "m2-mpi")


def read_runs(path):
    """Rows per configuration (group, variant, n, R, p) in file order, the common step count
    and the step count of every configuration (long may differ from the common one)."""
    groups = defaultdict(list)
    counts = {}
    entries = []
    with path.open(newline="", encoding="utf-8") as src:
        reader = csv.DictReader(src, strict=True)
        if reader.fieldnames != RESULTS_COLUMNS_2:
            raise ValueError("expected schema 2 columns")
        for row in reader:
            if None in row or None in row.values() or row["schema_version"] != "2":
                raise ValueError("invalid schema 2 row")
            tag = row["run_tag"]
            group = tag.removeprefix("e11_")
            if (group not in VARIANTS and group not in NEW_GROUPS) or tag != "e11_" + group:
                raise ValueError(f"unknown tag {tag}")
            entries.append((group, row))
    steps = None
    for group, row in entries:
        m = int(row["steps"])
        if group != "long":
            if m not in (5, 20) or steps not in (None, m):
                raise ValueError("inconsistent steps")
            steps = m
    for group, row in entries:
        m, n, r, p = (int(row[k]) for k in ("steps", "n", "replicas", "ranks"))
        if group == "long" and (steps is None or m < steps):
            raise ValueError("inconsistent steps")
        variant = row["variant"]
        if not variant_ok(group, variant, m, p, steps):
            raise ValueError(f"inconsistent variant {variant} for {group}")
        if (min(n, r) < 1 or p not in (1, 2) or (group == "g2" and p != 1)
                or (group in ("weak", "mpi", "m3", "p2p") and p != 2)):
            raise ValueError("invalid dimensions or ranks")
        run = number(row["t_run_ms"])
        if not run:
            raise ValueError("zero run time")
        comm = row["t_comm_ms"]
        if (group == "g2" or variant == "g2") and not comm:
            comm = "0"
        key = group, variant, n, r, p
        if counts.setdefault(key, m) != m:
            raise ValueError(f"inconsistent steps for {key}")
        groups[key].append((run / m, number(comm) / m))
    if not groups:
        raise ValueError("no measurements")
    return steps, groups, counts


def m3_name(exchange, fields):
    """The variant of an M3 rank line (replica_blocks and sign_bits)."""
    blocks, bits = fields.get("replica_blocks", "?"), fields.get("sign_bits", "?")
    return f"m3-{exchange}-c{blocks}" + ("-bits" if bits == "1" else "" if bits == "0" else "?")


def reports(lines, groups):
    """Match marked calls, or unmarked contiguous calls in campaign order."""
    keys = [key for key in groups if key[1].startswith(("m2-", "m3-"))]
    data = defaultdict(lambda: defaultdict(list))
    panels = {}
    marked = any(line.startswith("# E11 ") for line in lines)
    key = previous = None
    index = -1
    for line in lines:
        if line.startswith("# E11 "):
            _, _, group, variant, n, r, p = line.split()
            key = group, variant, int(n), int(r), int(p)
            continue
        mode = re.match(r"sbmc_multi: (m[23]) call=", line)
        if not mode:
            continue
        fields = dict(re.findall(r"(\w+)=(\S+)", line))
        rank, call = int(fields["rank"]), int(fields["call"])
        if not marked and rank == 0 and (previous is None or call <= previous):
            index += 1
            if index >= len(keys):
                raise ValueError("unexpected rank report")
            key = keys[index]
        previous = call
        if key not in groups:
            continue  # Failed invocation with no measured repetitions.
        group, variant, n, r, p = key
        loc = ((n + 128*p - 1) // (128*p)) * 128
        rows = max(0, min(loc, n - rank * loc))
        name = ("m2-" + fields["exchange"] if mode[1] == "m2"
                else m3_name(fields["exchange"], fields))
        if (rank not in range(p) or int(fields["size"]) != p or int(fields["rows"]) != rows
                or int(fields["replicas"]) != r or name != variant):
            raise ValueError(f"inconsistent rank rows or layout for {key}")
        data[key][rank].append(number(fields["comm_ms"]))
        if rank == 0 and ("panels" in fields or "panel_rows" in fields):
            count, rows = int(fields["panels"]), int(fields["panel_rows"])
            if (not 0 < rows <= loc or rows % 128 or count != (loc + rows - 1) // rows
                    or panels.setdefault(key, (count, rows)) != (count, rows)):
                raise ValueError(f"inconsistent panel layout for {key}")
    return data, panels


def performance(lines):
    """nccl-tests columns: size, count, type, op, root and two sets of four metrics.

    With NCCL_DEBUG=INFO the messages "HOST:PID:TID [GPU] NCCL ..." can start in the middle of a
    row, right after the root (all_gather_perf prints -1), and the metrics follow on a later line:
    the messages are removed and the two parts of the row joined.
    """
    hosts = {m[1] for m in (NCCL_MESSAGE.match(line) for line in lines) if m}
    message = re.compile("(?:" + "|".join(map(re.escape, sorted(hosts, key=len, reverse=True)))
                         + r"):\d+:\d+ \[\d+\] NCCL .*") if hosts else None
    points, row = {}, []
    for line in lines:
        cells = (message.sub("", line) if message else line).split()
        if not cells:
            continue
        if len(cells) >= 5 and cells[0].isdigit() and cells[1].isdigit():
            if row:
                raise ValueError(f"all_gather_perf: incomplete row of {row[0]} bytes")
            row = cells
        elif row:
            row += cells
        else:
            continue
        if len(row) < 13:
            continue
        if row[12] not in ("0", "N/A"):
            raise ValueError("all_gather_perf validation failed")
        points[int(row[0])] = number(row[11])
        row = []
    if row:
        raise ValueError(f"all_gather_perf: incomplete row of {row[0]} bytes")
    return points


def telemetry(lines):
    samples = defaultdict(list)
    ignored = defaultdict(int)
    for row in csv.reader(lines, skipinitialspace=True):
        if not row or row[0].strip() == "index":
            continue
        if not row[0].strip() or row[0].strip() == "[N/A]":
            ignored[-1] += 1
            continue
        gpu = int(row[0])
        try:
            if len(row) != 6 or any(v.strip() in ("", "[N/A]") for v in row):
                ignored[gpu] += 1
                continue
            values = [number(row[i].split()[0]) for i in (2, 4, 5)]
        except (ValueError, IndexError):
            ignored[gpu] += 1
            continue
        samples[gpu].append(values)
    result = []
    for gpu in sorted(set(samples) | set(ignored)):
        valid = samples[gpu]
        clocks, temps, watts = zip(*valid) if valid else ([], [], [])
        result.append(dict(gpu=gpu, samples=len(valid), ignored=ignored[gpu],
                           sm_mhz=stats.median(clocks) if valid else "",
                           max_temp_c=max(temps) if valid else "",
                           power_w=stats.median(watts) if valid else ""))
    return result


def summarize(groups, counts, ranks, panels, perf, notes):
    """Rows of e11_summary.csv per configuration (group, variant, n, R, p), in file order."""
    import numpy as np
    result = {}
    for key, times in groups.items():
        group, variant, n, r, p = key
        low, med, high = np.percentile(times, [25, 50, 75], axis=0)
        row = dict(group=group, variant=variant, n=n, replicas=r, ranks=p, steps=counts[key],
                   reps=len(times), step_ms=med[0], step_q1_ms=low[0], step_q3_ms=high[0],
                   comm_ms=med[1], comm_q1_ms=low[1], comm_q3_ms=high[1],
                   comm_share=med[1]/med[0], tops=2*n*n*r/(med[0]*1e9),
                   rows_0="", rows_1="", comm_ms_0="", comm_ms_1="", recv_bytes="",
                   effective_gbps="", perf_size="", busbw_gbps="", panels="", panel_rows="")
        if variant.startswith(("m2-", "m3-")):
            row["panels"], row["panel_rows"] = panels.get(key, ("", ""))
            loc = ((n + 128*p - 1) // (128*p)) * 128
            for h in range(p):
                values = ranks.get(key, {}).get(h, [])
                if len(values) < len(times):
                    notes.append(f"Incomplete rank reports: {key} rank {h}")
                    continue
                row[f"rows_{h}"] = max(0, min(loc, n - h*loc))
                row[f"comm_ms_{h}"] = stats.median(values[-len(times):])
            signs = loc*r // 8 if variant.endswith("-bits") else loc*r
            size = (p-1)*signs + 8*r
            row["recv_bytes"] = size
            if med[1]:
                row["effective_gbps"] = size / (med[1]*1e6)
            if perf and p == 2:
                nearest = min(perf, key=lambda x: abs(x - p*signs))
                row.update(perf_size=nearest, busbw_gbps=perf[nearest])
        result[key] = row
    return result


def comparisons(points, steps, notes):
    small, large, weak = (2048, 2048, 4096) if steps == 5 else (20000, 80000, 113137)
    pairs = set()
    for group, n, r, p in points:
        if group in ("strong", "m1"):
            pairs.add((group, (group, n, r, 1), (group, n, r, 2)))
        if group == "g2" or (group == "strong" and n == small and p == 1):
            pairs.add(("m2_vs_g2", ("g2", small, r, 1), ("strong", small, r, 1)))
        if group == "weak" or (group == "strong" and n == large and p == 1
                               and (r != 64 or steps == 5)):
            pairs.add(("weak", ("strong", large, r, 1), ("weak", weak, r, 2)))
        if group == "mpi" or (group == "strong" and n in (small, large) and p == 2
                              and (r != 64 or steps == 5)):
            pairs.add(("nccl_vs_mpi", ("mpi", n, r, 2), ("strong", n, r, 2)))
    result = []
    for kind, a, b in sorted(pairs):
        if a not in points or b not in points:
            notes.append(f"Omitted {kind}: missing {a if a not in points else b}")
            continue
        x, y = points[a], points[b]
        if kind == "nccl_vs_mpi" and y["variant"] != "m2-nccl":
            notes.append("Omitted nccl_vs_mpi: one-GPU smoke uses MPI")
            continue
        ratio = x["step_ms"] / y["step_ms"]
        eff = ""
        if kind in ("strong", "m1"):
            eff = ratio / 2
        elif kind == "weak":
            eff = ratio
        elif kind == "m2_vs_g2":
            ratio = 1 / ratio
        result.append(dict(zip(SCALING, (kind, y["n"], y["replicas"], x["n"], x["variant"],
                                         y["variant"], x["step_ms"], y["step_ms"], ratio, eff,
                                         x["comm_share"], y["comm_share"]))))
    return result


def replica_label(group, variant, n, r, p):
    """Label of a configuration in the summary of f21k.sh and name of its replica file."""
    if group == "m3":
        return f"E11_m3_{n}_{r}_" + variant[3:].replace("-", "_")
    if group == "p2p":
        return f"E11_p2p_{n}_{r}_" + variant.replace("-", "_")
    return f"E11_{group}_{n}_{r}_np{p}"


def form_order(variant):
    """M3 forms in the order exchange (nccl first), C, bits."""
    exchange, blocks, bits = M3_VARIANT.fullmatch(variant).groups()
    return exchange != "nccl", int(blocks), bool(bits)


def ratio_of(a, b):
    return a / b if a is not None and b else ""


def m3_table(summary, imma):
    """Rows of e11_m3.csv in the order n, R, exchange (nccl first), C, bits."""
    forms = {}
    for (group, variant, n, r, p), row in summary.items():
        if group == "m3":
            exchange, blocks, bits = M3_VARIANT.fullmatch(variant).groups()
            forms[n, r, exchange, int(blocks), int(bool(bits))] = row

    def t(*key):
        return forms[key]["step_ms"] if key in forms else None

    result = []
    for key in sorted(forms, key=lambda k: (k[0], k[1], k[2] != "nccl", k[3], k[4])):
        n, r, e, c, b = key
        row = forms[key]
        ms = row["step_ms"]
        result.append(dict(
            n=n, replicas=r, exchange=e, blocks=c, bits=b, variant=row["variant"], step_ms=ms,
            comm_ms=row["comm_ms"], comm_share=row["comm_share"], recv_bytes=row["recv_bytes"],
            effective_gbps=row["effective_gbps"], tops=row["tops"],
            imma_fraction=row["tops"] / (row["ranks"]*imma) if imma else "",
            ratio_vs_c1=ratio_of(t(n, r, e, 1, 0), ms),
            ratio_bits=ratio_of(t(n, r, e, c, 0), ms) if b else "",
            ratio_overlap=ratio_of(t(n, r, e, 1, b), ms) if c > 1 else "",
            nccl_over_mpi=ratio_of(t(n, r, "mpi", c, b), t(n, r, "nccl", c, b))))
    return result


def equal_pairs(summary, notes):
    """(kind, tested key, reference key) of the equality comparisons."""
    by4 = {(k[0], k[2], k[3], k[4]): k for k in summary if k[0] in VARIANTS}
    m3 = {(k[2], k[3], k[1]): k for k in summary if k[0] == "m3"}
    pairs = []
    for n, r in sorted({(n, r) for n, r, _ in m3}):
        ref = "m3-nccl-c1" if (n, r, "m3-nccl-c1") in m3 else "m3-mpi-c1"
        if (n, r, ref) not in m3:
            notes.append(f"Equality: no M3 c1 reference at N={n} R={r}")
            continue
        for x in sorted((x for x in m3 if x[:2] == (n, r) and x[2] != ref),
                        key=lambda x: form_order(x[2])):
            pairs.append(("m3", m3[x], m3[n, r, ref]))
        if ("strong", n, r, 2) in by4:
            pairs.append(("m3_vs_m2", m3[n, r, ref], by4["strong", n, r, 2]))
    for group, n, r, p in by4:
        if group == "mpi" and ("strong", n, r, 2) in by4:
            pairs.append(("mpi_vs_m2", by4[group, n, r, p], by4["strong", n, r, 2]))
    for group, n, r, p in by4:
        if group == "g2":
            for q in (1, 2):
                if ("strong", n, r, q) in by4:
                    pairs.append(("m2_vs_g2", by4["strong", n, r, q], by4[group, n, r, p]))
    if any(k[0] == "long" for k in summary):
        notes.append("Equality: long runs use other step counts (another trajectory), "
                     "not compared.")
    return pairs


def read_replicas(path):
    """(rep, replica, best_cut, best_step, final_cut) of a replica file, sorted."""
    with path.open(newline="", encoding="utf-8") as src:
        reader = csv.DictReader(src, strict=True)
        if reader.fieldnames != REPLICA_COLUMNS:
            raise ValueError(f"{path.name}: expected replica columns")
        rows = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path.name}: invalid replica row")
            rows.append(tuple(int(row[k]) for k in
                              ("rep", "replica", "best_cut", "best_step", "final_cut")))
    return sorted(rows)


def equality(root, summary, notes):
    """Rows of e11_equal.csv and the missing files, or None without raw/replicas."""
    folder = root / "raw" / "replicas"
    if not folder.is_dir():
        return None
    cache, rows, missing = {}, [], []
    for kind, a, b in equal_pairs(summary, notes):
        la, lb = replica_label(*a), replica_label(*b)
        paths = [folder / f"{x}.csv" for x in (la, lb)]
        if not all(x.is_file() for x in paths):
            missing.append((la, lb))
            continue
        for q in paths:
            if q not in cache:
                cache[q] = read_replicas(q)
        x, y = (cache[q] for q in paths)
        diff = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), None)
        if diff is None and (len(x) != len(y) or not x):
            diff = min(len(x), len(y))
        first = x[diff] if diff is not None and diff < len(x) else ("", "")
        rows.append(dict(kind=kind, n=a[2], replicas=a[3], a=la, b=lb, rows_a=len(x),
                         rows_b=len(y), equal=int(diff is None),
                         first_diff="" if diff is None else diff, rep=first[0],
                         replica=first[1]))
    return rows, missing


def long_table(summary, notes):
    rows = []
    for (group, variant, n, r, p), row in summary.items():
        if group != "long":
            continue
        base = next((k for k in summary if k[0] == ("g2" if variant == "g2" else "strong")
                     and k[2:] == (n, r, p)), None)
        if base is None:
            notes.append(f"Omitted long N={n} R={r} p={p}: no configuration with "
                         "the common steps")
            continue
        short = summary[base]
        rows.append(dict(n=n, replicas=r, ranks=p, variant=variant, steps_long=row["steps"],
                         steps_short=short["steps"], long_ms=row["step_ms"],
                         short_ms=short["step_ms"],
                         short_over_long=short["step_ms"] / row["step_ms"]))
    return rows


def transports(root):
    path = root / "transport.txt"
    if not path.exists():
        return {}
    pairs = (line.split(maxsplit=1) for line in path.read_text().splitlines())
    return {x[0]: x[1].strip() for x in pairs if len(x) == 2}


def p2p_lines(root, summary, notes):
    names = transports(root)
    lines = []
    for (group, variant, n, r, p), row in summary.items():
        if group != "p2p":
            continue
        if variant == "m2-nccl":
            base = ("strong", variant, n, r, p)
        else:
            base = ("m3", variant, n, r, p)
        if base not in summary:
            notes.append(f"P2P {variant} N={n} R={r}: no measurement with the default transport")
        vs = ratio_of(summary[base]["step_ms"] if base in summary else None, row["step_ms"])
        lines.append(f"E11_P2P {variant} ms={row['step_ms']:.5g} "
                     f"transport={names.get('p2p_' + variant, 'unknown')} "
                     "vs_default=" + (f"{vs:.5g}" if vs != "" else "-"))
    return lines


def previous_table(path, rows):
    with path.open(newline="", encoding="utf-8") as src:
        reader = csv.DictReader(src, strict=True)
        need = ("group", "variant", "n", "replicas", "ranks", "step_ms")
        if not set(need) <= set(reader.fieldnames or ()):
            raise ValueError(f"{path.name}: not an e11_summary.csv")
        old = {(x["group"], x["variant"], int(x["n"]), int(x["replicas"]), int(x["ranks"])):
               number(x["step_ms"]) for x in reader}
    result = []
    for row in rows:
        key = row["group"], row["variant"], row["n"], row["replicas"], row["ranks"]
        if key in old and old[key]:
            values = old[key], row["step_ms"], row["step_ms"] / old[key]
            result.append(dict(zip(PREVIOUS_COLUMNS, key + values)))
    return result


def imma_roof(path):
    """Median imma rate of a micro schema 1 file, in TOPS."""
    import sbmc_micro
    try:
        rows = sbmc_micro.read_rows(path, sbmc_micro.MICRO_COLUMNS, "micro schema 1")
    except sbmc_micro.DataError as error:
        raise ValueError(str(error)) from None
    rates = [number(x["gops"]) for x in rows if x["bench"] == "compute"
             and x["kernel"] == "imma" and x["check"] == "PASS"]
    if not rates or not min(rates):
        raise ValueError(f"{path.name}: no PASS row of the imma roof")
    return stats.median(rates) / 1000


def phase21(root, out, summary, previous, micro):
    """The outputs of the phase-21 groups and options: CSV files, plots and the lines."""
    notes, lines = [], []
    has_new = any(k[0] in NEW_GROUPS for k in summary)
    imma = imma_roof(micro) if micro else None
    m3 = m3_table(summary, imma)
    if m3:
        write(out / "e11_m3.csv", M3_COLUMNS, m3)
        notes.append("M3 with C > 1: comm_ms includes exchanges that may overlap the product, "
                     "so the communication share is an upper bound of the exposed part.")
        for x in m3:
            vs = f"{x['ratio_vs_c1']:.5g}" if x["ratio_vs_c1"] != "" else "-"
            lines.append(f"E11_M3 n={x['n']} R={x['replicas']} exchange={x['exchange']} "
                         f"C={x['blocks']} bits={x['bits']} ms={x['step_ms']:.5g} "
                         f"comm={x['comm_share']:.4g} vs_c1={vs}")
    result = equality(root, summary, notes)
    if result is None:
        print("sbmc_e11: note: no replica files (raw/replicas), no equality comparison",
              file=sys.stderr)
        if has_new:
            notes.append("No replica files (raw/replicas): no equality comparison.")
            lines.append("E11_EQUAL compared=0 equal=0")
    else:
        rows, missing = result
        write(out / "e11_equal.csv", EQUAL_COLUMNS, rows)
        lines.append(f"E11_EQUAL compared={len(rows)} equal={sum(x['equal'] for x in rows)}")
        lines.extend(f"E11_EQUAL_DIFF {x['a']} vs {x['b']} first={x['first_diff']} "
                     f"rows={x['rows_a']}/{x['rows_b']}" for x in rows if not x["equal"])
        lines.extend(f"E11_EQUAL_MISSING {a} vs {b}" for a, b in missing)
    long = long_table(summary, notes)
    if long:
        write(out / "e11_long.csv", LONG_COLUMNS, long)
        lines.extend("E11_LONG n={n} R={replicas} p={ranks} short_over_long={short_over_long:.5g}"
                     .format(**x) for x in long)
    lines.extend(p2p_lines(root, summary, notes))
    rows = list(summary.values())
    if previous:
        table = previous_table(previous, rows)
        write(out / "e11_previous.csv", PREVIOUS_COLUMNS, table)
        values = [x["new_over_old"] for x in table]
        text = (f"median={stats.median(values):.5g} min={min(values):.5g} max={max(values):.5g}"
                if values else "median=- min=- max=-")
        lines.append(f"E11_PREVIOUS common={len(table)} {text}")
    if imma:
        roof = [dict(group=x["group"], variant=x["variant"], n=x["n"], replicas=x["replicas"],
                     ranks=x["ranks"], tops=x["tops"], imma_tops=imma,
                     imma_fraction=x["tops"] / (x["ranks"]*imma)) for x in rows]
        write(out / "e11_roof.csv", ROOF_COLUMNS, roof)
        best = max(roof, key=lambda x: x["imma_fraction"])
        lines.append("E11_ROOF imma={imma_tops:.5g} TOPS best={imma_fraction:.4g} {group} "
                     "{variant} N={n} R={replicas} p={ranks}".format(**best))
    if m3 or long:
        extra_plots(out / "plots", m3, long)
    for line in lines:
        print(line)
    return notes + lines


def extra_plots(folder, m3, long):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder.mkdir(exist_ok=True)
    colors = dict(nccl="#137b80", mpi="#ce6225")
    for n in sorted({x["n"] for x in m3}):
        data = [x for x in m3 if x["n"] == n]
        rs = sorted({x["replicas"] for x in data})
        fig, axes = plt.subplots(1, len(rs), figsize=(4.2*len(rs), 4), layout="constrained",
                                 squeeze=False)
        forms = sorted({(x["blocks"], x["bits"]) for x in data})
        for ax, r in zip(axes[0], rs):
            for k, e in enumerate(("nccl", "mpi")):
                pts = {(x["blocks"], x["bits"]): x for x in data
                       if x["replicas"] == r and x["exchange"] == e}
                pos = [i + (k - .5)*.4 for i, f in enumerate(forms) if f in pts]
                ms = [pts[f]["step_ms"] for f in forms if f in pts]
                comm = [pts[f]["comm_ms"] for f in forms if f in pts]
                if pos:
                    ax.bar(pos, ms, .38, color=colors[e], label=e)
                    ax.bar(pos, comm, .38, fill=False, hatch="//", edgecolor="black",
                           linewidth=0, label="comm (upper bound for C > 1)" if k == 0 else None)
            ax.set_xticks(range(len(forms)),
                          [f"c{c}" + (" bits" if b else "") for c, b in forms])
            ax.set(title=f"R={r}", ylabel="ms per step")
            ax.grid(axis="y", alpha=.2)
        axes[0][0].legend(fontsize="small")
        fig.suptitle(f"E11   M3   N={n}")
        fig.savefig(folder / f"m3_{n}.png", dpi=160)
        plt.close(fig)
    if long:
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        labels = [f"R={x['replicas']} p={x['ranks']}\nM={x['steps_long']}" for x in long]
        ax.bar(labels, [x["short_over_long"] for x in long], color="#137b80")
        ax.axhline(1, color="gray", ls="--")
        ax.set(ylabel="t(short) / t(long) per step",
               title=f"E11   long   N={', '.join(sorted({str(x['n']) for x in long}))}")
        ax.grid(axis="y", alpha=.2)
        fig.savefig(folder / "long.png", dpi=160)
        plt.close(fig)


def plots(folder, rows, scaling, perf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder.mkdir(exist_ok=True)
    for kind, filename, ylabel in (("strong", "strong_m2", "Speedup"),
                                   ("weak", "weak", "Efficiency"),
                                   ("nccl_vs_mpi", "nccl_vs_mpi", "MPI time / NCCL time")):
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        data = [x for x in scaling if x["type"] == kind]
        ax.axhline(2 if kind == "strong" else 1, color="gray", ls="--")
        for r in sorted({x["replicas"] for x in data}):
            series = sorted((x for x in data if x["replicas"] == r), key=lambda x: x["n"])
            if kind == "weak":
                ax.bar(str(r), series[0]["ratio"], color="#137b80")
            else:
                ax.plot([x["n"] for x in series], [x["ratio"] for x in series],
                        "o-", label=f"R={r}")
        if not data:
            ax.text(.5, .4, "No matched measurements", ha="center", transform=ax.transAxes)
        elif kind != "weak":
            ax.legend()
        mode = " / ".join(sorted({x["variant"] for x in data}))
        ax.set(xlabel="Replicas" if kind == "weak" else "Spins", ylabel=ylabel,
               title=f"E11   {kind.replace('_', ' ')}   {mode}")
        ax.grid(axis="y", alpha=.2)
        fig.savefig(folder / f"{filename}.png", dpi=160)
        plt.close(fig)
    data = [x for x in rows if x["ranks"] == 2 and x["variant"].startswith("m2")]
    fig, ax = plt.subplots(figsize=(9, max(3, len(data)*.35+1)), layout="constrained")
    labels = [f"{x['group']}  {x['variant']}  {x['n']} × {x['replicas']}" for x in data]
    share = [100*x["comm_share"] for x in data]
    ax.barh(labels, share, label="Communication", color="#ce6225")
    ax.barh(labels, [100-x for x in share], left=share, label="Compute", color="#137b80")
    ax.set(xlabel="Share of run time (%)", title="M2 on two ranks")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.06), ncol=2)
    fig.savefig(folder / "comm_share.png", dpi=160)
    plt.close(fig)
    path = folder / "allgather.png"
    if perf:
        fig, ax = plt.subplots(layout="constrained")
        ax.plot(sorted(perf), [perf[k] for k in sorted(perf)], "o-", label="In-place busbw")
        for v in ("m2-mpi", "m2-nccl"):
            pts = [x for x in data if x["variant"] == v and x["effective_gbps"] != ""]
            if pts:
                ax.scatter([2*(x["recv_bytes"]-8*x["replicas"]) for x in pts],
                           [x["effective_gbps"] for x in pts], label=v)
        ax.set(xscale="log", xlabel="Total sign bytes", ylabel="GB/s", title="All-gather")
        ax.legend()
        fig.savefig(path, dpi=160)
        plt.close(fig)
    else:
        path.unlink(missing_ok=True)


def write(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(dst, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def analyze(root, out, previous=None, micro=None):
    steps, groups, counts = read_runs(root / "e11.csv")
    ranks, panels = reports((root / "ranks.txt").read_text().splitlines(), groups)
    devices = telemetry((root / "gpu_log.csv").read_text().splitlines())
    path = root / "all_gather_perf.txt"
    perf = performance(path.read_text().splitlines()) if path.exists() else {}
    notes = []
    summary = summarize(groups, counts, ranks, panels, perf, notes)
    points = {(k[0],) + k[2:]: row for k, row in summary.items() if k[0] in VARIANTS}
    scaling = comparisons(points, steps, notes)
    rows = list(summary.values())
    out.mkdir(parents=True, exist_ok=True)
    write(out / "e11_summary.csv", list(rows[0]), rows)
    write(out / "e11_scaling.csv", SCALING, scaling)
    write(out / "e11_telemetry.csv",
          ["gpu", "samples", "ignored", "sm_mhz", "max_temp_c", "power_w"], devices)
    plots(out / "plots", rows, scaling, perf)
    lines = [f"E11   {len(rows)} configurations, {steps} steps, {len(scaling)} comparisons"]
    if steps == 5:
        lines.append("Smoke only. Ratios do not measure scaling across physical GPUs.")
    for row in rows:
        if row["group"] == "capacity":
            lines.append("Capacity N={n} R={replicas} p={ranks}: {step_ms:.5g} ms, "
                         "{tops:.5g} TOPS".format(**row))
    if perf:
        lines.append(f"Peak in-place busbw: {max(perf.values()):.4g} GB/s")
    lines.extend(notes)
    for row in scaling:
        line = "E11 {type} N={n} R={replicas} ratio={ratio:.5g}".format(**row)
        if row["efficiency"] != "":
            line += f" efficiency={row['efficiency']:.5g}"
        print(line)
        lines.append(line)
    if len(lines) > 40:
        lines = lines[:39] + ["See CSV files for all results."]
    lines += phase21(root, out, summary, previous, micro)
    (out / "analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("E11_DONE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e11", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--micro", type=Path)
    args = parser.parse_args()
    try:
        analyze(args.e11, args.out, args.previous, args.micro)
    except (OSError, ValueError, OverflowError, KeyError, csv.Error, ImportError) as error:
        print(f"sbmc_e11: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
