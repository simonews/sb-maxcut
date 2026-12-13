"""Analyze E11 strong scaling, weak scaling, exchange cost and dense capacity.

Usage: python -I -B python/sbmc_e11.py --e11 DIR --out DIR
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
from sbmc_tts import RESULTS_COLUMNS_2  # noqa: E402

VARIANTS = dict(g2="g2", strong="m2-nccl", m1="m1-g2", mpi="m2-mpi",
                weak="m2-nccl", capacity="m2-nccl")
SCALING = ("type", "n", "replicas", "base_n", "base_variant", "variant", "base_ms", "step_ms",
           "ratio", "efficiency", "base_share", "comm_share")


def number(value):
    x = float(value)
    if not math.isfinite(x) or x < 0:
        raise ValueError(f"invalid measurement {value}")
    return x


def read_runs(path):
    groups = defaultdict(list)
    steps = None
    with path.open(newline="", encoding="utf-8") as src:
        reader = csv.DictReader(src, strict=True)
        if reader.fieldnames != RESULTS_COLUMNS_2:
            raise ValueError("expected schema 2 columns")
        for row in reader:
            if None in row or None in row.values() or row["schema_version"] != "2":
                raise ValueError("invalid schema 2 row")
            tag = row["run_tag"]
            group = tag.removeprefix("e11_")
            if group not in VARIANTS or tag != "e11_" + group:
                raise ValueError(f"unknown tag {tag}")
            m, n, r, p = (int(row[k]) for k in ("steps", "n", "replicas", "ranks"))
            if m not in (5, 20) or steps not in (None, m):
                raise ValueError("inconsistent steps")
            steps = m
            variant = row["variant"]
            fallback = m == 5 and p == 2 and group in ("strong", "weak", "capacity")
            if variant != VARIANTS[group] and not (fallback and variant == "m2-mpi"):
                raise ValueError(f"inconsistent variant {variant} for {group}")
            if (min(n, r) < 1 or p not in (1, 2) or (group == "g2" and p != 1)
                    or (group in ("weak", "mpi") and p != 2)):
                raise ValueError("invalid dimensions or ranks")
            run = number(row["t_run_ms"])
            if not run:
                raise ValueError("zero run time")
            comm = row["t_comm_ms"]
            if group == "g2" and not comm:
                comm = "0"
            groups[group, variant, n, r, p].append((run / m, number(comm) / m))
    if not groups:
        raise ValueError("no measurements")
    return steps, groups


def reports(lines, groups):
    """Match marked calls, or unmarked contiguous calls in campaign order."""
    keys = [key for key in groups if key[1].startswith("m2-")]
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
        if not line.startswith("sbmc_multi: m2 call="):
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
        if (rank not in range(p) or int(fields["size"]) != p or int(fields["rows"]) != rows
                or int(fields["replicas"]) != r or "m2-" + fields["exchange"] != variant):
            raise ValueError(f"inconsistent rank rows or layout for {key}")
        data[key][rank].append(number(fields["comm_ms"]))
        if rank == 0 and ("panels" in fields or "panel_rows" in fields):
            count, rows = int(fields["panels"]), int(fields["panel_rows"])
            if (not 0 < rows <= loc or rows % 128 or count != (loc + rows - 1) // rows
                    or panels.setdefault(key, (count, rows)) != (count, rows)):
                raise ValueError(f"inconsistent panel layout for {key}")
    return data, panels


def performance(lines):
    """nccl-tests columns: size, count, type, op, root and two sets of four metrics."""
    points = {}
    for line in lines:
        cells = line.split()
        if len(cells) >= 13 and cells[0].isdigit() and cells[1].isdigit():
            if cells[12] not in ("0", "N/A"):
                raise ValueError("all_gather_perf validation failed")
            points[int(cells[0])] = number(cells[11])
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


def summarize(groups, steps, ranks, panels, perf, notes):
    import numpy as np
    result = {}
    for key, times in groups.items():
        group, variant, n, r, p = key
        low, med, high = np.percentile(times, [25, 50, 75], axis=0)
        row = dict(group=group, variant=variant, n=n, replicas=r, ranks=p, steps=steps,
                   reps=len(times), step_ms=med[0], step_q1_ms=low[0], step_q3_ms=high[0],
                   comm_ms=med[1], comm_q1_ms=low[1], comm_q3_ms=high[1],
                   comm_share=med[1]/med[0], tops=2*n*n*r/(med[0]*1e9),
                   rows_0="", rows_1="", comm_ms_0="", comm_ms_1="", recv_bytes="",
                   effective_gbps="", perf_size="", busbw_gbps="", panels="", panel_rows="")
        if variant.startswith("m2-"):
            row["panels"], row["panel_rows"] = panels.get(key, ("", ""))
            loc = ((n + 128*p - 1) // (128*p)) * 128
            for h in range(p):
                values = ranks.get(key, {}).get(h, [])
                if len(values) < len(times):
                    notes.append(f"Incomplete rank reports: {key} rank {h}")
                    continue
                row[f"rows_{h}"] = max(0, min(loc, n - h*loc))
                row[f"comm_ms_{h}"] = stats.median(values[-len(times):])
            size = (p-1)*loc*r + 8*r
            row["recv_bytes"] = size
            if med[1]:
                row["effective_gbps"] = size / (med[1]*1e6)
            if perf and p == 2:
                nearest = min(perf, key=lambda x: abs(x - p*loc*r))
                row.update(perf_size=nearest, busbw_gbps=perf[nearest])
        result[group, n, r, p] = row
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


def analyze(root, out):
    steps, groups = read_runs(root / "e11.csv")
    ranks, panels = reports((root / "ranks.txt").read_text().splitlines(), groups)
    devices = telemetry((root / "gpu_log.csv").read_text().splitlines())
    path = root / "all_gather_perf.txt"
    perf = performance(path.read_text().splitlines()) if path.exists() else {}
    notes = []
    points = summarize(groups, steps, ranks, panels, perf, notes)
    scaling = comparisons(points, steps, notes)
    rows = list(points.values())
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
    (out / "analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("E11_DONE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e11", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        analyze(args.e11, args.out)
    except (OSError, ValueError, OverflowError, KeyError, csv.Error, ImportError) as error:
        print(f"sbmc_e11: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
