#!/usr/bin/env bash
# Strong scaling on runs of minutes on the laptop: the same work on the CPU with 1, 2, 4, 8 and 16
# threads (AVX-VNNI), then on the GPU with FP32, INT8 and one-bit products. Complete graph with 20000
# nodes, J = +-1, 1024 replicas, discrete bifurcation, 200 steps. Every run must give the same cuts,
# repetition by repetition. At the end, one run of 60000 steps on the GPU, about five minutes without
# a pause, checks that the time per step does not grow when the GPU is hot.
#
# Usage: scripts/laptop/scaling_long.sh [--reps K] [--binary FILE] [--out DIR]
#   --reps K   repetitions of every configuration (default 3: about 105 minutes; 1: about 40)
# A complete configuration is not run again: after an interruption, launch the same command.
# Exit status: 0 when every run is complete and the cuts agree.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "$root"
reps=3
binary=build/cuda/apps/sbmc_run
out=results/f22/scaling
while (($# > 0)); do
  case "$1" in
    --reps) reps="$2"; shift 2 ;;
    --binary) binary="$2"; shift 2 ;;
    --out) out="$2"; shift 2 ;;
    *) sed -n '2,11p' "${BASH_SOURCE[0]}"; exit 2 ;;
  esac
done
[[ "$reps" =~ ^[1-9][0-9]*$ ]] || { echo "scaling_long: --reps must be a positive integer" >&2; exit 2; }
[[ -x "$binary" ]] || { echo "scaling_long: missing $binary, build with: cmake --build --preset cuda" >&2; exit 1; }
mkdir -p "$out"

if watt="$(nvidia-smi --query-gpu=enforced.power.limit --format=csv,noheader,nounits 2>/dev/null)"; then
  echo "GPU power limit: ${watt} W"
  if ((${watt%%.*} < 80)); then
    echo "scaling_long: low power limit: plug in the charger and choose the Performance profile" >&2
    exit 1
  fi
fi
{ date -u +%FT%TZ; git rev-parse HEAD; nvidia-smi 2>/dev/null || true; lscpu; } >"$out/environment.txt"

common=(--dense 20000 --instance-seed 1 --algo dsb --replicas 1024 --dt 1.25 --c0 auto --seed 1
  --target none --warmup 0)

# measure NAME REPETITIONS EXPECTED ARGUMENTS...
measure() {
  local name="$1" count="$2" expected="$3" file="$out/$1.csv"
  shift 3
  if [[ -f "$file" && "$(wc -l <"$file")" -eq $((count + 1)) ]]; then
    echo "$(date +%H:%M)  $name: already complete"
    return
  fi
  echo "$(date +%H:%M)  $name: $count x about $expected"
  rm -f "$file" "$file.part"
  "$binary" "${common[@]}" --reps "$count" "$@" --out "$file.part" >"$out/$name.log" 2>&1 ||
    { echo "scaling_long: $name failed, see $out/$name.log" >&2; exit 1; }
  mv "$file.part" "$file"
  sleep "${SBMC_PAUSE_S:-20}" # the CPU and the GPU share the cooling
}

measure gpu_1bit "$reps" "1 s" --variant g9 --steps 200
measure gpu_int8 "$reps" "3 s" --variant g2 --steps 200
measure gpu_fp32 "$reps" "23 s" --variant g1 --steps 200
measure cpu_t16 "$reps" "2 min" --variant c4 --threads 16 --steps 200
measure cpu_t8 "$reps" "3 min" --variant c4 --threads 8 --steps 200
measure cpu_t4 "$reps" "4 min" --variant c4 --threads 4 --steps 200
measure cpu_t2 "$reps" "7 min" --variant c4 --threads 2 --steps 200
measure cpu_t1 "$reps" "14 min" --variant c4 --threads 1 --steps 200
measure gpu_1bit_60000 1 "5 min" --variant g9 --steps 60000

python3 - "$out" <<'PY' | tee "$out/summary.txt"
import csv
import statistics
import sys
from pathlib import Path

folder = Path(sys.argv[1])
names = {
    "cpu_t1": "CPU, 1 thread",
    "cpu_t2": "CPU, 2 threads",
    "cpu_t4": "CPU, 4 threads",
    "cpu_t8": "CPU, 8 threads",
    "cpu_t16": "CPU, 16 threads",
    "gpu_fp32": "GPU, FP32",
    "gpu_int8": "GPU, INT8",
    "gpu_1bit": "GPU, one bit",
}


def read(name):
    with (folder / f"{name}.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


rows = {name: read(name) for name in names}
seconds = {name: [float(r["t_run_ms"]) / 1e3 for r in rows[name]] for name in names}
median = {name: statistics.median(seconds[name]) for name in names}
print(f"\n{'configuration':<17}{'run (s)':>9}{'min-max (s)':>18}{'vs 1 thread':>13}{'vs 16 threads':>15}  best cuts")
for name, label in names.items():
    span = f"{min(seconds[name]):.2f}-{max(seconds[name]):.2f}"
    one, all_threads = median["cpu_t1"] / median[name], median["cpu_t16"] / median[name]
    cuts = " ".join(r["best_cut"] for r in rows[name])
    print(f"{label:<17}{median[name]:>9.2f}{span:>18}{one:>12.1f}x{all_threads:>14.1f}x  {cuts}")

hot = read("gpu_1bit_60000")[0]
hot_step = float(hot["t_run_ms"]) / int(hot["steps"])
step = median["gpu_1bit"] * 1e3 / int(rows["gpu_1bit"][0]["steps"])
print(f"\nGPU, one bit, {hot['steps']} steps: {float(hot['t_run_ms']) / 1e3:.1f} s, {hot_step:.3f} ms per step "
      f"(short runs: {step:.3f}), best cut {hot['best_cut']}")
print(f"  mean clock {hot['sm_clock_avg_mhz'] or '-'} MHz, max {hot['temp_max_c'] or '-'} C, "
      f"mean {hot['power_avg_w'] or '-'} W")

results = {tuple((r["rep"], r["best_cut"], r["mean_cut"]) for r in rows[name]) for name in names}
same = len(results) == 1
print("\nCuts of the runs with the same work:", "identical" if same else "DIFFERENT")
sys.exit(0 if same else 1)
PY
echo "scaling_long: OK, results in $out"
