#!/usr/bin/env bash
# F18-R2. From the committed fase-18 root, repeat the same command after an interruption:
#   bash scripts/laptop/f18r2.sh "E8 on AC power, Performance profile"
# First run about 4.5 h: 3-4 h for 78 tuning points (F18-R1 step times), plus 40 min
# for evaluation, 10 min for dense timings and 20 min for the optional CPU comparison.
# At 3 h 20 min of tuning this gives 270 min. A fresh CUDA build adds time.
# Exit 0 PASS, 1 FAIL/STOP, 2 usage, 130 interrupted. One log folder per invocation.
set -uo pipefail
export LC_ALL=C

OUT=results/f18/r2
CAMPAIGN_OUT=results/f18/e8
CONFIG=bench/configs/f18_e8_tune.toml
PY=".venv/bin/python"
RUNNER=build/cuda/apps/sbmc_run
NVCC_BUILD=V13.4.92
EXPECTED_TESTS=63
MIN_POWER_W=55
POWER_SMI="${F18R2_POWER_SMI:-/mnt/c/Windows/system32/nvidia-smi.exe}"
POWER_W=""

SUMMARY=()
OUT_READY=0
LOGDIR=""
START=$SECONDS

say() {
  SUMMARY+=("$*")
}

progress() {
  printf '... %s\n' "$*" >&2
}

emit_summary() {
  local line failures=() details=() rest=()
  for line in "${SUMMARY[@]}"; do
    if [[ "$line" == "  "* || "$line" == STOP:* ]]; then
      details+=("$line")
    elif [[ "$line" == *": FAIL"* ]]; then
      failures+=("$line")
    else
      rest+=("$line")
    fi
  done
  local ordered=("${failures[@]}" "${details[@]}" "${rest[@]}")
  if [ "$OUT_READY" -eq 1 ]; then
    printf '%s\n' "${ordered[@]}" >"$OUT/summary.txt" || return 1
  fi
  printf '%s\n' "${ordered[@]}"
}

finish() {
  local verdict="$1" elapsed=$((SECONDS - START))
  say "F18R2_VERDICT: $verdict (total $elapsed s; full logs: ${LOGDIR:-not started})"
  emit_summary || exit 1
  if [ "$verdict" = PASS ]; then exit 0; fi
  exit 1
}

log_tail() {
  local line
  say "  see: $1"
  while IFS= read -r line; do
    say "  | $line"
  done < <(tail -n 5 "$1" | cut -c1-150)
}

stop() {
  say "STOP: $1"
  finish FAIL
}

# Porcelain quotes unusual paths and reports both ends of a rename with --no-renames.
outside_results() {
  awk '$0 != "" && $0 !~ /^.. "?results\/f18\/(e8|r2)\// {print substr($0, 4)}'
}

check_git_status() {
  local entries outside count
  if ! entries=$(git status --porcelain --no-renames --untracked-files=all); then
    say "GIT_STATUS: FAIL (git status failed)"
    return 1
  fi
  outside=$(printf '%s\n' "$entries" | outside_results | head -n 3 | paste -sd ' ' -)
  if [ -n "$outside" ]; then
    say "GIT_STATUS: FAIL (changes outside $CAMPAIGN_OUT/ and $OUT/: $outside)"
    return 1
  fi
  count=$(printf '%s\n' "$entries" | grep -c .)
  say "GIT_STATUS: PASS ($count entries in $CAMPAIGN_OUT/ and $OUT/)"
}

# The power limit (D8): the first "Current Power Limit" of nvidia-smi.exe -q -d POWER of Windows
# (the query --query-gpu=power.limit gives [N/A] in WSL on this laptop). Sets POWER_W or stops.
power_check() {
  local text value
  [ -x "$POWER_SMI" ] || stop "$POWER_SMI missing: the power limit cannot be read"
  text=$("$POWER_SMI" -q -d POWER 2>&1)
  printf '%s\n' "$text" >"$LOGDIR/power.log"
  value=$(printf '%s\n' "$text" | grep -m 1 'Current Power Limit' | sed 's/^[^:]*:[[:space:]]*//' |
    tr -d '\r')
  value=${value% W}
  if ! [[ "$value" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
    stop "Current Power Limit is '${value:-missing}', not a number of watts" "$LOGDIR/power.log"
  fi
  if ! awk -v v="$value" -v min="$MIN_POWER_W" 'BEGIN { exit !(v + 0 >= min + 0) }'; then
    stop "Current Power Limit $value W is below $MIN_POWER_W W: plug in the charger, set the$(
      ) power profile of Windows to the best performance and run again"
  fi
  POWER_W=$value
}

checks() {
  local branch commit entries outside bad_modes toolkit nvcc tool
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f "$CONFIG" ]; } ||
    stop "not in the root of the repository (F18-R2 applied?)"
  branch=$(git rev-parse --abbrev-ref HEAD 2>/dev/null) || stop "cannot read the Git branch"
  [ "$branch" = fase-18 ] || stop "branch $branch: the procedure runs on fase-18"
  commit=$(git rev-parse --short HEAD) || stop "cannot read the Git commit"
  mkdir -p "$OUT" "$HOME/sbmc_logs/f18r2" || stop "cannot create the results or logs directory"
  OUT_READY=1
  LOGDIR=$(mktemp -d "$HOME/sbmc_logs/f18r2/run.XXXXXXXX") || stop "cannot create a log folder"

  say "F18R2 $(date -u +%Y-%m-%dT%H:%M:%SZ) branch=$branch commit=$commit NOTES=$NOTES"
  entries=$(git status --porcelain --no-renames --untracked-files=all) ||
    stop "cannot check the working tree"
  outside=$(printf '%s\n' "$entries" | outside_results | head -n 3 | paste -sd ' ' -)
  [ -z "$outside" ] || stop "the tree is not clean, commit F18-R2 first: $outside"
  bad_modes=$(git ls-files -s | awk '$1 == "100755" && $0 !~ /\.sh$/') ||
    stop "cannot check the tracked file modes"
  if [ -n "$bad_modes" ]; then
    say "MODES: FAIL (non-shell executable files)"
    while IFS= read -r line; do say "  | $line"; done <<<"$bad_modes"
    stop "tracked non-.sh files have mode 100755"
  fi
  say "MODES: PASS"

  if ! grep -qs '"name"[[:space:]]*:[[:space:]]*"cuda"' CMakeUserPresets.json; then
    stop "cuda preset missing: run scripts/setup_cuda_pypi.sh"
  fi
  toolkit=$(sed -n \
    's/^[[:space:]]*"toolkit-root":[[:space:]]*"\(.*\)",\{0,1\}[[:space:]]*$/\1/p' \
    CMakeUserPresets.json)
  [ -x "$toolkit/bin/nvcc" ] || stop "no nvcc in '$toolkit': run scripts/setup_cuda_pypi.sh"
  "$toolkit/bin/nvcc" --version >"$LOGDIR/nvcc.log" 2>&1 ||
    stop "cannot query nvcc (see $LOGDIR/nvcc.log)"
  nvcc=$(grep -o 'V[0-9][0-9.]*' "$LOGDIR/nvcc.log" | tail -n 1)
  [ "$nvcc" = "$NVCC_BUILD" ] || stop "nvcc ${nvcc:-unknown}, expected $NVCC_BUILD"
  "$PY" -I -c 'import numpy, matplotlib' >"$LOGDIR/python.log" 2>&1 ||
    stop "NumPy or matplotlib missing in .venv: run scripts/setup_python.sh"
  power_check
  say "POWER: PASS ($POWER_W W)"
  for tool in G23 G58 G60 G22 G63 G55; do
    [ -s "data/raw/gset/$tool" ] ||
      stop "data/raw/gset/$tool missing: run scripts/fetch_data.sh --gset"
  done
  [ -s results/f11/e2/selected.csv ] || stop "missing results/f11/e2/selected.csv for E8"
}

build_cuda() {
  local head version
  head=$(git rev-parse HEAD) || stop "cannot read HEAD"
  if [ -x "$RUNNER" ] && [ -x build/cuda/apps/sbmc_spectrum ] &&
    version=$("$RUNNER" --version 2>/dev/null) &&
    [[ "$version " == "sbmc_run git_hash=$head dirty=0 "* ]]; then
    say "BUILD_cuda: REUSE (clean HEAD)"
    return
  fi
  local start=$SECONDS phase log warnings total failed skipped counts
  local -a build_command
  progress "build and ctest of cuda"
  rm -rf -- build/cuda || stop "cannot remove the cuda build tree"
  for phase in configure build ctest; do
    log="$LOGDIR/cuda_$phase.log"
    case "$phase" in
      configure) build_command=(cmake --preset cuda) ;;
      build) build_command=(cmake --build --preset cuda) ;;
      ctest) build_command=(ctest --preset cuda) ;;
    esac
    if ! "${build_command[@]}" 2>&1 | tee "$log" >&2; then
      say "BUILD_cuda: FAIL ($phase)"
      log_tail "$log"
      stop "cuda $phase failed"
    fi
  done
  warnings=$(cat "$LOGDIR/cuda_configure.log" "$LOGDIR/cuda_build.log" | grep -ci warning)
  counts=$(sed -n 's/.*tests passed, \([0-9]*\) tests failed out of \([0-9]*\).*/\1 \2/p' "$log")
  read -r failed total <<<"$counts"
  skipped=$(grep -c '\*\*\*Skipped' "$log")
  if [ "${total:-0}" -ne "$EXPECTED_TESTS" ] || [ "${failed:-1}" -ne 0 ] ||
    [ "$skipped" -ne 0 ] || [ "$warnings" -ne 0 ]; then
    say "BUILD_cuda: FAIL (registered ${total:-unknown}, expected $EXPECTED_TESTS," \
      "failed ${failed:-unknown}, skipped $skipped, warnings $warnings)"
    stop "cuda build or ctest did not meet the acceptance checks (see $LOGDIR/)"
  fi
  say "BUILD_cuda: PASS ($total/$total, skipped 0, warnings 0, $((SECONDS - start)) s)"
}

# Commit timing.csv atomically. With a partial grid, reuse complete CSV and report pairs.
timings() {
  "$PY" -I -B - "$RUNNER" "$CAMPAIGN_OUT/timing" "$LOGDIR" "$NOTES" <<'PYTHON'
import csv
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys

runner, directory, logs, notes = sys.argv[1:]
out = Path(directory)
out.mkdir(parents=True, exist_ok=True)
table = out / "timing.csv"
variants = ("g6-fp32", "g6-tf32", "g6-fp16", "g6-bf16", "g1", "g2")
grid = [(n, v, r) for n in (8000, 20000) for v in variants
        for r in (1, 4, 16, 64, 256, 1024, 2048)]


def timing(n, v, r):
    key = f"dense_{n}_{v}_{r}"
    path = out / (key + ".csv")
    report = out / (key + ".algorithm")
    if not (path.exists() and report.exists()):
        tmp = path.with_suffix(".tmp")
        tmp.unlink(missing_ok=True)
        report.unlink(missing_ok=True)
        log = Path(logs) / (key + ".log")
        print(f"... {key}", file=sys.stderr, flush=True)
        method = ["--algo", "bsb", "--eval-every", "0"] if v.startswith("g6-") else [
            "--algo", "dsb"]
        cmd = [runner, "--dense", str(n), "--instance-seed", "1", "--variant", v,
               *method, "--replicas", str(r), "--steps", "20", "--warmup", "1", "--reps", "3",
               "--dt", "1.25", "--c0", "auto", "--seed", "1", "--target", "none",
               "--no-telemetry", "--notes", notes, "--out", str(tmp)]
        with log.open("w") as stream:
            subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True)
        algorithm = "NN"
        if v != "g1":
            match = re.search(rf"^sbmc_run: {v} call=2 .* algorithm=(.+)$", log.read_text(), re.M)
            if not match:
                raise ValueError(f"{log}: missing algorithm of the first recorded repetition")
            algorithm = match[1]
        path_in = tmp
    else:
        path_in = path
        algorithm = report.read_text().strip()
    with path_in.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if ([x["rep"] for x in rows] != ["0", "1", "2"] or not algorithm
            or any(x["variant"] != v or int(x["replicas"]) != r or int(x["n"]) != n
                   or int(x["steps"]) != 20 for x in rows)):
        raise ValueError(f"{path_in}: invalid timing rows")
    values = [float(x["t_run_ms"]) / 20 for x in rows]
    if not all(math.isfinite(x) and x > 0 for x in values):
        raise ValueError(f"{path_in}: invalid timing")
    if path_in != path:
        path_in.replace(path)
        marker = report.with_suffix(".algorithm.tmp")
        marker.write_text(algorithm + "\n")
        marker.replace(report)
    return n, v, r, statistics.median(values), algorithm


if not table.exists():
    results = [timing(*key) for key in grid]
    temp = table.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["n", "variant", "R", "ms_per_step", "algorithm"])
        writer.writerows(results)
    temp.replace(table)
    for n, v, r in grid:
        (out / f"dense_{n}_{v}_{r}.algorithm").unlink(missing_ok=True)
with table.open(newline="") as stream:
    data = list(csv.DictReader(stream))
times = {(int(x["n"]), x["variant"], int(x["R"])): float(x["ms_per_step"]) for x in data}
if len(data) != len(grid) or set(times) != set(grid) or not all(
        math.isfinite(t) and t > 0 for t in times.values()):
    raise ValueError(f"{table}: incomplete or invalid timing grid")
for n in (8000, 20000):
    for r in (1, 2048):
        line = " ".join(f"{v}={times[n, v, r]:.6g}" for v in variants)
        print(f"DENSE n={n} R={r} ms_per_step {line}")
PYTHON
}

# Commands write their full output to the per-invocation log. Preserve the runner's checkpoints.
run_logged() {
  local key=$1 pattern=$2 status=0 line log="$LOGDIR/$1.log"
  shift 2
  progress "$key"
  "$@" >"$log" 2>&1 || status=$?
  if [ "$status" -eq 130 ]; then exit 130; fi
  if [ "$status" -ne 0 ]; then
    log_tail "$log"
    stop "$key failed (exit $status), rerun the same command to resume"
  fi
  if [ -n "$pattern" ]; then
    while IFS= read -r line; do say "$line"; done < <(grep -E "$pattern" "$log")
  fi
}

campaign() {
  run_logged "run_$1" "" "$PY" -I -B python/sbmc_campaign.py run \
    "bench/configs/f18_e8_$1.toml" --notes "$NOTES"
}

trap 'exit 130' INT TERM
NOTES=${1:-F18-R2 E8 overnight}
if (( $# > 1 )) || [[ "$NOTES" == *'<'* || "$NOTES" == *'>'* ||
  "$NOTES" == *$'\n'* || "$NOTES" == *$'\r'* ]]; then
  echo 'usage: bash scripts/laptop/f18r2.sh [NOTES without angle brackets or line breaks]' >&2
  exit 2
fi
while IFS= read -r name; do unset "$name"; done < <(compgen -v OMP_)
checks
build_cuda
progress "dense timings"
if ! timings >"$LOGDIR/timing.log" 2>&1; then
  log_tail "$LOGDIR/timing.log"
  stop "dense timings failed, rerun the same command to resume"
fi
while IFS= read -r line; do say "$line"; done < <(grep '^DENSE ' "$LOGDIR/timing.log")
campaign tune
run_logged tune '^E2 ' "$PY" -I -B python/sbmc_e2.py analyze "$CONFIG"
grep -qx E2_DONE "$LOGDIR/tune.log" || stop "missing E2_DONE"
for precision in fp32 tf32 fp16 bf16; do
  campaign "$precision"
done
# This independent reference never decides whether E8 passes.
progress "optional CPU reference"
ref_log="$LOGDIR/sbref.log"
status=0
"$PY" -I -B python/sbmc_sbref.py check bench/configs/f18_sbref.toml --notes "$NOTES" \
  >"$ref_log" 2>&1 || status=$?
if [ "$status" -eq 130 ]; then exit 130; fi
while IFS= read -r line; do say "$line"; done < <(grep -E '^SBREF( |_)' "$ref_log")
if [ "$status" -ne 0 ] || ! grep -Eq '^SBREF_VERDICT: (INFO|SKIP)' "$ref_log"; then
  say "SBREF: unavailable (exit $status, see $ref_log)"
fi
run_logged e8 '^E8 ' "$PY" -I -B python/sbmc_e8.py analyze
grep -qx E8_DONE "$LOGDIR/e8.log" || stop "missing E8_DONE"
check_git_status || finish FAIL
finish PASS
