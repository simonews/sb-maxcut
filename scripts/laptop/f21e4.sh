#!/usr/bin/env bash
# F21-R3: E4 of phase 21 on the frozen code of the tag fase-20 (reference document 14.2, 14.3 and
# 14.5, plots 3 and 4): the time per step of every variant against R and its place on the
# measured roofline, with repetitions of about 2 s, one equal warm-up, 5 repetitions, the
# telemetry of sbmc_run, a continuous log of nvidia-smi and the roofs measured at the start and
# at the end; E4b repeats the anomaly of G9 at n 32000 with repetitions of 10 s.
# Run it in WSL from the branch fase-21, after the commit of F21-R3, with driver 621.47, the
# charger plugged in and the Performance profile of Windows (the power limit must be 55 W or more);
# it does not need the results of E2 or E3 (scripts/laptop/f21all.sh runs it after them):
#   bash scripts/laptop/f21e4.sh "NOTES"
# NOTES: one line, without < or >, for sbmc_run, sbmc_bench and the summary.
#
# Steps (a STOP ends the run):
#  1. Checks: branch fase-21; tree clean outside results/f21/; no tracked non-.sh file with mode
#     100755; FROZEN (f21_frozen_check of scripts/laptop/f21common.sh); CMakeUserPresets.json with
#     nvcc V13.4.92; driver 621.47; power limit 55 W or more; .venv with NumPy and matplotlib;
#     data/gset/G81 with the SHA-256 of data/gset/SHA256SUMS.
#  2. Build of the cuda preset and ctest 76/76 (f21_build_cuda of f21common.sh, with sbmc_bench
#     and sbmc_trajectory), reused when results/f21/build_summary.txt has the fingerprint of the
#     code.
#  3. power_start.txt (nvidia-smi.exe -q -d POWER,CLOCK, at the first launch), gpu_log.csv
#     (nvidia-smi of WSL with the fields of src/gpu/gpu_sampler.hpp every 1000 ms in the
#     background for the whole GPU part, appended at every launch, closed at the exit), the roofs
#     of the start (sbmc_bench bandwidth, then compute, --round 1, micro_start.csv; reused when
#     complete), the sweep of 408 points (python/sbmc_e4.py: the plan, the probes, the steps of
#     every point for repetitions of about 2000 ms), E4b after the block at 32000, then, when every
#     point and launch is complete, the roofs of the end (--round 2, micro_end.csv, rewritten) and
#     power_end.txt. Resumable: the complete points are skipped, an incomplete one is run again
#     (its CSV and log rewritten). A point that fails twice (exit status not 0 or not 5 rows of the
#     steps of the plan) stops its series: a FAILED line, verdict FAIL, the next series.
#  4. python/sbmc_e4.py analyze (results/f21/e4/analysis.txt).
#  5. The summary on stdout and in results/f21/r3/summary.txt: header, MODES, FROZEN, BUILD, DATA,
#     ROOFS_START, POINTS <complete>/408 probes=<n>/35, FAILED (the stopped series),
#     REPORTS <lines call= present>/<expected> (6 per point and per launch of E4b, the GPU series
#     but g1), TELEMETRY <GPU rows with a clock>/<GPU rows>, E4B <complete>/6, ROOFS_END, the lines
#     of analysis.txt but FRACTION, ANALYSIS, GIT_STATUS, F21E4_VERDICT.
# PASS: the checks and the build, 408 points and 6 launches of E4b complete, every report line and
# the telemetry present, both rounds of the roofs PASS, the analysis with exit 0 and no change in
# git outside results/f21/. Exit 0 PASS, 1 FAIL or STOP, 2 usage, 130 interrupt.
#
# Estimated duration, about 2.6 h: GPU 1.76 h = 312 dense points x (6 runs x 2 s + preparation and
# generation, 2 s at 8000 and 7 s at 20000) + 36 points at 32000 x (12 s + 12 s) + 24 points on
# G81 x 13 s; CPU about 0.6 h, more than the 2 s per repetition because M >= 20: C1 at n 20000
# needs about 1.2 to 1.45 s per step with R <= 256 (one round of blocks; 2.9 s at R 1024, F20-R4),
# so about 24 to 29 s per repetition, C4 2.6 to 3 times less; probes, E4b (6 x 6 x 10 s) and the
# roofs about 0.25 h. Times per step from results/f18/e8/timing, results/f12/r2 and F20-R4.
# Full logs: ~/sbmc_logs/f21e4/<date and time>/, one folder per launch.
# What goes to git afterwards: all of results/f21/e4 (runs/ with the CSV and log of every point,
# e4b/, micro_start.csv, micro_end.csv, gpu_log.csv, power_*.txt, the CSV files of the analysis,
# analysis.txt, plots/) and results/f21/r3/, with results/f21/build_summary.txt.
# F21E4_PY, F21E4_POWER_SMI, F21E4_RUN, F21E4_BENCH and F21E4_SMI are for tests in a sandbox only.
set -uo pipefail
export LC_ALL=C

OUT=results/f21/r3
E4=results/f21/e4
PY="${F21E4_PY:-.venv/bin/python}"
POWER_SMI="${F21E4_POWER_SMI:-/mnt/c/Windows/system32/nvidia-smi.exe}"
RUN="${F21E4_RUN:-build/cuda/apps/sbmc_run}"
BENCH="${F21E4_BENCH:-build/cuda/apps/sbmc_bench}"
SMI="${F21E4_SMI:-nvidia-smi}"
F21_BUILD_APPS="sbmc_bench sbmc_trajectory"
TOTAL_POINTS=408
TOTAL_PROBES=35
TOTAL_E4B=6
GPU_LOG_FIELDS="timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,$(
  )utilization.gpu,clocks_event_reasons.active"
E4B_TILE=k256_128x64

SUMMARY=()
FAILED=()
OUT_READY=0
LOGDIR=""
START=$SECONDS
H_BRANCH=unknown
H_COMMIT=unknown
H_GPU=unknown
H_DRIVER=unknown
H_POWER=unknown
H_DATE=$(date -u +%Y-%m-%dT%H:%M:%SZ)
NOTES=""
DATA_LINE=""
GPU_LOG_PID=""

say() {
  SUMMARY+=("$*")
}

progress() {
  printf '... %s\n' "$*" >&2
}

# The header first, then the ": FAIL" lines, the STOP and detail lines, the rest in order and
# the verdict line last.
emit_summary() {
  local line failures=() details=() rest=() last=() header
  header=$(printf 'F21E4 %s branch=%s commit=%s gpu="%s" driver=%s power_limit=%s NOTES=%s' \
    "$H_DATE" "$H_BRANCH" "$H_COMMIT" "$H_GPU" "$H_DRIVER" "$H_POWER" "$NOTES")
  for line in "${SUMMARY[@]}"; do
    if [[ "$line" == F21E4_VERDICT:* ]]; then
      last+=("$line")
    elif [[ "$line" == "  "* || "$line" == STOP:* ]]; then
      details+=("$line")
    elif [[ "$line" == *": FAIL"* ]]; then
      failures+=("$line")
    else
      rest+=("$line")
    fi
  done
  local ordered=("$header" "${failures[@]}" "${details[@]}" "${rest[@]}" "${last[@]}")
  if [ "$OUT_READY" -eq 1 ]; then
    printf '%s\n' "${ordered[@]}" >"$OUT/summary.txt" || return 1
  fi
  printf '%s\n' "${ordered[@]}"
}

stop_gpu_log() {
  if [ -n "$GPU_LOG_PID" ]; then
    kill "$GPU_LOG_PID" 2>/dev/null
    wait "$GPU_LOG_PID" 2>/dev/null
    GPU_LOG_PID=""
  fi
}

finish() {
  local verdict="$1" elapsed=$((SECONDS - START))
  stop_gpu_log
  say "F21E4_VERDICT: $verdict (total $elapsed s; full logs: ${LOGDIR:-not started})"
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

# The plan and the counters of python/sbmc_e4.py (plan_main), from the repository root.
plan() {
  "$PY" -I -B -c 'import sys; sys.path.insert(0, "python"); import sbmc_e4
sys.exit(sbmc_e4.plan_main(sys.argv[1:]))' "$@"
}

# 1. Check the repository, the frozen code, the toolkit, the driver, the power and the data.
checks() {
  local frozen
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f python/sbmc_e4.py ] &&
    [ -f scripts/laptop/f21common.sh ]; } ||
    stop "not in the root of the repository (F21-R3 applied?)"
  # shellcheck source=scripts/laptop/f21common.sh
  . scripts/laptop/f21common.sh
  H_BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null) || stop "cannot read the Git branch"
  [ "$H_BRANCH" = fase-21 ] || stop "branch $H_BRANCH: the procedure runs on fase-21"
  H_COMMIT=$(git rev-parse --short HEAD) || stop "cannot read the Git commit"
  f21_tree_check "commit F21-R3 first (only results/f21/ may have changes)"
  mkdir -p "$OUT" "$E4" "$HOME/sbmc_logs/f21e4" ||
    stop "cannot create the results or logs directory"
  OUT_READY=1
  LOGDIR=$(mktemp -d "$HOME/sbmc_logs/f21e4/$(date +%Y-%m-%d_%H%M%S).XXXXXX") ||
    stop "cannot create a log folder"

  f21_modes_check
  if frozen=$(f21_frozen_check); then
    say "$frozen"
  else
    say "$frozen"
    stop "the solver code is not the frozen code of $FROZEN_TAG (D1): nothing was run"
  fi
  f21_toolkit_check
  f21_driver_check
  f21_power_check
  env | grep '^OMP_' >"$LOGDIR/env.log" || true
  f21_python_check
  f21_gset_check G81
  DATA_LINE="DATA: PASS (data/gset/G81 with the SHA-256 of data/gset/SHA256SUMS)"
}

# The micro CSV of a round is complete: header of micro schema 1, no FAIL row, PASS rows of the
# DRAM read (1024 MiB), the L2 read (8 MiB), ffma, imma, hmma, popc and bmma, bmma256 PASS or
# SKIP, all of the round. Prints the reason when it is not.
micro_complete() {
  "$PY" -I -B - "$1" "$2" <<'PY'
import csv
import sys

sys.path.insert(0, "python")
from sbmc_micro import MICRO_COLUMNS

path, round_ = sys.argv[1], sys.argv[2]
try:
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        header = reader.fieldnames
except OSError as error:
    print(f"cannot read {path}: {error.strerror}")
    sys.exit(1)
if header != MICRO_COLUMNS:
    print("not micro schema 1")
    sys.exit(1)
if any(r["check"] == "FAIL" for r in rows) or any(r["round"] != round_ for r in rows):
    print(f"a FAIL row or a row of another round than {round_}")
    sys.exit(1)
needed = [("bandwidth", "read", str(1024 << 20)), ("bandwidth", "read", str(8 << 20))]
needed += [("compute", k, "") for k in ("ffma", "imma", "hmma", "popc", "bmma")]
missing = [f"{b} {k} {s}".strip() for b, k, s in needed
           if not any(r["bench"] == b and r["kernel"] == k and r["size_bytes"] == s
                      and r["check"] == "PASS" for r in rows)]
wide = [r["check"] for r in rows if r["bench"] == "compute" and r["kernel"] == "bmma256"]
if len(wide) != 1 or wide[0] not in ("PASS", "SKIP"):
    missing.append("bmma256 (PASS or SKIP)")
if missing:
    print("missing: " + ", ".join(missing))
    sys.exit(1)
print(f"7 roofs PASS, bmma256 {wide[0]}")
PY
}

# The roofs of a round: sbmc_bench bandwidth, then compute, into a new file.
measure_roofs() {
  local file=$1 round=$2 kind
  rm -f -- "$file"
  for kind in bandwidth compute; do
    progress "sbmc_bench $kind --round $round"
    "$BENCH" "$kind" --round "$round" --notes "$NOTES" --out "$file" \
      >"$LOGDIR/bench_${kind}_$round.log" 2>&1
  done
}

roofs_start() {
  local file="$E4/micro_start.csv" reason
  if [ -f "$file" ] && reason=$(micro_complete "$file" 1); then
    say "ROOFS_START: PASS (reused $file: $reason)"
    return
  fi
  measure_roofs "$file" 1
  if reason=$(micro_complete "$file" 1); then
    say "ROOFS_START: PASS (measured: $reason)"
  else
    say "ROOFS_START: FAIL ($reason)"
    log_tail "$LOGDIR/bench_compute_1.log"
    stop "the roofs of the start are not complete: nothing was measured (rerun to repeat them)"
  fi
}

roofs_end() {
  local file="$E4/micro_end.csv" reason
  measure_roofs "$file" 2
  if reason=$(micro_complete "$file" 2); then
    say "ROOFS_END: PASS ($reason)"
    return 0
  fi
  say "ROOFS_END: FAIL ($reason)"
  log_tail "$LOGDIR/bench_compute_2.log"
  return 1
}

start_gpu_log() {
  local file="$E4/gpu_log.csv"
  [ -s "$file" ] || printf '%s\n' "$GPU_LOG_FIELDS" >"$file"
  "$SMI" --query-gpu="$GPU_LOG_FIELDS" --format=csv,noheader,nounits -i 0 -lms 1000 \
    >>"$file" 2>>"$LOGDIR/gpu_log.err" &
  GPU_LOG_PID=$!
}

power_snapshot() {
  "$POWER_SMI" -q -d POWER,CLOCK >"$1" 2>&1 || progress "nvidia-smi.exe -q failed for $1"
}

# One run of sbmc_run into CSV (and its .log), tried twice; success when the plan says complete.
# Arguments: the CSV, the command of the plan that checks it, then the options of sbmc_run.
run_checked() {
  local csv=$1 check=$2 try rc state
  shift 2
  for try in 1 2; do
    rm -f -- "$csv" "${csv%.csv}.log"
    "$RUN" "$@" --notes "$NOTES" --out "$csv" >>"$LOGDIR/sbmc_run.log" 2>"${csv%.csv}.log"
    rc=$?
    # shellcheck disable=SC2086  # the check is a command of the plan with its arguments
    state=$(plan $check)
    if [ "$rc" -eq 0 ] && [[ "$state" == 1 || "$state" == *" 1" ]]; then
      return 0
    fi
    progress "failed (exit $rc, plan: $state) try $try: $csv"
  done
  return 1
}

# One series: the probe, then its points in increasing R; a point that fails twice stops it.
run_series() {
  local instance=$1 series=$2 grid=$3 r state steps complete dir
  local -a args
  read -r -a args <<<"$4"
  dir="$E4/runs/$instance"
  mkdir -p "$dir" || stop "cannot create $dir"
  if [ "$(plan probe "$instance" "$series")" != 1 ]; then
    progress "$instance $series probe"
    if ! run_checked "$dir/${series}_probe.csv" "probe $instance $series" "${args[@]}" \
      --replicas 1 --steps 20 --warmup 0 --reps 1 --tag "f21e4_${series}_probe"; then
      FAILED+=("FAILED $instance $series probe (see $dir/${series}_probe.log)")
      return
    fi
  fi
  for r in ${grid//,/ }; do
    state=$(plan steps "$instance" "$series" "$r")
    if [ "$state" = none ] || [ -z "$state" ]; then
      FAILED+=("FAILED $instance $series R=$r (the points before it are missing)")
      return
    fi
    read -r steps complete <<<"$state"
    [ "$complete" = 1 ] && continue
    progress "$instance $series R=$r M=$steps"
    if ! run_checked "$dir/${series}_R$r.csv" "steps $instance $series $r" "${args[@]}" \
      --replicas "$r" --steps "$steps" --warmup 1 --reps 5 --tag "f21e4_$series"; then
      FAILED+=("FAILED $instance $series R=$r (see $dir/${series}_R$r.log)")
      return
    fi
  done
}

# E4b: dense 32000, R 1024, g9 automatic (A) and forced (B), A1 B1 A2 B2 A3 B3.
run_e4b() {
  local form k form_k state steps complete extra
  mkdir -p "$E4/e4b" || stop "cannot create $E4/e4b"
  for form_k in A1 B1 A2 B2 A3 B3; do
    form=${form_k:0:1}
    k=${form_k:1}
    state=$(plan e4b "$form" "$k")
    if [ "$state" = none ] || [ -z "$state" ]; then
      FAILED+=("FAILED E4B (the point g9 R=1024 at 32000 is missing)")
      return
    fi
    read -r steps complete <<<"$state"
    [ "$complete" = 1 ] && continue
    extra=()
    [ "$form" = B ] && extra=(--bmma-config "$E4B_TILE")
    progress "E4b $form_k M=$steps"
    if ! run_checked "$E4/e4b/$form_k.csv" "e4b $form $k" --dense 32000 --instance-seed 1 \
      --algo dsb --variant g9 "${extra[@]}" --dt 1.25 --c0 auto --seed 1 --target none \
      --replicas 1024 --steps "$steps" --warmup 1 --reps 5 --tag "f21e4_e4b_$form_k"; then
      FAILED+=("FAILED E4B $form_k (see $E4/e4b/$form_k.log)")
      return
    fi
  done
}

# 3. The sweep in the order of the plan, E4b after the block at 32000.
sweep() {
  local instance series grid opts previous="" listing
  listing=$(plan series) || stop "python/sbmc_e4.py cannot list the plan"
  while IFS='|' read -r instance series grid opts; do
    if [ "$previous" = dense_n32000_s1 ] && [ "$instance" != dense_n32000_s1 ]; then
      run_e4b
    fi
    previous=$instance
    run_series "$instance" "$series" "$grid" "$opts"
  done <<<"$listing"
  if [ "$previous" = dense_n32000_s1 ]; then
    run_e4b
  fi
}

# 5. The counters for the summary; 0 when everything is complete.
report_counts() {
  local line ok=0 points probes reports expected telemetry rows e4b failed
  if ! line=$(plan counts 2>"$LOGDIR/counts.err"); then
    say "POINTS: FAIL (cannot count the points)"
    log_tail "$LOGDIR/counts.err"
    return 1
  fi
  for item in $line; do
    case "$item" in
      points=*) points=${item#*=} ;; probes=*) probes=${item#*=} ;;
      reports=*) reports=${item#*=} ;; reports_expected=*) expected=${item#*=} ;;
      telemetry=*) telemetry=${item#*=} ;; gpu_rows=*) rows=${item#*=} ;; e4b=*) e4b=${item#*=} ;;
    esac
  done
  if [ "$points" -eq "$TOTAL_POINTS" ] && [ "$probes" -eq "$TOTAL_PROBES" ]; then
    say "POINTS $points/$TOTAL_POINTS probes=$probes/$TOTAL_PROBES"
  else
    say "POINTS $points/$TOTAL_POINTS probes=$probes/$TOTAL_PROBES: FAIL (rerun to resume)"
    ok=1
  fi
  for failed in "${FAILED[@]}"; do
    say "$failed"
  done
  if [ "$reports" -eq "$expected" ]; then
    say "REPORTS $reports/$expected"
  else
    say "REPORTS $reports/$expected: FAIL (report lines call= missing in the logs)"
    ok=1
  fi
  if [ "$rows" -gt 0 ] && [ "$telemetry" -eq "$rows" ]; then
    say "TELEMETRY $telemetry/$rows"
  else
    say "TELEMETRY $telemetry/$rows: FAIL (GPU rows without sm_clock_avg_mhz)"
    ok=1
  fi
  if [ "$e4b" -eq "$TOTAL_E4B" ]; then
    say "E4B $e4b/$TOTAL_E4B"
  else
    say "E4B $e4b/$TOTAL_E4B: FAIL"
    ok=1
  fi
  return "$ok"
}

# 4. The analysis and its lines but FRACTION.
analyze_e4() {
  local log="$LOGDIR/analysis.log" rc line
  progress "python/sbmc_e4.py analyze"
  "$PY" -I python/sbmc_e4.py analyze >"$log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ] || ! grep -qx E4_DONE "$log"; then
    say "ANALYSIS: FAIL (exit $rc)"
    log_tail "$log"
    return 1
  fi
  while IFS= read -r line; do
    say "$line"
  done < <(grep -v '^FRACTION ' "$E4/analysis.txt")
  say "ANALYSIS: PASS (exit 0, $(grep -c . "$E4/analysis.txt") lines in $E4/analysis.txt)"
}

trap 'exit 130' INT TERM
trap 'stop_gpu_log' EXIT
if [ "$#" -ne 1 ] || [ -z "${1//[[:space:]]/}" ] ||
  [[ "$1" == *$'\n'* || "$1" == *$'\r'* || "$1" == *"<"* || "$1" == *">"* ]]; then
  echo 'usage: bash scripts/laptop/f21e4.sh "NOTES"' >&2
  exit 2
fi
NOTES=$1

checks
f21_build_cuda
say "$DATA_LINE"
{ [ -x "$RUN" ] && [ -x "$BENCH" ]; } || stop "$RUN or $BENCH missing"
[ -f "$E4/power_start.txt" ] || power_snapshot "$E4/power_start.txt"
start_gpu_log
roofs_start
sweep
verdict=PASS
if report_counts; then
  roofs_end || verdict=FAIL
  power_snapshot "$E4/power_end.txt"
else
  verdict=FAIL
  say "ROOFS_END: FAIL (not measured: the points are not complete)"
fi
stop_gpu_log
analyze_e4 || verdict=FAIL
f21_check_git_status || verdict=FAIL
finish "$verdict"
