#!/usr/bin/env bash
# F11-R3: build and validate CUDA, run or resume E2, then summarize the analysis.
# Run in WSL from the committed fase-11 branch, with driver 621.47:
#   bash scripts/laptop/f11r3.sh "AC power, Windows and laptop profiles: Performance"
# Summary: results/f11/r3/summary.txt. Full logs: ~/sbmc_logs/f11r3/, one folder per invocation.
# Exit 0 PASS, 1 FAIL/STOP, 2 usage, 130 interrupt. F11R3_PY is for sandbox tests only.
set -uo pipefail
export LC_ALL=C

OUT=results/f11/r3
CAMPAIGN_OUT=results/f11/e2
CONFIG=bench/configs/f11_e2.toml
PY="${F11R3_PY:-.venv/bin/python}"
NVCC_BUILD=V13.4.92
EXPECTED_DRIVER=621.47
EXPECTED_TESTS=49
EXPECTED_CONFIGS=273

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
  say "F11R3_VERDICT: $verdict (total $elapsed s; full logs: ${LOGDIR:-not started})"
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
  awk '$0 != "" && $0 !~ /^.. "?results\/f11\/(e2|r3)\// {print substr($0, 4)}'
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

# 1. Check the repository, toolkit, driver and data.
checks() {
  local branch commit entries outside bad_modes toolkit nvcc driver tool
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f "$CONFIG" ]; } ||
    stop "not in the root of the repository (F11-R3 applied?)"
  branch=$(git rev-parse --abbrev-ref HEAD 2>/dev/null) || stop "cannot read the Git branch"
  [ "$branch" = fase-11 ] || stop "branch $branch: the procedure runs on fase-11"
  commit=$(git rev-parse --short HEAD) || stop "cannot read the Git commit"
  mkdir -p "$OUT" "$HOME/sbmc_logs/f11r3" || stop "cannot create the results or logs directory"
  OUT_READY=1
  LOGDIR=$(mktemp -d "$HOME/sbmc_logs/f11r3/run.XXXXXXXX") || stop "cannot create a log folder"

  for tool in cmake ctest ninja g++ nvidia-smi; do
    command -v "$tool" >/dev/null 2>&1 || stop "missing prerequisite: $tool"
  done
  if ! driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader \
    2>"$LOGDIR/driver.log"); then
    stop "cannot query the driver with nvidia-smi (see $LOGDIR/driver.log)"
  fi
  say "F11R3 $(date -u +%Y-%m-%dT%H:%M:%SZ) branch=$branch commit=$commit" \
    "driver=${driver:-unknown} NOTES=$NOTES"
  [ "$driver" = "$EXPECTED_DRIVER" ] ||
    stop "driver ${driver:-unknown}, expected $EXPECTED_DRIVER"

  entries=$(git status --porcelain --no-renames --untracked-files=all) ||
    stop "cannot check the working tree"
  outside=$(printf '%s\n' "$entries" | outside_results | head -n 3 | paste -sd ' ' -)
  [ -z "$outside" ] || stop "the tree is not clean, commit F11-R3 first: $outside"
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
  for tool in G23 G58 G60 G77; do
    [ -f "data/raw/gset/$tool" ] ||
      stop "data/raw/gset/$tool missing: run scripts/fetch_data.sh --gset"
  done
}

# 2. Build from scratch and check the CTest counts and compiler diagnostics.
build_cuda() {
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

# 3. The runner owns the E2 checkpoint files and handles incomplete configurations.
run_campaign() {
  local log="$LOGDIR/campaign.log" rc=0
  progress "run or resume $CONFIG"
  "$PY" -I python/sbmc_campaign.py run "$CONFIG" --notes "$NOTES" 2>&1 |
    tee "$log" >&2 || rc=$?
  if [ "$rc" -eq 0 ]; then
    say "CAMPAIGN_RUN: PASS"
    return 0
  fi
  say "CAMPAIGN_RUN: FAIL (exit $rc)"
  log_tail "$log"
  say "  rerun the script to resume"
  return 1
}

# Sum measured solve time only for the result CSVs belonging to configured grid points and stages.
campaign_hours() {
  "$PY" -I -B - "$CONFIG" <<'PY'
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path("python").resolve()))
import sbmc_campaign as sc

root = Path.cwd()
try:
    campaign = sc.load_campaign(root / sys.argv[1])
    times = []
    for config in sc.expand_configs(campaign, root):
        path = root / config.results_path(campaign)
        if not path.exists() or path.stat().st_size == 0:
            continue
        for row in sc.read_rows(path):
            elapsed = float(row["t_solve_ms"])
            if not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError(f"{path}: invalid t_solve_ms")
            times.append(elapsed)
    print(f"{math.fsum(times) / 3_600_000:.3f}")
except (sc.UsageError, sc.DataError, OSError, ValueError, OverflowError) as error:
    print(error, file=sys.stderr)
    sys.exit(1)
PY
}

# 4. Report progress from the runner's completeness checks and time from the actual CSV rows.
campaign_status() {
  local log="$LOGDIR/status.log" counts complete total hours
  progress "check the campaign status"
  if ! "$PY" -I python/sbmc_campaign.py status "$CONFIG" 2>&1 | tee "$log" >&2; then
    say "CAMPAIGN: FAIL (status command failed)"
    log_tail "$log"
    return 1
  fi
  counts=$(grep '^STATUS_TOTAL ' "$log")
  if [[ ! "$counts" =~ ^STATUS_TOTAL\ configurations=([0-9]+)\ done=([0-9]+)\  ]]; then
    say "CAMPAIGN: FAIL (missing or invalid STATUS_TOTAL, see $log)"
    return 1
  fi
  total="${BASH_REMATCH[1]}"
  complete="${BASH_REMATCH[2]}"
  if ! hours=$(campaign_hours 2>"$LOGDIR/solve_hours.log"); then
    say "CAMPAIGN: FAIL ($complete/$total, could not sum measured solve time)"
    log_tail "$LOGDIR/solve_hours.log"
    return 1
  fi
  say "CAMPAIGN: $complete/$total, measured_solve_h=$hours"
  [ "$complete" -eq "$EXPECTED_CONFIGS" ] && [ "$total" -eq "$EXPECTED_CONFIGS" ]
}

# 5. Include the selected configurations and any best-found target updates in the summary.
analyze_e2() {
  local log="$LOGDIR/e2.log" line dsb sa
  progress "analyze $CONFIG"
  if ! "$PY" -I python/sbmc_e2.py analyze "$CONFIG" 2>&1 | tee "$log" >&2; then
    say "E2_ANALYSIS: FAIL"
    log_tail "$log"
    return 1
  fi
  while IFS= read -r line; do
    say "$line"
  done < <(grep '^E2 ' "$log")
  dsb=$(grep -Ec '^E2 [[:alnum:]_]+ dsb level=' "$log")
  sa=$(grep -Ec '^E2 [[:alnum:]_]+ sa level=' "$log")
  if [ "$dsb" -ne 7 ] || [ "$sa" -ne 4 ] || ! grep -qx E2_DONE "$log"; then
    say "E2_ANALYSIS: FAIL (dSB $dsb/7, SA $sa/4, see $log)"
    return 1
  fi
  say "E2_ANALYSIS: PASS (7 dSB, 4 SA)"
}

trap 'exit 130' INT TERM
if [ "$#" -ne 1 ] || [ -z "${1//[[:space:]]/}" ] ||
  [[ "$1" == *$'\n'* || "$1" == *$'\r'* || "$1" == *"<"* || "$1" == *">"* ]]; then
  echo 'usage: bash scripts/laptop/f11r3.sh "NOTES"' >&2
  exit 2
fi
NOTES=$1

checks
build_cuda
if ! run_campaign; then
  campaign_status || true
  finish FAIL
fi
verdict=PASS
if campaign_status; then
  analyze_e2 || verdict=FAIL
else
  verdict=FAIL
fi
check_git_status || verdict=FAIL
finish "$verdict"
