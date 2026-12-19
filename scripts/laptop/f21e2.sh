#!/usr/bin/env bash
# F21-R1: D12, the E2 of phase 21 on the frozen code of the tag fase-20 (campaign f21_e2).
# Run in WSL from the branch fase-21, after the commit of F21-R1, with driver 621.47, the
# charger plugged in and the Performance profile of Windows (the power limit must be 55 W or more):
#   bash scripts/laptop/f21e2.sh "NOTES"
# NOTES: one line, without < or >, for the campaign log and the summary.
#
# Steps (a STOP ends the run, nothing is built or measured after it):
#  1. Checks: branch fase-21; tree clean outside results/f21/r1 and results/f21/e2; no tracked
#     non-.sh file with mode 100755; FROZEN (f21_frozen_check of scripts/laptop/f21common.sh:
#     the code of src, include, cmake, third_party and the existing apps is that of fase-20);
#     CMakeUserPresets.json with nvcc V13.4.92; driver 621.47; power limit 55 W or more;
#     .venv with NumPy and matplotlib; G23, G58, G60, G77, G44, G49 in data/raw/gset with the
#     SHA-256 of data/gset/SHA256SUMS (else: bash scripts/fetch_data.sh --gset); results/f11/e2.
#  2. Build of the cuda preset (from scratch when build/cuda is missing or comes from another
#     source, else incremental) and ctest 73/73 without skipped tests or warnings. It is done
#     once for a given HEAD: results/f21/r1/build_summary.txt keeps the commit, and the next
#     launches at the same HEAD report "reused <commit>".
#  3. Dry run of bench/configs/f21_e2.toml: 608 configurations, or a STOP; the status estimate
#     goes to the log.
#  4. The campaign (python/sbmc_campaign.py run), resumable: after Ctrl+C (exit 130) or a
#     failure, the same command continues with the missing configurations. Do not commit while
#     it runs: the checks of the next launch need the same HEAD.
#  5. python/sbmc_e2.py analyze bench/configs/f21_e2.toml --previous results/f11/e2.
#  6. The summary on stdout and in results/f21/r1/summary.txt: header, MODES, FROZEN, BUILD,
#     DATA, CAMPAIGN, ANALYSIS, REPRO_F11 (the 204 configurations in common with phase 11 at 3
#     levels: 612 comparison rows, all with equal successes), the 12 E2 lines, the 8
#     E2_SELECTION lines, GIT_STATUS and F21E2_VERDICT.
# PASS: the checks, the build, the complete campaign (608/608), the analysis with exit 0,
# REPRO_F11 all equal and no change in git outside results/f21/r1/ and results/f21/e2/.
# Exit 0 PASS, 1 FAIL or STOP, 2 usage, 130 interrupt.
#
# Estimated duration: about 4.5 h of solver time for the campaign (see bench/configs/f21_e2.toml),
# 10 to 25 min of build and ctest at the first launch, a few minutes for the analysis.
# Full logs: ~/sbmc_logs/f21e2/<date and time>/, one folder per launch. Campaign: results/f21/e2.
# What goes to git afterwards (on fase-21, one commit): results/f21/r1/ and, of results/f21/e2/,
#   e2_summary.csv selected.csv previous_comparison.csv selection_change.csv instances.csv
#   campaign.log raw_manifest.sha256 and plots/
# for example: git add results/f21/r1 && (cd results/f21/e2 && git add e2_summary.csv \
#   selected.csv previous_comparison.csv selection_change.csv instances.csv campaign.log \
#   raw_manifest.sha256 plots). raw/ (the replica files) is ignored by .gitignore and stays out.
# F21E2_PY and F21E2_POWER_SMI are for tests in a sandbox only.
set -uo pipefail
export LC_ALL=C

OUT=results/f21/r1
CAMPAIGN_OUT=results/f21/e2
CONFIG=bench/configs/f21_e2.toml
PREVIOUS=results/f11/e2
PY="${F21E2_PY:-.venv/bin/python}"
POWER_SMI="${F21E2_POWER_SMI:-/mnt/c/Windows/system32/nvidia-smi.exe}"
MIN_POWER_W=55
NVCC_BUILD=V13.4.92
EXPECTED_DRIVER=621.47
EXPECTED_TESTS=73
EXPECTED_CONFIGS=608
EXPECTED_COMPARISON=612
EXPECTED_E2_LINES=12
EXPECTED_SELECTIONS=8
GSET_FILES=(G23 G58 G60 G77 G44 G49)

SUMMARY=()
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
  header=$(printf 'F21E2 %s branch=%s commit=%s gpu="%s" driver=%s power_limit=%s NOTES=%s' \
    "$H_DATE" "$H_BRANCH" "$H_COMMIT" "$H_GPU" "$H_DRIVER" "$H_POWER" "$NOTES")
  for line in "${SUMMARY[@]}"; do
    if [[ "$line" == F21E2_VERDICT:* ]]; then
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

finish() {
  local verdict="$1" elapsed=$((SECONDS - START))
  say "F21E2_VERDICT: $verdict (total $elapsed s; full logs: ${LOGDIR:-not started})"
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
  awk '$0 != "" && $0 !~ /^.. "?results\/f21\/(e2|r1)\// {print substr($0, 4)}'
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

# The power limit: the first "Current Power Limit" of nvidia-smi.exe -q -d POWER of Windows (the
# query --query-gpu=power.limit gives [N/A] in WSL on this laptop). Sets H_POWER or stops.
power_check() {
  local text value
  [ -x "$POWER_SMI" ] || stop "$POWER_SMI missing: the power limit cannot be read"
  text=$("$POWER_SMI" -q -d POWER 2>&1)
  printf '%s\n' "$text" >"$LOGDIR/power.log"
  value=$(printf '%s\n' "$text" | grep -m 1 'Current Power Limit' | sed 's/^[^:]*:[[:space:]]*//' |
    tr -d '\r')
  value=${value% W}
  if ! [[ "$value" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
    stop "Current Power Limit is '${value:-missing}', not a number of watts"
  fi
  if ! awk -v v="$value" -v min="$MIN_POWER_W" 'BEGIN { exit !(v + 0 >= min + 0) }'; then
    stop "Current Power Limit $value W is below $MIN_POWER_W W: plug in the charger, set the$(
      ) power profile of Windows to the best performance and run again"
  fi
  H_POWER="$value W"
}

# 1. Check the repository, the frozen code, the toolkit, the driver, the power and the data.
checks() {
  local entries outside bad_modes toolkit nvcc tool name expected actual frozen line
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f "$CONFIG" ] &&
    [ -f scripts/laptop/f21common.sh ]; } ||
    stop "not in the root of the repository (F21-R1 applied?)"
  # shellcheck source=scripts/laptop/f21common.sh
  . scripts/laptop/f21common.sh
  H_BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null) || stop "cannot read the Git branch"
  [ "$H_BRANCH" = fase-21 ] || stop "branch $H_BRANCH: the procedure runs on fase-21"
  H_COMMIT=$(git rev-parse --short HEAD) || stop "cannot read the Git commit"
  entries=$(git status --porcelain --no-renames --untracked-files=all) ||
    stop "cannot check the working tree"
  outside=$(printf '%s\n' "$entries" | outside_results | head -n 3 | paste -sd ' ' -)
  [ -z "$outside" ] || stop "the tree is not clean, commit F21-R1 first: $outside"
  mkdir -p "$OUT" "$HOME/sbmc_logs/f21e2" || stop "cannot create the results or logs directory"
  OUT_READY=1
  LOGDIR=$(mktemp -d "$HOME/sbmc_logs/f21e2/$(date +%Y-%m-%d_%H%M%S).XXXXXX") ||
    stop "cannot create a log folder"

  bad_modes=$(git ls-files -s | awk '$1 == "100755" && $0 !~ /\.sh$/') ||
    stop "cannot check the tracked file modes"
  if [ -n "$bad_modes" ]; then
    say "MODES: FAIL (non-shell executable files)"
    while IFS= read -r line; do say "  | $line"; done <<<"$bad_modes"
    stop "tracked non-.sh files have mode 100755"
  fi
  say "MODES: PASS"

  if frozen=$(f21_frozen_check); then
    say "$frozen"
  else
    say "$frozen"
    stop "the solver code is not the frozen code of $FROZEN_TAG (D1): nothing was run"
  fi

  for tool in cmake ctest ninja g++ git nvidia-smi awk sha256sum; do
    command -v "$tool" >/dev/null 2>&1 || stop "missing prerequisite: $tool"
  done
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

  if ! H_DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader \
    2>"$LOGDIR/driver.log" | head -n 1 | tr -d ' \r'); then
    stop "cannot query the driver with nvidia-smi (see $LOGDIR/driver.log)"
  fi
  H_GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '\r')
  H_GPU=${H_GPU:-unknown}
  H_DRIVER=${H_DRIVER:-unknown}
  [ "$H_DRIVER" = "$EXPECTED_DRIVER" ] || stop "driver $H_DRIVER, expected $EXPECTED_DRIVER"
  power_check
  env | grep '^OMP_' >"$LOGDIR/env.log" || true

  "$PY" -I -c 'import numpy, matplotlib' >"$LOGDIR/python.log" 2>&1 ||
    stop "NumPy or matplotlib missing in .venv: run scripts/setup_python.sh"
  [ -f data/gset/SHA256SUMS ] || stop "data/gset/SHA256SUMS missing"
  for name in "${GSET_FILES[@]}"; do
    [ -f "data/raw/gset/$name" ] ||
      stop "data/raw/gset/$name missing: run bash scripts/fetch_data.sh --gset"
    expected=$(awk -v n="$name" '$2 == n { print $1 }' data/gset/SHA256SUMS)
    [ -n "$expected" ] || stop "data/gset/SHA256SUMS has no line for $name"
    actual=$(sha256sum -- "data/raw/gset/$name" | cut -d ' ' -f 1)
    [ "$actual" = "$expected" ] ||
      stop "data/raw/gset/$name has SHA-256 ${actual:0:12}, expected ${expected:0:12}:$(
        ) run bash scripts/fetch_data.sh --gset"
  done
  say "DATA: PASS (${#GSET_FILES[@]} G-set files, SHA-256 of data/gset/SHA256SUMS)"
  for name in e2_summary.csv selected.csv; do
    [ -s "$PREVIOUS/$name" ] || stop "$PREVIOUS/$name missing: the comparison needs phase 11"
  done
}

# 2. Build the cuda preset and ctest it, once for each HEAD.
build_cuda() {
  local head short start=$SECONDS phase log warnings total=0 failed=1 skipped counts home
  local how=incremental verdict=FAIL
  local -a build_command
  head=$(git rev-parse HEAD) || stop "cannot read HEAD"
  short=${head:0:7}
  if [ -x build/cuda/apps/sbmc_run ] && [ -x build/cuda/apps/sbmc_spectrum ] &&
    grep -qs "^commit=$head .* verdict=PASS\$" "$OUT/build_summary.txt"; then
    say "BUILD: PASS (reused $short; ctest $EXPECTED_TESTS/$EXPECTED_TESTS at the first launch)"
    return
  fi
  if [ ! -f build/cuda/CMakeCache.txt ]; then
    how="from scratch"
  else
    home=$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' build/cuda/CMakeCache.txt)
    [ "$home" = "$(pwd -P)" ] || how="from scratch"
  fi
  progress "build and ctest of cuda ($how)"
  if [ "$how" = "from scratch" ]; then
    rm -rf -- build/cuda || stop "cannot remove the cuda build tree"
  fi
  for phase in configure build ctest; do
    log="$LOGDIR/cuda_$phase.log"
    case "$phase" in
      configure) build_command=(cmake --preset cuda) ;;
      build) build_command=(cmake --build --preset cuda) ;;
      ctest) build_command=(ctest --preset cuda) ;;
    esac
    if ! "${build_command[@]}" 2>&1 | tee "$log" >&2; then
      printf 'commit=%s tests=failed skipped=- warnings=- seconds=%s verdict=FAIL (%s)\n' \
        "$head" "$((SECONDS - start))" "$phase" >"$OUT/build_summary.txt"
      say "BUILD: FAIL ($phase)"
      log_tail "$log"
      stop "cuda $phase failed"
    fi
  done
  warnings=$(cat "$LOGDIR/cuda_configure.log" "$LOGDIR/cuda_build.log" | grep -ci warning)
  counts=$(sed -n 's/.*tests passed, \([0-9]*\) tests failed out of \([0-9]*\).*/\1 \2/p' "$log")
  read -r failed total <<<"$counts"
  skipped=$(grep -c '\*\*\*Skipped' "$log")
  if [ "${total:-0}" -eq "$EXPECTED_TESTS" ] && [ "${failed:-1}" -eq 0 ] &&
    [ "$skipped" -eq 0 ] && [ "$warnings" -eq 0 ]; then
    verdict=PASS
  fi
  printf 'commit=%s tests=%s/%s skipped=%s warnings=%s seconds=%s verdict=%s\n' \
    "$head" "$((${total:-0} - ${failed:-0}))" "${total:-0}" "$skipped" "$warnings" \
    "$((SECONDS - start))" "$verdict" >"$OUT/build_summary.txt"
  if [ "$verdict" != PASS ]; then
    say "BUILD: FAIL (registered ${total:-unknown}, expected $EXPECTED_TESTS," \
      "failed ${failed:-unknown}, skipped $skipped, warnings $warnings)"
    stop "cuda build or ctest did not meet the acceptance checks (see $LOGDIR/)"
  fi
  say "BUILD: PASS ($how, $total/$total tests, skipped 0, warnings 0, $((SECONDS - start)) s," \
    "commit $short)"
}

# 3. The dry run lists the configurations; the status estimate is only for the log.
dry_run() {
  local log="$LOGDIR/dry_run.log" count estimate
  progress "dry run of $CONFIG"
  if ! "$PY" -I python/sbmc_campaign.py run "$CONFIG" --notes "$NOTES" --dry-run \
    >"$log" 2>"$LOGDIR/dry_run.err"; then
    say "DRY_RUN: FAIL (the dry run of $CONFIG failed)"
    log_tail "$LOGDIR/dry_run.err"
    stop "the dry run failed"
  fi
  count=$(grep -cE '^(run|skip): ' "$log")
  if [ "$count" -ne "$EXPECTED_CONFIGS" ]; then
    say "DRY_RUN: FAIL ($count configurations, expected $EXPECTED_CONFIGS)"
    stop "the dry run does not list $EXPECTED_CONFIGS configurations (see $log)"
  fi
  say "DRY_RUN: PASS ($count configurations)"
  if "$PY" -I python/sbmc_campaign.py status "$CONFIG" >"$LOGDIR/status_before.log" 2>&1; then
    estimate=$(sed -n 's/^STATUS_TOTAL .*estimated_remaining_s=\([0-9.]*\).*/\1/p' \
      "$LOGDIR/status_before.log")
    progress "status estimate of the remaining time: ${estimate:-unknown} s (see status_before.log)"
  fi
}

# 4. The runner owns the checkpoint files and handles the incomplete configurations.
run_campaign() {
  local log="$LOGDIR/campaign.log" rc
  progress "run or resume $CONFIG"
  "$PY" -I python/sbmc_campaign.py run "$CONFIG" --notes "$NOTES" 2>&1 | tee "$log" >&2
  rc=${PIPESTATUS[0]}
  if [ "$rc" -eq 0 ]; then
    return 0
  fi
  say "CAMPAIGN_RUN: FAIL (exit $rc)"
  log_tail "$log"
  say "  rerun the script to resume"
  return 1
}

# Sum measured solve time only for the result CSVs belonging to configured grid points.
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

# Progress from the completeness checks of the runner, time from the actual CSV rows.
campaign_status() {
  local log="$LOGDIR/status.log" counts complete total hours
  progress "check the campaign status"
  if ! "$PY" -I python/sbmc_campaign.py status "$CONFIG" >"$log" 2>&1; then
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
    say "CAMPAIGN: FAIL ($complete/$total, could not sum the measured solve time)"
    log_tail "$LOGDIR/solve_hours.log"
    return 1
  fi
  if [ "$complete" -eq "$EXPECTED_CONFIGS" ] && [ "$total" -eq "$EXPECTED_CONFIGS" ]; then
    say "CAMPAIGN $complete/$total t_solve_h=$hours"
    return 0
  fi
  say "CAMPAIGN $complete/$total t_solve_h=$hours: FAIL (not complete, expected" \
    "$EXPECTED_CONFIGS; rerun the script to resume)"
  return 1
}

# 5. The analysis with the comparison to phase 11, and its lines for the summary.
analyze_e2() {
  local log="$LOGDIR/analysis.log" rc line e2_lines selections dsb sa common equal ok=1
  progress "analyze $CONFIG against $PREVIOUS"
  "$PY" -I python/sbmc_e2.py analyze "$CONFIG" --previous "$PREVIOUS" 2>&1 | tee "$log" >&2
  rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then
    say "ANALYSIS: FAIL (exit $rc)"
    log_tail "$log"
    return 1
  fi
  dsb=$(grep -Ec '^E2 [[:alnum:]_]+ dsb level=' "$log")
  sa=$(grep -Ec '^E2 [[:alnum:]_]+ sa level=' "$log")
  e2_lines=$((dsb + sa))
  selections=$(grep -c '^E2_SELECTION ' "$log")
  if [ "$e2_lines" -ne "$EXPECTED_E2_LINES" ] || [ "$selections" -ne "$EXPECTED_SELECTIONS" ] ||
    ! grep -qx E2_DONE "$log"; then
    say "ANALYSIS: FAIL (E2 lines $e2_lines/$EXPECTED_E2_LINES (dSB $dsb, SA $sa)," \
      "E2_SELECTION $selections/$EXPECTED_SELECTIONS, see $log)"
    ok=0
  else
    say "ANALYSIS: PASS (exit 0, $e2_lines E2 lines, $selections E2_SELECTION lines)"
  fi
  line=$(grep -E '^E2_PREVIOUS common=[0-9]+ equal=[0-9]+$' "$log" | head -n 1)
  if [[ "$line" =~ ^E2_PREVIOUS\ common=([0-9]+)\ equal=([0-9]+)$ ]]; then
    common="${BASH_REMATCH[1]}"
    equal="${BASH_REMATCH[2]}"
    if [ "$equal" -eq "$common" ] && [ "$common" -eq "$EXPECTED_COMPARISON" ]; then
      say "REPRO_F11 $equal/$common"
    else
      say "REPRO_F11 $equal/$common: FAIL (all of the $EXPECTED_COMPARISON comparison rows" \
        "must be equal; see $CAMPAIGN_OUT/previous_comparison.csv)"
      ok=0
    fi
  else
    say "REPRO_F11 -/-: FAIL (no E2_PREVIOUS line in $log)"
    ok=0
  fi
  while IFS= read -r line; do
    say "$line"
  done < <(grep -E '^E2 |^E2_SELECTION ' "$log")
  [ "$ok" -eq 1 ]
}

trap 'exit 130' INT TERM
if [ "$#" -ne 1 ] || [ -z "${1//[[:space:]]/}" ] ||
  [[ "$1" == *$'\n'* || "$1" == *$'\r'* || "$1" == *"<"* || "$1" == *">"* ]]; then
  echo 'usage: bash scripts/laptop/f21e2.sh "NOTES"' >&2
  exit 2
fi
NOTES=$1

checks
build_cuda
dry_run
verdict=PASS
if ! run_campaign; then
  campaign_status || true
  finish FAIL
fi
if campaign_status; then
  analyze_e2 || verdict=FAIL
else
  verdict=FAIL
fi
check_git_status || verdict=FAIL
finish "$verdict"
