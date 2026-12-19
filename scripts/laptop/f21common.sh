# shellcheck shell=bash
# Shared by the scripts of phase 21 (f21e2.sh, f21e3.sh, f21e4.sh, f21v1.sh, f21all.sh). Sourced,
# not run:
# . scripts/laptop/f21common.sh, from the root of the repository.
#
# f21_frozen_check (D1: the solver code is the tag fase-20, frozen) prints one line on stdout and
# returns 0 or 1:
#   FROZEN: PASS base=<short sha of the frozen commit> head=<short sha of HEAD> added=<files or ->
#   FROZEN: FAIL <reason>
# It checks that
#   1. the tag fase-20 exists and resolves to the frozen commit;
#   2. HEAD is that commit or descends from it;
#   3. between the frozen commit and HEAD, src include cmake third_party CMakeLists.txt
#      CMakePresets.json and apps contain only added files under apps/ (A) and a modified
#      apps/CMakeLists.txt (M): nothing else is added, modified, deleted or renamed there;
#   4. the working tree has no change, staged, unstaged or untracked, on those paths.
# For the tests in a sandbox repository F21_FROZEN_COMMIT replaces the frozen commit (the tag
# fase-20 of that repository must point to it).
#
# The other functions (F21-C2) are the steps that the scripts share. The script that sources
# this file defines say (a line of the summary), stop (a STOP line and the end of the run),
# log_tail (the end of a log in the summary) and progress (a line on stderr), and sets LOGDIR
# (the log folder of the launch), PY (the Python of .venv), POWER_SMI (nvidia-smi.exe of
# Windows), CONFIG (the campaign), NOTES and EXPECTED_CONFIGS (the configurations of a complete
# campaign). They set H_GPU, H_DRIVER and H_POWER for the header of the summary.
#   f21_tree_check HINT      STOP if the working tree has changes outside results/f21/ (the
#                            campaigns of the chain leave their results there, not committed)
#   f21_check_git_status     GIT_STATUS: PASS or FAIL, the same rule at the end of a run
#   f21_modes_check          MODES: no tracked non-.sh file with mode 100755
#   f21_toolkit_check        the tools, the cuda preset of CMakeUserPresets.json, nvcc V13.4.92
#   f21_driver_check         driver 621.47 (nvidia-smi)
#   f21_power_check          power limit of 55 W or more (nvidia-smi.exe -q -d POWER)
#   f21_build_cuda           build of the cuda preset and ctest 76/76, once for a given code; the
#                            executables build/cuda/apps/sbmc_run, sbmc_spectrum and those of
#                            F21_BUILD_APPS (F21-C3, set by the caller: sbmc_bench,
#                            sbmc_trajectory) must exist, also to reuse the build
#   f21_python_check         .venv with NumPy and matplotlib (F21-C3)
#   f21_gset_check NAME...   data/gset/NAME with the SHA-256 of data/gset/SHA256SUMS (F21-C3)
#   f21_k2000_check          data/raw/k2000/WK2000_1.rud with the SHA-256 of data/README.md
#   f21_summary_verdict FILE "<verdict> <commit>" of the summary of a script, or "- -"
#   f21_run_campaign         python/sbmc_campaign.py run, resumable
#   f21_campaign_status      CAMPAIGN <done>/<total> t_solve_h=<hours> (PASS when complete)
# The build marker is results/f21/build_summary.txt, one line:
#   commit=<sha> code=<fingerprint> tests=<passed>/<registered> skipped=<n> warnings=<n>
#   seconds=<s> verdict=PASS|FAIL
# where the fingerprint is the SHA-256 of `git ls-tree -r HEAD` without the lines under
# results/: a commit of results alone keeps the build, a commit of code (or missing executables)
# builds again.
# shellcheck disable=SC2154  # LOGDIR, PY, POWER_SMI, CONFIG, NOTES, ...: set by the script

FROZEN_TAG=fase-20
FROZEN_COMMIT=c390d4a27c9517b68abcda0850ae982540bd0d62
FROZEN_PATHS=(src include cmake third_party CMakeLists.txt CMakePresets.json apps)

F21_RESULTS=results/f21
F21_BUILD_SUMMARY=results/f21/build_summary.txt
MIN_POWER_W=55
NVCC_BUILD=V13.4.92
EXPECTED_DRIVER=621.47
EXPECTED_TESTS=76
K2000_FILE=data/raw/k2000/WK2000_1.rud

f21_frozen_check() {
  local commit=${F21_FROZEN_COMMIT:-$FROZEN_COMMIT} tagged head base short
  local status path line bad=() added=() entries
  base=${commit:0:7}
  if ! tagged=$(git rev-parse -q --verify "refs/tags/$FROZEN_TAG^{commit}" 2>/dev/null) ||
    [ -z "$tagged" ]; then
    echo "FROZEN: FAIL tag $FROZEN_TAG not found"
    return 1
  fi
  if [ "$tagged" != "$commit" ]; then
    echo "FROZEN: FAIL tag $FROZEN_TAG points to ${tagged:0:7}, expected $base"
    return 1
  fi
  if ! head=$(git rev-parse HEAD 2>/dev/null); then
    echo "FROZEN: FAIL cannot read HEAD"
    return 1
  fi
  short=${head:0:7}
  if ! git merge-base --is-ancestor "$commit" HEAD 2>/dev/null; then
    echo "FROZEN: FAIL HEAD $short does not descend from $base ($FROZEN_TAG)"
    return 1
  fi
  if ! entries=$(git -c core.quotepath=off diff --name-status --no-renames "$commit..HEAD" \
    -- "${FROZEN_PATHS[@]}" 2>/dev/null); then
    echo "FROZEN: FAIL git diff $base..HEAD failed"
    return 1
  fi
  while IFS=$'\t' read -r status path; do
    [ -n "$status" ] || continue
    if [ "$status" = A ] && [[ "$path" == apps/* ]]; then
      added+=("$path")
    elif [ "$status" = M ] && [ "$path" = apps/CMakeLists.txt ]; then
      :
    else
      bad+=("$status $path")
    fi
  done <<<"$entries"
  if [ "${#bad[@]}" -gt 0 ]; then
    line=$(printf '%s\n' "${bad[@]:0:3}" | paste -sd ',' -)
    echo "FROZEN: FAIL $base..$short changes the frozen code (${#bad[@]}): ${line//,/, }"
    return 1
  fi
  if ! entries=$(git status --porcelain --no-renames --untracked-files=all \
    -- "${FROZEN_PATHS[@]}" 2>/dev/null); then
    echo "FROZEN: FAIL git status failed"
    return 1
  fi
  if [ -n "$entries" ]; then
    line=$(printf '%s\n' "$entries" | head -n 3 | cut -c1-100 | paste -sd ',' -)
    echo "FROZEN: FAIL uncommitted changes in the frozen paths: ${line//,/, }"
    return 1
  fi
  line=-
  if [ "${#added[@]}" -gt 0 ]; then
    line=$(printf '%s\n' "${added[@]}" | paste -sd ',' -)
  fi
  echo "FROZEN: PASS base=$base head=$short added=$line"
}

# The paths of git status --porcelain outside results/f21/. Porcelain quotes unusual paths and
# reports both ends of a rename with --no-renames.
f21_outside_results() {
  awk '$0 != "" && $0 !~ /^.. "?results\/f21\// {print substr($0, 4)}'
}

# Checks of a launch: no change outside results/f21/ (HINT ends the STOP message).
f21_tree_check() {
  local entries outside
  entries=$(git status --porcelain --no-renames --untracked-files=all) ||
    stop "cannot check the working tree"
  outside=$(printf '%s\n' "$entries" | f21_outside_results | head -n 3 | paste -sd ' ' -)
  [ -z "$outside" ] || stop "the tree is not clean, $1: $outside"
}

# The end of a run: GIT_STATUS with the same rule.
f21_check_git_status() {
  local entries outside count
  if ! entries=$(git status --porcelain --no-renames --untracked-files=all); then
    say "GIT_STATUS: FAIL (git status failed)"
    return 1
  fi
  outside=$(printf '%s\n' "$entries" | f21_outside_results | head -n 3 | paste -sd ' ' -)
  if [ -n "$outside" ]; then
    say "GIT_STATUS: FAIL (changes outside $F21_RESULTS/: $outside)"
    return 1
  fi
  count=$(printf '%s\n' "$entries" | grep -c .)
  say "GIT_STATUS: PASS ($count entries in $F21_RESULTS/)"
}

f21_modes_check() {
  local bad_modes line
  bad_modes=$(git ls-files -s | awk '$1 == "100755" && $0 !~ /\.sh$/') ||
    stop "cannot check the tracked file modes"
  if [ -n "$bad_modes" ]; then
    say "MODES: FAIL (non-shell executable files)"
    while IFS= read -r line; do say "  | $line"; done <<<"$bad_modes"
    stop "tracked non-.sh files have mode 100755"
  fi
  say "MODES: PASS"
}

# The tools of the build and of the checks, the cuda preset and its nvcc.
f21_toolkit_check() {
  local tool toolkit nvcc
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
}

# The driver and the name of the GPU (H_DRIVER, H_GPU).
f21_driver_check() {
  if ! H_DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader \
    2>"$LOGDIR/driver.log" | head -n 1 | tr -d ' \r'); then
    stop "cannot query the driver with nvidia-smi (see $LOGDIR/driver.log)"
  fi
  H_GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '\r')
  H_GPU=${H_GPU:-unknown}
  H_DRIVER=${H_DRIVER:-unknown}
  [ "$H_DRIVER" = "$EXPECTED_DRIVER" ] || stop "driver $H_DRIVER, expected $EXPECTED_DRIVER"
}

# The power limit: the first "Current Power Limit" of nvidia-smi.exe -q -d POWER of Windows (the
# query --query-gpu=power.limit gives [N/A] in WSL on this laptop). Sets H_POWER or stops.
f21_power_check() {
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
  # shellcheck disable=SC2034  # read by the header of the summary of the script
  H_POWER="$value W"
}

# The fingerprint of the code: SHA-256 of git ls-tree -r HEAD without the lines under results/.
f21_code_fingerprint() {
  local tree
  tree=$(git ls-tree -r HEAD) || return 1
  printf '%s\n' "$tree" | awk -F '\t' '$2 !~ /^"?results\//' | sha256sum | cut -d ' ' -f 1
}

# Build the cuda preset and ctest it, once for each fingerprint of the code. F21_BUILD_APPS: more
# executables of build/cuda/apps that the caller needs (separated by spaces).
f21_build_cuda() {
  local head short code start=$SECONDS phase log warnings total=0 failed=1 skipped counts home
  local how=incremental verdict=FAIL built app present=1
  local -a build_command extra apps
  read -r -a extra <<<"${F21_BUILD_APPS:-}"
  apps=(sbmc_run sbmc_spectrum "${extra[@]}")
  head=$(git rev-parse HEAD) || stop "cannot read HEAD"
  short=${head:0:7}
  code=$(f21_code_fingerprint) || stop "cannot compute the fingerprint of the code"
  for app in "${apps[@]}"; do
    [ -x "build/cuda/apps/$app" ] || present=0
  done
  if [ "$present" -eq 1 ] &&
    built=$(grep -s "^commit=[0-9a-f]* code=$code .* verdict=PASS\$" "$F21_BUILD_SUMMARY"); then
    built=${built#commit=}
    say "BUILD: PASS (reused ${built:0:7}; ctest $EXPECTED_TESTS/$EXPECTED_TESTS at the first" \
      "launch)"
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
  mkdir -p "$F21_RESULTS" || stop "cannot create $F21_RESULTS"
  for phase in configure build ctest; do
    log="$LOGDIR/cuda_$phase.log"
    case "$phase" in
      configure) build_command=(cmake --preset cuda) ;;
      build) build_command=(cmake --build --preset cuda) ;;
      ctest) build_command=(ctest --preset cuda) ;;
    esac
    if ! "${build_command[@]}" 2>&1 | tee "$log" >&2; then
      printf 'commit=%s code=%s tests=failed skipped=- warnings=- seconds=%s verdict=FAIL (%s)\n' \
        "$head" "$code" "$((SECONDS - start))" "$phase" >"$F21_BUILD_SUMMARY"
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
  printf 'commit=%s code=%s tests=%s/%s skipped=%s warnings=%s seconds=%s verdict=%s\n' \
    "$head" "$code" "$((${total:-0} - ${failed:-0}))" "${total:-0}" "$skipped" "$warnings" \
    "$((SECONDS - start))" "$verdict" >"$F21_BUILD_SUMMARY"
  if [ "$verdict" != PASS ]; then
    say "BUILD: FAIL (registered ${total:-unknown}, expected $EXPECTED_TESTS," \
      "failed ${failed:-unknown}, skipped $skipped, warnings $warnings)"
    stop "cuda build or ctest did not meet the acceptance checks (see $LOGDIR/)"
  fi
  for app in "${apps[@]}"; do
    if [ ! -x "build/cuda/apps/$app" ]; then
      say "BUILD: FAIL (build/cuda/apps/$app missing after the build)"
      stop "the cuda build has no $app"
    fi
  done
  say "BUILD: PASS ($how, $total/$total tests, skipped 0, warnings 0, $((SECONDS - start)) s," \
    "commit $short)"
}

# The runner owns the checkpoint files and handles the incomplete configurations.
f21_run_campaign() {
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
f21_campaign_hours() {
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
f21_campaign_status() {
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
  if ! hours=$(f21_campaign_hours 2>"$LOGDIR/solve_hours.log"); then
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

# .venv with NumPy and matplotlib (the analyses).
f21_python_check() {
  "$PY" -I -c 'import numpy, matplotlib' >"$LOGDIR/python.log" 2>&1 ||
    stop "NumPy or matplotlib missing in .venv: run scripts/setup_python.sh"
}

# G-set files of data/gset (in git) with the SHA-256 of data/gset/SHA256SUMS.
f21_gset_check() {
  local name expected actual
  [ -f data/gset/SHA256SUMS ] || stop "data/gset/SHA256SUMS missing"
  for name in "$@"; do
    [ -f "data/gset/$name" ] || stop "data/gset/$name missing (it is in git: check the checkout)"
    expected=$(awk -v n="$name" '$2 == n { print $1 }' data/gset/SHA256SUMS)
    [ -n "$expected" ] || stop "data/gset/SHA256SUMS has no line for $name"
    actual=$(sha256sum -- "data/gset/$name" | cut -d ' ' -f 1)
    [ "$actual" = "$expected" ] ||
      stop "data/gset/$name has SHA-256 ${actual:0:12}, expected ${expected:0:12}"
  done
}

# K2000 with the SHA-256 of its table in data/README.md (the first SHA-256 row after "## K2000").
f21_k2000_check() {
  local expected actual
  expected=$(awk '/^## K2000/ { k = 1; next } /^## / { k = 0 }
       k && /^\| SHA-256/ { gsub(/[`| ]/, "", $0); sub(/^SHA-256/, "", $0); print; exit }' \
    data/README.md)
  [[ "$expected" =~ ^[0-9a-f]{64}$ ]] || stop "no SHA-256 of K2000 in data/README.md"
  [ -f "$K2000_FILE" ] || stop "$K2000_FILE missing: run bash scripts/fetch_data.sh --k2000"
  actual=$(sha256sum -- "$K2000_FILE" | cut -d ' ' -f 1)
  [ "$actual" = "$expected" ] ||
    stop "$K2000_FILE has SHA-256 ${actual:0:12}, expected ${expected:0:12}: run bash$(
      ) scripts/fetch_data.sh --k2000"
}

# The verdict (PASS, FAIL, ...) and the commit of the header (short or long) of the summary of a
# script of phase 21: the first line "<PREFIX> <date> branch=... commit=<sha> ..." and the line
# "<PREFIX>_VERDICT: <verdict> ...". "- -" when the file or a field is missing.
f21_summary_verdict() {
  local file=$1 verdict commit
  if [ ! -f "$file" ]; then
    echo "- -"
    return
  fi
  verdict=$(grep -m 1 -E '^F21[A-Z0-9]+_VERDICT: ' "$file" | sed 's/^[^:]*: \([A-Z]*\).*/\1/')
  commit=$(head -n 1 "$file" | grep -o ' commit=[0-9a-f]*' | cut -d = -f 2)
  echo "${verdict:--} ${commit:--}"
}
