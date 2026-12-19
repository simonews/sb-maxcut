#!/usr/bin/env bash
# F20-R4: C4 CPU validation and local timings. Commit on fase-20 before running.
# Estimate 48-84 min. E9 C1 at K2000, R=1024, M=200, 16 threads: 2.63 s.
# Scale by n^2 M: 2.63 * (2.5 + 3.125 + 6.25 + 10) = 57.5 s at 16 threads.
# At one thread halve the last two M and assume 6-10x: 2.63 * 13.75 * (6-10).
# At n=20000 each step reads 32 * 400 MB = 12.8 GB of J, so allow up to parity.
# Assume C4 costs 0.4-1.0 times C1. Four runs each including warm-up, plus 1029 s
# for builds and 300-600 s for extra tests, prep and analysis:
# 4 * (57.5 + 217 to 362) * (1.4 to 2) + 1029 + (300 to 600) = 2866-4985 s.
# stdout equals results/f20/c4/summary.txt after preflight; full logs in ~/sbmc_logs/f20r4/.
# Exit 0: PASS, 1: FAIL or STOP, 2: arguments, 130: interrupted.
set -u
export LC_ALL=C

OUT=results/f20/c4
LOGDIR="$HOME/sbmc_logs/f20r4"
PRESETS=(cpu-strict cpu cuda-strict cuda)
EXPECTED_TESTS=(49 49 71 71)
NVCC_BUILD=V13.4.92
POWER_SMI="${F20R4_POWER_SMI:-/mnt/c/Windows/system32/nvidia-smi.exe}"
MIN_POWER_W=55
TEST_TIMEOUT_S=1800
PY=.venv/bin/python

BRANCH=""
TOOLKIT_ROOT=""
POWER_W=""
GPU_CC=""
BUILD_VERDICT=""
GIT_OK=0
OUT_READY=0
SUMMARY=()

# say WORDS...: one line of the summary (the words joined by spaces).
say() {
  SUMMARY+=("$*")
}

# progress WORDS...: one line on stderr, not in the summary.
progress() {
  printf '... %s\n' "$*" >&2
}

# The summary on stdout and in summary.txt: in order when there is no failure; otherwise the
# ": FAIL" lines first, then the other error lines, then the rest, each group in order.
emit_summary() {
  local line fail=() errors=() rest=() verdict=()
  for line in "${SUMMARY[@]}"; do
    if [[ "$line" == F20R4_VERDICT:* ]]; then
      verdict+=("$line")
    elif [[ "$line" == "  "* ]]; then
      errors+=("$line")  # detail lines, also those that quote a FAIL of a test
    elif [[ "$line" == *": FAIL"* ]]; then
      fail+=("$line")
    elif [[ "$line" == *": ERRORS"* || "$line" == *": NOT_ATTACHED"* ||
      "$line" == *": TILE_UNSUPPORTED"* || "$line" == STOP:* ]]; then
      errors+=("$line")
    else
      rest+=("$line")
    fi
  done
  SUMMARY=("${fail[@]}" "${errors[@]}" "${rest[@]}" "${verdict[@]}")
  printf '%s\n' "${SUMMARY[@]}"
  if [ "$OUT_READY" -eq 1 ]; then
    printf '%s\n' "${SUMMARY[@]}" >"$OUT/summary.txt"
  fi
}

stop() {
  say "STOP: $1"
  if [ -n "${2:-}" ]; then
    say "  see: $2"
    if [ -f "$2" ]; then
      local line
      while IFS= read -r line; do
        say "  | $line"
      done < <(tail -n 5 "$2" | cut -c1-150)
    fi
  fi
  say "F20R4_VERDICT: FAIL (stopped; full logs: $LOGDIR/)"
  emit_summary
  exit 1
}

# first_errors LOG: up to 3 lines of LOG that name an error or a failed test.
first_errors() {
  grep -m 3 -E 'error|Error|FAILED|\*\*\*Failed|\*\*\*Exception|\*\*\*Timeout' "$1" |
    cut -c1-150
}

header() {
  local omp cpu commit gpu
  omp=$(env | grep '^OMP_' | grep -viE '(TOKEN|SECRET|KEY|PASSWORD)[^=]*=' | sort | tr '\n' ' ')
  omp=${omp% }
  cpu=$(sed -n 's/^model name[[:space:]]*:[[:space:]]*//p' /proc/cpuinfo | head -n 1)
  commit=$(git rev-parse --short HEAD)
  gpu=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null |
    head -n 1)
  say "F20R4 $(date -u +%Y-%m-%dT%H:%M:%SZ) branch=$BRANCH commit=$commit cpu=\"$cpu\"" \
    "nproc=$(nproc) OMP=${omp:-none} gpu=\"${gpu:-unknown}\" cc=$GPU_CC"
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

# 1. Checks.
checks() {
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f scripts/laptop/f20r4.sh ]; } ||
    stop "not in the root of the repository (F20-R4 applied?)"
  BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)
  [ "$BRANCH" = fase-20 ] || stop "branch ${BRANCH:-unknown}: the procedure runs on fase-20"
  local outside
  local entries
  entries=$(git status --porcelain --no-renames --untracked-files=all) || stop "git status failed"
  outside=$(printf '%s\n' "$entries" | grep -v -E "^.. $OUT/" |
    cut -c4- | head -n 3 | paste -sd ' ' -)
  [ -z "$outside" ] || stop "the tree is not clean, commit F20-R4 first: $outside"
  mkdir -p "$LOGDIR" "$OUT/eq" "$OUT/runs" || stop "cannot create $LOGDIR or $OUT"
  OUT_READY=1
  grep -qw avx_vnni /proc/cpuinfo || stop "avx_vnni missing in /proc/cpuinfo"
  [ -s data/raw/k2000/WK2000_1.rud ] ||
    stop "missing WK2000_1.rud: run scripts/fetch_data.sh --k2000"
  local bad_modes
  bad_modes=$(git ls-files -s | awk '$1 == "100755" && $0 !~ /\.sh$/')
  if [ -n "$bad_modes" ]; then
    say "MODES: FAIL (non-shell executable files)"
    while IFS= read -r line; do say "  | $line"; done <<<"$bad_modes"
    stop "tracked non-.sh files have mode 100755"
  fi
  [ -f CMakeUserPresets.json ] ||
    stop "CMakeUserPresets.json missing: run scripts/setup_cuda_pypi.sh"
  local preset
  for preset in cuda cuda-strict; do
    grep -q "\"name\": \"$preset\"" CMakeUserPresets.json ||
      stop "CMakeUserPresets.json has no preset $preset: run scripts/setup_cuda_pypi.sh"
  done
  TOOLKIT_ROOT=$(sed -n \
    's/^[[:space:]]*"toolkit-root":[[:space:]]*"\(.*\)",\{0,1\}[[:space:]]*$/\1/p' \
    CMakeUserPresets.json)
  [ -x "$TOOLKIT_ROOT/bin/nvcc" ] ||
    stop "no nvcc in the toolkit root '$TOOLKIT_ROOT': run scripts/setup_cuda_pypi.sh"
  local nvcc
  nvcc=$("$TOOLKIT_ROOT/bin/nvcc" --version 2>&1 | grep -o 'V[0-9][0-9.]*' | tail -n 1)
  [ "$nvcc" = "$NVCC_BUILD" ] ||
    stop "nvcc ${nvcc:-unknown}, expected $NVCC_BUILD: run scripts/setup_cuda_pypi.sh"
  local tool
  for tool in cmake ctest ninja g++ git timeout nvidia-smi awk; do
    command -v "$tool" >/dev/null 2>&1 || stop "missing prerequisite: $tool"
  done
  if ! "$PY" -I -c 'import numpy, matplotlib' >/dev/null 2>&1; then
    stop "NumPy or matplotlib missing in .venv: run scripts/setup_python.sh"
  fi
  GPU_CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 |
    tr -d ' \r')
  [ "$GPU_CC" = 8.9 ] ||
    stop "GPU 0 has compute capability '${GPU_CC:-unknown}': expected 8.9 (RTX 4050 Laptop)"
}

# 2. build_preset PRESET EXPECTED: build from scratch and ctest, as in f12r1.sh; one BUILD line
# (more on a failure); sets BUILD_VERDICT.
build_preset() {
  local preset="$1" expected="$2" base="$LOGDIR/$1" start seconds
  local configure=- build=- tests=- log warnings total failed skipped passed verdict
  case "$preset" in
    '' | *[!a-z0-9-]*) stop "invalid preset name '$preset'" ;;
  esac
  progress "build and ctest of $preset"
  start=$(date +%s)
  rm -rf -- "build/$preset" || stop "cannot clear build/$preset"
  rm -f -- "${base}_configure.log" "${base}_build.log" "${base}_ctest.log" ||
    stop "cannot clear previous $preset build logs"
  cmake --preset "$preset" 2>&1 | tee "${base}_configure.log" >&2
  configure=${PIPESTATUS[0]}
  log="${base}_configure.log"
  if [ "$configure" -eq 0 ]; then
    cmake --build --preset "$preset" 2>&1 | tee "${base}_build.log" >&2
    build=${PIPESTATUS[0]}
    log="${base}_build.log"
    if [ "$build" -eq 0 ]; then
      ctest --preset "$preset" 2>&1 | tee "${base}_ctest.log" >&2
      tests=${PIPESTATUS[0]}
      log="${base}_ctest.log"
    fi
  fi
  warnings=$(cat "${base}_configure.log" "${base}_build.log" 2>/dev/null | grep -ci warning)
  total=0
  failed=0
  skipped=0
  if [ -f "${base}_ctest.log" ]; then
    total=$(sed -n 's/.* tests failed out of \([0-9]*\).*/\1/p' "${base}_ctest.log")
    failed=$(sed -n 's/.*tests passed, \([0-9]*\) tests failed out of.*/\1/p' \
      "${base}_ctest.log")
    skipped=$(grep -c '\*\*\*Skipped' "${base}_ctest.log")
  fi
  total=${total:-0}
  failed=${failed:-0}
  passed=$((total - failed - skipped))
  verdict=FAIL
  if [ "$tests" = 0 ] && [ "$total" -eq "$expected" ] && [ "$failed" -eq 0 ] &&
    [ "$skipped" -eq 0 ] && [ "$warnings" -eq 0 ]; then
    verdict=PASS
  fi
  BUILD_VERDICT=$verdict
  seconds=$(($(date +%s) - start))
  printf 'preset=%s configure=%s build=%s ctest=%s warnings=%s total=%s failed=%s' \
    "$preset" "$configure" "$build" "$tests" "$warnings" "$total" "$failed" \
    >>"$OUT/build_summary.txt"
  printf ' skipped=%s passed=%s expected=%s seconds=%s verdict=%s\n' \
    "$skipped" "$passed" "$expected" "$seconds" "$verdict" >>"$OUT/build_summary.txt"
  if [ "$verdict" = PASS ]; then
    say "BUILD_$preset: PASS ($passed/$total, skipped $skipped, warnings $warnings, $seconds s)"
    return
  fi
  say "BUILD_$preset: FAIL ($passed/$total, expected $expected; skipped $skipped," \
    "warnings $warnings, $seconds s; exit configure $configure, build $build, ctest $tests)"
  if [ "$skipped" -gt 0 ]; then
    say "  skipped: $(sed -n 's/^[[:space:]]*[0-9]* - \(.*\) (Skipped)$/\1/p' \
      "${base}_ctest.log" | paste -sd ' ' -)"
  fi
  if [ "$configure" != 0 ] || [ "$build" != 0 ] || [ "$failed" -gt 0 ] || [ "$tests" != 0 ]; then
    say "  see: $log"
    local line
    while IFS= read -r line; do
      say "  | $line"
    done < <(first_errors "$log")
  fi
  if [ "$warnings" -gt 0 ]; then
    say "  warnings: $(cat "${base}_configure.log" "${base}_build.log" 2>/dev/null |
      grep -i -m 1 warning | cut -c1-150)"
  fi
}

# GIT_STATUS line; sets GIT_OK.
git_status_line() {
  local entries count outside
  entries=$(git status --porcelain --no-renames --untracked-files=all) || stop "git status failed"
  count=$(printf '%s' "$entries" | grep -c .)
  outside=$(printf '%s\n' "$entries" | grep -v -E "^.. $OUT/" | grep . | cut -c4- |
    head -n 3 | paste -sd ' ' -)
  GIT_OK=0
  if [ -z "$outside" ]; then
    GIT_OK=1
    progress "GIT_STATUS: PASS ($count entries, all in $OUT/)"
  else
    say "GIT_STATUS: FAIL (changes outside $OUT/: $outside)"
  fi
}

standalone() {
  local preset=$1 file="$OUT/test_sb_vnni_$1.txt" log="$LOGDIR/test_sb_vnni_$1.log" status
  progress "test_sb_vnni $preset"
  timeout -k 10 "$TEST_TIMEOUT_S" "build/$preset/tests/cpu/test_sb_vnni" >"$log" 2>&1
  status=$?
  cp -- "$log" "$file" || stop "cannot save $file"
  if [ "$status" != 0 ] || ! grep -qx 'C4_VERDICT: PASS' "$file" ||
    ! grep -qx 'C4_SUMMARY: avx_vnni=1 rows=65 comparisons=450' "$file"; then
    stop "test_sb_vnni $preset failed or skipped (exit $status)" "$log"
  fi
  say "TEST_$preset: PASS ($(grep '^C4_SUMMARY:' "$file"))"
}

# One invocation per configuration. Only the correctness runs write replica rows.
sample() {
  local stage=$1 name=$2 variant=$3 threads=$4 steps=$5 size=$6
  local stem="${name}_${variant}_t$threads" log path
  local -a instance=(--dense "${name#dense}" --instance-seed 1) extra
  if [ "$name" = K2000 ]; then
    instance=(--instance data/raw/k2000/WK2000_1.rud)
  fi
  path="$OUT/$stage/$stem"
  log="$LOGDIR/${stage}_$stem.log"
  if [ "$stage" = eq ]; then
    extra=(--warmup 0 --reps 1 --replica-out "${path}_replicas.csv")
    rm -f -- "${path}_replicas.csv" || stop "cannot clear previous replica file"
  else
    extra=(--warmup 1 --reps 3)
  fi
  progress "$stage $stem R=$size M=$steps"
  rm -f -- "$path.csv" || stop "cannot clear $path.csv"
  timeout -k 10 "$TEST_TIMEOUT_S" build/cpu/apps/sbmc_run "${instance[@]}" --name "$name" \
    --variant "$variant" --algo dsb --threads "$threads" --replicas "$size" --steps "$steps" \
    --dt auto --target none --seed 1 --notes "$NOTES" --out "$path.csv" "${extra[@]}" \
    >"$log" 2>&1
}

equal_case() {
  local name=$1 steps=$2 variant message log="$LOGDIR/eq_$1.log"
  for variant in c1 c4; do
    if ! sample eq "$name" "$variant" 16 "$steps" 64; then
      say "EQ_$name: FAIL (see $LOGDIR/eq_${name}_${variant}_t16.log)"
      return 1
    fi
  done
  if "$PY" -I -B python/sbmc_c4.py eq --a "$OUT/eq/${name}_c1_t16_replicas.csv" \
    --b "$OUT/eq/${name}_c4_t16_replicas.csv" >"$log" 2>&1 &&
    grep -Fxq "EQ $name c1 c4 rows=64 mismatches=0 PASS" "$log"; then
    say "$(cat "$log")"
  else
    message=$(head -n 1 "$log")
    say "EQ_$name: FAIL ($message, see $log)"
    return 1
  fi
}

measure() {
  local name variant threads steps line ok=1 log="$LOGDIR/analysis.log"
  say "MEASURE: INFO R=1024, reps=3, warmup=1, M halved at 1 thread for n=10000 and 20000"
  rm -f -- "$OUT/analysis/c4_summary.csv" "$OUT/analysis/plots/c4_speedup.png" ||
    stop "cannot clear previous analysis"
  for name in K2000 dense5000 dense10000 dense20000; do
    for threads in 1 16; do
      case "$name" in
        K2000) steps=500 ;;
        dense5000) steps=100 ;;
        dense10000) steps=50 ;;
        dense20000) steps=20 ;;
      esac
      if [ "$threads" = 1 ] && [ "$steps" -le 50 ]; then
        steps=$((steps / 2))
      fi
      for variant in c1 c4; do
        if ! sample runs "$name" "$variant" "$threads" "$steps" 1024; then
          say "MEASURE: INFO unavailable (see $LOGDIR/runs_${name}_${variant}_t$threads.log)"
          ok=0
        fi
      done
    done
  done
  if [ "$ok" != 1 ]; then
    say "SUMMARY: INFO unavailable (incomplete measurements)"
  elif "$PY" -I -B python/sbmc_c4.py summary --runs "$OUT/runs" --out "$OUT/analysis" \
    >"$log" 2>&1 && [ "$(grep -c '^MEASURE ' "$log")" = 16 ] &&
    [ -s "$OUT/analysis/c4_summary.csv" ] && [ -s "$OUT/analysis/plots/c4_speedup.png" ]; then
    while IFS= read -r line; do say "$line"; done <"$log"
  else
    say "SUMMARY: INFO unavailable (see $log)"
  fi
}

run_all() {
  local start_all
  start_all=$(date +%s)

  # 1. Checks.
  unset SBMC_SA_GPU_QUICK SBMC_BSB_PROBE SBMC_STREAM_BIG
  local omp_name
  while IFS= read -r omp_name; do unset "$omp_name"; done < <(compgen -v OMP_)
  checks
  power_check
  cp -- "$LOGDIR/power.log" "$OUT/power.txt" || stop "cannot write $OUT/power.txt"
  header
  say "NOTES=$NOTES"
  say "OMP_PLACES and OMP_PROC_BIND unset (WSL, as in F19-R1)"
  say "MODES: PASS  POWER: PASS (Current Power Limit $POWER_W W, at least $MIN_POWER_W W)"

  # 2. Builds from scratch.
  printf 'toolchain cmake=%s ninja=%s gcc=%s nvcc=%s toolkit_root=%s\n' \
    "$(cmake --version | sed -n 's/^cmake version //p')" "$(ninja --version)" \
    "$(g++ -dumpfullversion)" "$NVCC_BUILD" "$TOOLKIT_ROOT" >"$OUT/build_summary.txt"
  local i builds_ok=1
  for i in "${!PRESETS[@]}"; do
    build_preset "${PRESETS[$i]}" "${EXPECTED_TESTS[$i]}"
    if [ "$BUILD_VERDICT" != PASS ]; then
      builds_ok=0
    fi
  done
  [ "$builds_ok" -eq 1 ] || stop "a build or CTest failed"
  standalone cpu-strict
  standalone cpu
  local eq=PASS verdict=FAIL
  equal_case K2000 200 || eq=FAIL
  equal_case dense3001 100 || eq=FAIL
  say "EQ: $eq"
  if [ "$eq" = PASS ]; then
    measure
  else
    say "MEASURE: INFO skipped after EQ failure"
  fi
  git_status_line
  if [ "$eq" = PASS ] && [ "$GIT_OK" = 1 ]; then
    verdict=PASS
  fi
  say "F20R4_VERDICT: $verdict (total $(($(date +%s) - start_all)) s; full logs: $LOGDIR/)"
  emit_summary
  [ "$verdict" = PASS ]
}

trap 'exit 130' INT TERM

if (( $# > 1 )); then
  echo 'usage: bash scripts/laptop/f20r4.sh [NOTES]' >&2
  exit 2
fi
NOTES=${1:-F20-R4 laptop validation}
if [[ "$NOTES" == *'<'* || "$NOTES" == *'>'* || "$NOTES" == *$'\n'* || "$NOTES" == *$'\r'* ]]; then
  echo 'NOTES must be free of angle brackets and line breaks' >&2
  exit 2
fi
run_all
