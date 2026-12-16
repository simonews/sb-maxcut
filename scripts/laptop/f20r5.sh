#!/usr/bin/env bash
# F20-R5: G9 validation and local timings. Commit on fase-20 before running.
# Estimate 40-80 min. Builds 124+125+347+325 = 921 s. Both R together give
# 2 * (1024+4096) * sum(n^2 M) = 1179.65 T operations per variant and pass.
# (Review of cldArchitect: dense 32000 instead of 40000, inside the 32768 limit
# of G2 and of the spectrum, so G2, G4 and G9 all run with dt auto; EQ with
# R 1001, not a multiple of 8.)
# G4 at 41.0 Top/s: 29 s. G2 at 58.8 Top/s: 20 s. Assume G9 field
# costs 1/4 to 1 times G4. Four passes (warm-up + 3) give 4*(20+29+5*(7..29))
# = 336..776 s for products. Allow 900..2400 s for setup, checks, tuning and
# state traffic plus 210..570 s for sanitizer, EQ, roofs and analysis.
# Total 2367..4667 s. SBMC_BMMA_QUICK=1 selects the sanitizer subset only.
# stdout equals results/f20/g9/summary.txt after preflight. Logs: ~/sbmc_logs/f20r5/.
# Exit 0: PASS, 1: FAIL or STOP, 2: arguments, 130: interrupted.
set -u
export LC_ALL=C

OUT=results/f20/g9
LOGDIR="$HOME/sbmc_logs/f20r5"
PRESETS=(cpu-strict cpu cuda-strict cuda)
EXPECTED_TESTS=(50 50 73 73)
NVCC_BUILD=V13.4.92
POWER_SMI="${F20R5_POWER_SMI:-/mnt/c/Windows/system32/nvidia-smi.exe}"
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
ROOFS=()
LABELS=(g2 g4 g9 g9_k128_64x32 g9_k128_128x64 g9_k256_64x32 g9_k256_128x64)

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
    if [[ "$line" == F20R5_VERDICT:* ]]; then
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
  say "F20R5_VERDICT: FAIL (stopped; full logs: $LOGDIR/)"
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
  say "F20R5 $(date -u +%Y-%m-%dT%H:%M:%SZ) branch=$BRANCH commit=$commit cpu=\"$cpu\"" \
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
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f scripts/laptop/f20r5.sh ]; } ||
    stop "not in the root of the repository (F20-R5 applied?)"
  BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)
  [ "$BRANCH" = fase-20 ] || stop "branch ${BRANCH:-unknown}: the procedure runs on fase-20"
  local outside
  local entries
  entries=$(git status --porcelain --no-renames --untracked-files=all) || stop "git status failed"
  outside=$(printf '%s\n' "$entries" | grep -v -E "^.. $OUT/" |
    cut -c4- | head -n 3 | paste -sd ' ' -)
  [ -z "$outside" ] || stop "the tree is not clean, commit F20-R5 first: $outside"
  mkdir -p "$LOGDIR" "$OUT/eq" "$OUT/runs" || stop "cannot create $LOGDIR or $OUT"
  OUT_READY=1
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
  local preset=$1 file="$OUT/test_sb_bmma_$1.txt" log="$LOGDIR/test_sb_bmma_$1.log" status line
  progress "test_sb_bmma $preset"
  timeout -k 10 "$TEST_TIMEOUT_S" "build/$preset/tests/gpu/test_sb_bmma" >"$log" 2>&1
  status=$?
  cp -- "$log" "$file" || stop "cannot save $file"
  line=$(grep '^BMMA_SUMMARY:' "$file")
  if [ "$status" != 0 ] || ! grep -Fxq 'BMMA_VERDICT: PASS' "$file" ||
    [ "$line" != "BMMA_SUMMARY: sass=89 configs=4 comparisons=208" ]; then
    stop "test_sb_bmma $preset failed or skipped (exit $status)" "$log"
  fi
  say "TEST_$preset: PASS ($line)"
  while IFS= read -r line; do say "$line"; done < <(grep '^BMMA_RESOURCE ' "$file")
}

# The loaded resource counters above cover local memory. Also save the static
# resource report (including stack) and check the opcodes found in the solver.
inspect_code() {
  local dump="$TOOLKIT_ROOT/bin/cuobjdump" binary=build/cuda/tests/gpu/test_sb_bmma
  local resources="$LOGDIR/resources.log" sass="$LOGDIR/sass.log"
  if [ ! -x "$dump" ]; then
    say "BMMA_CODE: SKIP (no cuobjdump at $dump)"
    return
  fi
  if ! "$dump" --dump-resource-usage "$binary" >"$resources" 2>&1 ||
    ! "$dump" --dump-sass "$binary" >"$sass" 2>&1; then
    say "BMMA_CODE: FAIL (see $resources and $sass)"
    return 1
  fi
  awk '/Function / { use = /bmma_field/ } use' "$resources" >"$OUT/bmma_resources.txt"
  if grep -Eq '(STACK|LOCAL):[[:space:]]*[1-9]' "$OUT/bmma_resources.txt"; then
    say "BMMA_CODE: FAIL (stack or local memory, see $resources)"
    return 1
  fi
  if ! awk '
    /code for sm_/ {arch = $NF; field = 0}
    /Function :/ {field = /bmma_field/}
    field && /BMMA\.88128\.XOR\.POPC/ {small[arch]++}
    field && /BMMA\.168256\.XOR\.POPC/ {large[arch]++}
    END {exit !(small["sm_75"] && small["sm_89"] && large["sm_89"] && !large["sm_75"])}
  ' "$sass"; then
    say "BMMA_CODE: FAIL (unexpected solver opcodes, see $sass)"
    return 1
  fi
  say "BMMA_CODE: PASS (sm_75 k128, sm_89 k128 and k256, see $resources)"
}

sanitize() {
  local tool=$1 log="$LOGDIR/$1.log" status reason
  local exe="${F20R5_SANITIZER:-$TOOLKIT_ROOT/bin/compute-sanitizer}"
  if [ ! -x "$exe" ]; then
    say "SANITIZER_G9 $tool: SKIP (compute-sanitizer missing at $exe)"
    return
  fi
  progress "G9 $tool"
  SBMC_BMMA_QUICK=1 timeout -k 10 600 "$exe" --tool "$tool" --error-exitcode 1 \
    build/cuda/tests/gpu/test_sb_bmma >"$log" 2>&1
  status=$?
  reason=$(grep -m 1 -o -E 'Failed to initialize WDDM debugger interface|Device not supported' \
    "$log")
  if grep -Eq 'ERROR SUMMARY: [1-9]|RACECHECK SUMMARY: [1-9]' "$log"; then
    say "SANITIZER_G9 $tool: FAIL (errors or hazards, see $log)"
    return 1
  elif [ -n "$reason" ]; then
    say "SANITIZER_G9 $tool: SKIP ($reason, see $log)"
  elif [ "$status" = 0 ] && grep -Fxq 'BMMA_VERDICT: PASS' "$log" &&
    grep -Fxq 'BMMA_SUMMARY: sass=89 configs=4 comparisons=4' "$log" &&
    grep -Eq 'ERROR SUMMARY: 0 errors|RACECHECK SUMMARY: 0 hazards' "$log"; then
    say "SANITIZER_G9 $tool: PASS (four tiles, n=513 R=9)"
  else
    say "SANITIZER_G9 $tool: FAIL (exit $status, see $log)"
    return 1
  fi
}

bench() {
  local log="$LOGDIR/bench.log" line
  rm -f -- "$OUT/roofs.csv" || stop "cannot clear previous roofs"
  if timeout -k 10 "$TEST_TIMEOUT_S" build/cuda/apps/sbmc_bench compute \
    --notes "$NOTES" --out "$OUT/roofs.csv" >"$log" 2>&1 &&
    [ "$(grep -Ec '^BENCH compute (bmma|bmma256|imma|popc) .*check=PASS' "$log")" = 4 ] &&
    [ -s "$OUT/roofs.csv" ]; then
    ROOFS=(--roofs "$OUT/roofs.csv")
    while IFS= read -r line; do
      say "BENCH: INFO $line"
    done < <(grep -E '^BENCH compute (bmma|bmma256|imma|popc) ' "$log")
  else
    say "BENCH: INFO unavailable (see $log)"
  fi
}

# One invocation per configuration. Store the report beside the timing CSV.
sample() {
  local stage=$1 name=$2 label=$3 size=$4 steps=$5 dt=${6:-auto}
  local stem="${name}_r${size}_$label" log path variant=${label%%_*}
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
  case "$label" in
    g4) extra+=(--bit-encoding 1) ;;
    g9) extra+=(--bmma-config auto) ;;
    g9_*) extra+=(--bmma-config "${label#g9_}") ;;
  esac
  progress "$stage $stem M=$steps dt=$dt"
  rm -f -- "$path.csv" "$path.log" || stop "cannot clear $path"
  timeout -k 10 "$TEST_TIMEOUT_S" build/cuda/apps/sbmc_run "${instance[@]}" --name "$name" \
    --variant "$variant" --algo dsb --replicas "$size" --steps "$steps" --dt "$dt" \
    --target none --seed 1 --notes "$NOTES" --out "$path.csv" "${extra[@]}" >"$log" 2>&1 ||
    return 1
  [ -s "$path.csv" ] && cp -- "$log" "$path.log"
}

equal_case() {
  local name=$1 steps=$2 size=$3 label log="$LOGDIR/eq_$1.log"
  local -a files=()
  for label in "${LABELS[@]}"; do
    if ! sample eq "$name" "$label" "$size" "$steps"; then
      say "EQ_$name: FAIL (see $LOGDIR/eq_${name}_r${size}_$label.log)"
      return 1
    fi
    files+=("$OUT/eq/${name}_r${size}_${label}_replicas.csv")
  done
  if "$PY" -I -B python/sbmc_g9.py eq --files "${files[@]}" >"$log" 2>&1 &&
    grep -Fxq "EQ $name files=7 rows=$size mismatches=0 PASS" "$log"; then
    say "$(cat "$log")"
  else
    say "EQ_$name: FAIL ($(head -n 1 "$log"), see $log)"
    return 1
  fi
}

measure() {
  local name label size steps line log="$LOGDIR/analysis.log" file
  local expected=0 failures=0
  say "MEASURE: INFO reps=3 warmup=1 target=none seed=1 dt=auto"
  rm -f -- "$OUT/analysis/g9_summary.csv" "$OUT/analysis/plots/g9_speedup.png" ||
    stop "cannot clear previous analysis"
  for name in K2000 dense10000 dense20000 dense32000; do
    case "$name" in
      K2000) steps=1000 ;;
      dense10000) steps=200 ;;
      dense20000) steps=100 ;;
      dense32000) steps=50 ;;
    esac
    for size in 1024 4096; do
      for label in "${LABELS[@]}"; do
        file="$LOGDIR/runs_${name}_r${size}_$label.log"
        if sample runs "$name" "$label" "$size" "$steps"; then
          expected=$((expected + 1))
          continue
        fi
        say "MEASURE: INFO unavailable (see $file)"
        failures=$((failures + 1))
      done
    done
  done
  if "$PY" -I -B python/sbmc_g9.py summary --runs "$OUT/runs" --out "$OUT/analysis" \
    "${ROOFS[@]}" >"$log" 2>&1 && [ "$(grep -c '^MEASURE ' "$log")" = "$expected" ] &&
    [ -s "$OUT/analysis/g9_summary.csv" ] && [ -s "$OUT/analysis/plots/g9_speedup.png" ]; then
    while IFS= read -r line; do say "$line"; done <"$log"
    say "SUMMARY: INFO measured=$expected failures=$failures"
  else
    say "SUMMARY: INFO unavailable (see $log)"
  fi
}

run_all() {
  local start_all
  start_all=$(date +%s)

  # 1. Checks.
  unset SBMC_BMMA_QUICK SBMC_SA_GPU_QUICK SBMC_BSB_PROBE SBMC_STREAM_BIG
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
  standalone cuda-strict
  standalone cuda
  local eq=PASS verdict=FAIL clean=1
  inspect_code || clean=0
  sanitize memcheck || clean=0
  sanitize racecheck || clean=0
  bench
  equal_case K2000 200 1024 || eq=FAIL
  equal_case dense3001 100 1001 || eq=FAIL
  say "EQ: $eq"
  if [ "$eq" = PASS ]; then
    measure
  else
    say "MEASURE: INFO skipped after EQ failure"
  fi
  git_status_line
  if [ "$eq" = PASS ] && [ "$GIT_OK" = 1 ] && [ "$clean" = 1 ]; then
    verdict=PASS
  fi
  say "F20R5_VERDICT: $verdict (total $(($(date +%s) - start_all)) s; full logs: $LOGDIR/)"
  emit_summary
  [ "$verdict" = PASS ]
}

trap 'exit 130' INT TERM

if (( $# > 1 )); then
  echo 'usage: bash scripts/laptop/f20r5.sh [NOTES]' >&2
  exit 2
fi
NOTES=${1:-F20-R5 laptop validation}
if [[ "$NOTES" == *'<'* || "$NOTES" == *'>'* || "$NOTES" == *$'\n'* || "$NOTES" == *$'\r'* ]]; then
  echo 'NOTES must be free of angle brackets and line breaks' >&2
  exit 2
fi
run_all
