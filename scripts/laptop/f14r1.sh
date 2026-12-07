#!/usr/bin/env bash
# F14-R1: clean CPU/CUDA builds, WMMA validation, strict engine regressions and sanitizer.
# Run on the laptop in WSL from the root of branch fase-14 after committing the delivery.
# Estimate: 30-90 minutes, depending on cold builds and memcheck. Five filtered racecheck
# samples share a single ten-minute budget. No performance measurements are taken.
# stdout equals results/f14/r1/summary.txt after preflight; full logs in ~/sbmc_logs/f14r1/.
# Exit 0: PASS, 1: FAIL or STOP, 2: arguments, 130: interrupted.
set -u
export LC_ALL=C

OUT=results/f14/r1
LOGDIR="$HOME/sbmc_logs/f14r1"
PRESETS=(cpu-strict cpu cuda-strict cuda)
EXPECTED_TESTS=(38 38 54 54)
NVCC_BUILD=V13.4.92
POWER_SMI="${F14R1_POWER_SMI:-/mnt/c/Windows/system32/nvidia-smi.exe}"
MIN_POWER_W=55
G3B_G2_CASES=14
SANITIZER_TIMEOUT_S=3600
TEST_TIMEOUT_S=1800
PY=.venv/bin/python

BRANCH=""
TOOLKIT_ROOT=""
SANITIZER=""
POWER_W=""
GPU_CC=""
BUILD_VERDICT=""
SANITIZER_VERDICT=""
TEST_VERDICT=""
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
  local line fail=() errors=() rest=()
  for line in "${SUMMARY[@]}"; do
    if [[ "$line" == "  "* ]]; then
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
  SUMMARY=("${fail[@]}" "${errors[@]}" "${rest[@]}")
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
  say "F14R1_VERDICT: FAIL (stopped; full logs: $LOGDIR/)"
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
  say "F14R1 $(date -u +%Y-%m-%dT%H:%M:%SZ) branch=$BRANCH commit=$commit cpu=\"$cpu\"" \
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
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f scripts/laptop/f14r1.sh ]; } ||
    stop "not in the root of the repository (F14-R1 applied?)"
  BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)
  [ "$BRANCH" = fase-14 ] || stop "branch ${BRANCH:-unknown}: the procedure runs on fase-14"
  local outside
  outside=$(git status --porcelain --no-renames --untracked-files=all | grep -v -E "^.. $OUT/" |
    cut -c4- | head -n 3 | paste -sd ' ' -)
  [ -z "$outside" ] || stop "the tree is not clean, commit F14-R1 first: $outside"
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
  SANITIZER="${F14R1_SANITIZER:-$TOOLKIT_ROOT/bin/compute-sanitizer}"
  [ -x "$SANITIZER" ] ||
    stop "compute-sanitizer missing in the toolkit ($SANITIZER): run scripts/setup_cuda_pypi.sh"
  local tool
  for tool in cmake ctest ninja g++ git timeout nvidia-smi awk; do
    command -v "$tool" >/dev/null 2>&1 || stop "missing prerequisite: $tool"
  done
  if ! "$PY" -I -c 'import numpy, matplotlib' >/dev/null 2>&1; then
    stop "NumPy or matplotlib missing in .venv: run scripts/setup_python.sh"
  fi
  [ -f data/raw/k2000/WK2000_1.rud ] ||
    stop "data/raw/k2000/WK2000_1.rud missing: run scripts/fetch_data.sh --k2000"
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
  rm -rf -- "build/$preset"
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

# all_passed P/T: T > 0 and P = T.
all_passed() {
  [ -n "$1" ] && [ "${1%/*}" = "${1#*/}" ] && [ "${1#*/}" -gt 0 ]
}

# run_binary NAME PRESET BINARY: runs a test alone into $OUT/NAME_PRESET.txt and the log; prints
# the exit status. Returns 1 when the binary is missing.
run_binary() {
  local name="$1" preset="$2" binary="$3" file="$OUT/$1_$2.txt"
  if [ ! -x "$binary" ]; then
    printf '%s missing\n' "$binary" >"$file"
    return 1
  fi
  timeout -k 10 "$TEST_TIMEOUT_S" "$binary" 2>&1 | tee "$file" "$LOGDIR/${name}_$preset.log" >&2
  RUN_STATUS=${PIPESTATUS[0]}
}

# say_failures FILE: the first FAIL lines of a test.
say_failures() {
  local line
  say "  see: $1"
  while IFS= read -r line; do
    say "  | $line"
  done < <(grep -m 3 ': FAIL' "$1" | cut -c1-150)
}

# Run a standalone solver test and check its summary, including strict-only T7.
solver_test() {
  local name=$1 tag=$2 preset=$3 binary=$4 parts=$5 line file verdict=PASS part counts
  file="$OUT/${name}_${preset}.txt"
  RUN_STATUS=-
  if ! run_binary "$name" "$preset" "$binary"; then
    stop "$binary missing"
  fi
  line=$(grep -m 1 "^${tag}_SUMMARY: " "$file")
  if [ "$RUN_STATUS" != 0 ] || ! grep -qx "${tag}_VERDICT: PASS" "$file"; then
    verdict=FAIL
  fi
  for part in $parts; do
    counts=$(grep -o " ${part}=[0-9]*/[0-9]*" <<<"$line" | cut -d= -f2)
    if [ "$preset" = cuda ] && [ "$part" = T7 ]; then
      [ "$counts" = 0/0 ] || verdict=FAIL
    else
      all_passed "$counts" || verdict=FAIL
    fi
    if [ "$name" = test_sb_wmma ] && [[ "$part" = T3 || "$part" = T7 ]] &&
      [[ "$counts" =~ ^([0-9]+)/([0-9]+)$ ]] && [ "${BASH_REMATCH[1]}" != "${BASH_REMATCH[2]}" ];
    then
      stop "$name $preset $part failed; Simone's decision is required" "$file"
    fi
  done
  if [ "$name" = test_sb_wmma ]; then
    local fused product equal total
    fused=$(sed -n 's/^INFO G3B CHOSEN .* config=\([^ ]*\) .*/\1/p' "$file")
    product=$(sed -n 's/^INFO G3BC CHOSEN .* config=\([^ ]*\) .*/\1/p' "$file")
    [ -n "$fused" ] && [ -n "$product" ] || verdict=FAIL
    say "CHOSEN_$preset: G3B=${fused:--} G3BC=${product:--} (dense_1031 R=1024)"
    if [ "$preset" = cuda ]; then
      equal=$(grep -c '^INFO G3B_G2 [^ ]*: EQUAL$' "$file")
      total=$(grep -Ec '^INFO G3B_G2 [^ ]*: (EQUAL|DIFFERENT)' "$file")
      [ "$total" = "$G3B_G2_CASES" ] || verdict=FAIL
      grep -qx "INFO G3B_G2_COUNT: $equal/$total" "$file" || verdict=FAIL
      say "INFO_G3B_G2: $equal/$total EQUAL"
    fi
  fi
  say "${name^^}_$preset: $verdict (${line#*: }; exit $RUN_STATUS)"
  [ "$verdict" = PASS ] || say_failures "$file"
  TEST_VERDICT=$verdict
}

# 4. sanitize CASE EXPECTED_APP COMMAND...: compute-sanitizer COMMAND (tool options first).
# Sets SANITIZER_VERDICT and reports the exit status, sanitizer summary and app verdict.
# ATTACHED_CLEAN: exit 0, zero errors (zero hazards for racecheck) and the expected app verdict.
# NOT_ATTACHED: the debugger interface is unavailable. TILE_UNSUPPORTED: as ATTACHED_CLEAN, but the
# tool reports that it does not support the CUDA Tile kernels (its message in the line). ERRORS:
# any other case (with the message of the tool about Tile, if any).
sanitize() {
  local name="$1" expected_app="$2" file="$OUT/sanitizer_$1.txt" status reason app summary clean
  local tile_message limit=$SANITIZER_TIMEOUT_S grace=10
  shift 2
  progress "compute-sanitizer $name"
  if [ ! -x "$SANITIZER" ]; then
    printf '%s missing\n' "$SANITIZER" >"$file"
    SANITIZER_VERDICT=ERRORS
    say "SANITIZER_$name: ERRORS (exit -; $SANITIZER missing; app -)"
    return
  fi
  printf '$ %s %s\n' "$SANITIZER" "$*" | tee "$file" "$LOGDIR/sanitizer_$name.log" >/dev/null
  if [[ "$name" == racecheck* ]]; then
    limit=$((race_deadline - SECONDS - 1))
    grace=1
    if ((limit < 1)); then
      SANITIZER_VERDICT=ERRORS
      say "SANITIZER_$name: ERRORS (ten-minute racecheck budget exhausted)"
      return
    fi
  fi
  timeout -k "$grace" "$limit" "$SANITIZER" "$@" 2>&1 |
    tee -a "$file" "$LOGDIR/sanitizer_$name.log" >&2
  status=${PIPESTATUS[0]}
  printf 'exit %d\n' "$status" | tee -a "$file" "$LOGDIR/sanitizer_$name.log" >/dev/null
  app=$(grep -m 1 -o -E 'SB_WMMA_VERDICT: [A-Z]+' "$file" | cut -c1-70)
  app=${app:-none}
  summary=$(grep -E 'ERROR SUMMARY: [0-9]+ error|RACECHECK SUMMARY: [0-9]+ hazard' "$file" |
    tail -n 1 | sed 's/^=* *//' | cut -c1-80)
  clean='ERROR SUMMARY: 0 errors'
  if [[ "$name" == racecheck* ]]; then
    clean='RACECHECK SUMMARY: 0 hazards'
  fi
  reason=$(grep -m 1 -o -E 'Failed to initialize WDDM debugger interface|Device not supported' \
    "$file")
  tile_message=$(grep '^========= ' "$file" | grep -i 'tile' |
    grep -m 1 -i -E 'not supported|unsupported|not instrumented' | sed 's/^=* *//' | cut -c1-100)
  if [[ "$name" == racecheck_* ]] && {
    ! grep -qx "WMMA_RACE_SAMPLE config=${name##*_} field=1 fused=1 PASS" "$file" ||
      grep -Eiq 'no (matching )?kernels? (were |was )?(launched|instrumented|matched)' "$file"
  }; then
    clean=INVALID_SAMPLE
  fi
  if [ -n "$reason" ]; then
    SANITIZER_VERDICT=NOT_ATTACHED
    say "SANITIZER_$name: NOT_ATTACHED (exit $status; $reason; app $app)"
  elif [ "$status" -eq 0 ] && [[ "$summary" == "$clean"* ]] && [ "$app" = "$expected_app" ] &&
    [ -n "$tile_message" ]; then
    SANITIZER_VERDICT=TILE_UNSUPPORTED
    say "SANITIZER_$name: TILE_UNSUPPORTED (exit 0; $summary; app $app; tool: $tile_message)"
  elif [ "$status" -eq 0 ] && [[ "$summary" == "$clean"* ]] && [ "$app" = "$expected_app" ]; then
    SANITIZER_VERDICT=ATTACHED_CLEAN
    say "SANITIZER_$name: ATTACHED_CLEAN (exit 0; $summary; app $app)"
  else
    SANITIZER_VERDICT=ERRORS
    if [ "$status" -eq 124 ] || [ "$status" -eq 137 ]; then
      summary="timeout after $limit s"
    fi
    say "SANITIZER_$name: ERRORS (exit $status; ${summary:-no summary line}; app $app)"
    say "  see: $file"
    if [ -n "$tile_message" ]; then
      say "  tool: $tile_message"
    fi
  fi
}

# GIT_STATUS line; sets GIT_OK.
git_status_line() {
  local entries count outside
  entries=$(git status --porcelain --no-renames --untracked-files=all)
  count=$(printf '%s' "$entries" | grep -c .)
  outside=$(printf '%s\n' "$entries" | grep -v -E "^.. $OUT/" | grep . | cut -c4- |
    head -n 3 | paste -sd ' ' -)
  GIT_OK=0
  if [ -z "$outside" ]; then
    GIT_OK=1
    say "GIT_STATUS: PASS ($count entries, all in $OUT/)"
  else
    say "GIT_STATUS: FAIL (changes outside $OUT/: $outside)"
  fi
}

run_all() {
  local start_all
  start_all=$(date +%s)

  # 1. Checks.
  checks
  local strict=build/cuda-strict/tests/gpu prod=build/cuda/tests/gpu
  local wmma_strict="$strict/test_sb_wmma" wmma_prod="$prod/test_sb_wmma"
  mkdir -p "$LOGDIR" "$OUT" || stop "cannot create $LOGDIR or $OUT"
  find "$LOGDIR" -maxdepth 1 -type f -delete || stop "cannot clear logs"
  rm -f -- "$OUT/build_summary.txt" "$OUT"/test_sb_*.txt "$OUT"/sanitizer_*.txt \
    "$OUT/power.txt" "$OUT/summary.txt" || stop "cannot clear previous outputs"
  OUT_READY=1
  power_check
  cp -- "$LOGDIR/power.log" "$OUT/power.txt" || stop "cannot write $OUT/power.txt"
  header
  say "MODES: PASS"
  say "POWER: PASS (Current Power Limit $POWER_W W, at least $MIN_POWER_W W)"

  # 2. Builds from scratch.
  printf 'toolchain cmake=%s ninja=%s gcc=%s nvcc=%s toolkit_root=%s\n' \
    "$(cmake --version | sed -n 's/^cmake version //p')" "$(ninja --version)" \
    "$(g++ -dumpfullversion)" "$NVCC_BUILD" "$TOOLKIT_ROOT" >"$OUT/build_summary.txt"
  local i builds_ok=1
  for i in "${!PRESETS[@]}"; do
    build_preset "${PRESETS[$i]}" "${EXPECTED_TESTS[$i]}"
    if [ "$BUILD_VERDICT" != PASS ]; then
      if grep -Eq '^(T3|T7) G3B .*: FAIL' "$LOGDIR/${PRESETS[$i]}_ctest.log" 2>/dev/null; then
        stop "WMMA T3/T7 failed in ${PRESETS[$i]}; Simone's decision is required"
      fi
      builds_ok=0
    fi
  done
  # 3. Standalone tests. The full WMMA test covers both products.
  local tests_ok=1 gpu_parts="H T3 T7 INV G1_H G1_T3 G1_T7 G1_INV G2_H G2_T3 G2_T7 G2_INV"
  solver_test test_sb_wmma SB_WMMA cuda-strict "$wmma_strict" "H T3 T7 EQ INV"
  [ "$TEST_VERDICT" = PASS ] || tests_ok=0
  solver_test test_sb_wmma SB_WMMA cuda "$wmma_prod" "H T3 T7 EQ INV"
  [ "$TEST_VERDICT" = PASS ] || tests_ok=0
  solver_test test_sb_gpu SB_GPU cuda-strict "$strict/test_sb_gpu" "$gpu_parts"
  [ "$TEST_VERDICT" = PASS ] || tests_ok=0
  solver_test test_sb_tile SB_TILE cuda-strict "$strict/test_sb_tile" "H T3 T7 EQ INV"
  [ "$TEST_VERDICT" = PASS ] || tests_ok=0

  # 4. WMMA uses classic CUDA. Only attached, clean sanitizer runs pass.
  local sanitizers_ok=1 preset binary k race_deadline
  for preset in cuda-strict cuda; do
    binary="build/$preset/tests/gpu/test_sb_wmma"
    sanitize "memcheck_$preset" 'SB_WMMA_VERDICT: PASS' --tool memcheck --error-exitcode 1 \
      --report-api-errors no "$binary"
    [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || sanitizers_ok=0
  done
  # Check the mangled entry names in the device image first: a typo could give zero hazards
  # even if no selected launch was instrumented. Both specializations must match each filter.
  local symbols="$LOGDIR/wmma_symbols.log" flag
  "$TOOLKIT_ROOT/bin/cuobjdump" --dump-elf-symbols "$wmma_strict" >"$symbols" 2>&1 ||
    stop "could not read device symbols from $wmma_strict" "$symbols"
  for k in 0 1 2 3 4; do
    for flag in 0 1; do
      grep -Fq "wmma_kernelILi${k}ELb${flag}EE" "$symbols" ||
        stop "missing device kernel for config=$k fused=$flag" "$symbols"
    done
  done
  race_deadline=$((SECONDS + 600))
  for k in 0 1 2 3 4; do
    sanitize "racecheck_$k" 'SB_WMMA_VERDICT: PASS' --tool racecheck --error-exitcode 1 \
      --kernel-name "kns=wmma_kernelILi${k}E" --launch-count 2 "$wmma_strict" --race-config "$k"
    [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || sanitizers_ok=0
  done

  # 5. Summary.
  git_status_line
  local verdict=FAIL
  if [ "$builds_ok" -eq 1 ] && [ "$tests_ok" -eq 1 ] && [ "$sanitizers_ok" -eq 1 ] &&
    [ "$GIT_OK" -eq 1 ]; then
    verdict=PASS
  fi
  say "F14R1_VERDICT: $verdict (total $(($(date +%s) - start_all)) s; full logs: $LOGDIR/)"
  emit_summary
  [ "$verdict" = PASS ]
}

trap 'exit 130' INT TERM

if [ "$#" -ne 0 ]; then
  echo "usage: bash scripts/laptop/f14r1.sh   (no arguments)" >&2
  exit 2
fi
run_all
