#!/usr/bin/env bash
# F13-R1 on the laptop: G3, dSB on the GPU with CUDA Tile C++ (phase 13, part 1 of 2: the fused
# step and the Tile product alone), checked on the real GPU, with the regression of G1, G2 and G4.
# Run from WSL, in the root of the repository, branch fase-13 with the commit of F13-R1:
#
#   bash scripts/laptop/f13r1.sh
#       1. checks: branch fase-13, a clean tree (changes only in results/f13/r1/, the outputs of an
#       earlier run), no tracked file other than *.sh with mode 100755 (MODES), the toolkit of the
#       project (CMakeUserPresets.json, nvcc V13.4.92) with its compute-sanitizer, the
#       prerequisites, the .venv and K2000, a GPU of compute capability 8.9 and the power limit
#       (D8: the first "Current Power Limit" of nvidia-smi.exe -q -d POWER of Windows, at least
#       55 W; the line POWER of the summary); 2. build from scratch (rm -rf build/<preset>) and
#       ctest of cpu-strict, cpu, cuda-strict and cuda (37, 37, 52, 52 tests, none skipped, no
#       warning); 3. test_sb_tile alone in cuda-strict (H, T3, T7, EQ, INV) and in cuda (H, T3, EQ,
#       INV and the INFO lines of G3 against G2), test_sb_gpu and test_sb_bits alone in both (the
#       regression of the engine); 4. the compute-sanitizer of the toolkit with --error-exitcode 1:
#       memcheck --report-api-errors no of test_sb_tile in cuda-strict and in cuda and of
#       test_sb_gpu in cuda-strict, racecheck of test_sb_tile in cuda-strict filtered to the kernels
#       of the project (--kernel-name kns=4sbmc3gpu6detail; never without the filter); 5. the
#       summary. No measurement.
#
# Outputs in results/f13/r1/ (build_summary.txt, test_sb_tile_<preset>.txt,
# test_sb_gpu_<preset>.txt, test_sb_bits_<preset>.txt, sanitizer_<case>.txt, power.txt,
# summary.txt; those of an earlier run are removed first), full logs in ~/sbmc_logs/f13r1/, written
# while the steps run. Progress goes to stderr; stdout gets only the summary of about 22 lines (save
# it with tee), the same as results/f13/r1/summary.txt: MODES, POWER, BUILD x4, TEST_SB_TILE x2
# with the counts of its parts, INFO_G3_G2_cuda (the cases of T3 where G3 equals G2 bit for bit in
# the production preset), TEST_SB_GPU x2 (with INFO G1_G2_cuda), TEST_SB_BITS x2, TILE_CHOSEN x2
# (the tile shapes chosen in prep, from the INFO G3 CHOSEN lines), SANITIZER x4, GIT_STATUS,
# F13R1_VERDICT. With a failure the summary starts with its ": FAIL" lines, then the other error
# lines, then the rest. A sanitizer case is ATTACHED_CLEAN (exit 0, no error or hazard, the expected
# verdict of the test), NOT_ATTACHED (no debugger interface), TILE_UNSUPPORTED (clean, but the tool
# says that it does not support the CUDA Tile kernels: a state of its own, with the message of the
# tool, not a PASS) or ERRORS. F13R1_VERDICT is PASS when the four builds and the six test runs
# pass, the four sanitizer cases are ATTACHED_CLEAN or TILE_UNSUPPORTED (F13-C1, criterion 4), and
# git status shows changes only in results/f13/r1/.
# A problem that makes the rest meaningless stops the script with "STOP: <reason>". Exit status: 0
# with F13R1_VERDICT PASS, 1 otherwise, 2 for a wrong command line (any argument), 130 when
# interrupted.
#
# Only for the test of the script in the sandbox (never on the laptop): F13R1_PRESETS and
# F13R1_EXPECTED_TESTS (empty: no build), F13R1_SANITIZER, F13R1_POWER_SMI (the nvidia-smi.exe of
# the power limit), F13R1_TILE_STRICT and F13R1_TILE (paths of test_sb_tile of cuda-strict and
# cuda), F13R1_GPU_STRICT and F13R1_GPU (test_sb_gpu), F13R1_BITS_STRICT and F13R1_BITS
# (test_sb_bits).
set -u
export LC_ALL=C

OUT=results/f13/r1
LOGDIR="$HOME/sbmc_logs/f13r1"
read -r -a PRESETS <<<"${F13R1_PRESETS-cpu-strict cpu cuda-strict cuda}"
read -r -a EXPECTED_TESTS <<<"${F13R1_EXPECTED_TESTS-37 37 52 52}"
NVCC_BUILD=V13.4.92
POWER_SMI="${F13R1_POWER_SMI:-/mnt/c/Windows/system32/nvidia-smi.exe}"
MIN_POWER_W=55
G3_G2_CASES=14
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
  say "F13R1_VERDICT: FAIL (stopped; full logs: $LOGDIR/)"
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
  say "F13R1 $(date -u +%Y-%m-%dT%H:%M:%SZ) branch=$BRANCH commit=$commit cpu=\"$cpu\"" \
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
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f scripts/laptop/f13r1.sh ]; } ||
    stop "not in the root of the repository (F13-R1 applied?)"
  BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)
  [ "$BRANCH" = fase-13 ] || stop "branch ${BRANCH:-unknown}: the procedure runs on fase-13"
  local outside
  outside=$(git status --porcelain --no-renames --untracked-files=all | grep -v -E "^.. $OUT/" |
    cut -c4- | head -n 3 | paste -sd ' ' -)
  [ -z "$outside" ] || stop "the tree is not clean, commit F13-R1 first: $outside"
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
  SANITIZER="${F13R1_SANITIZER:-$TOOLKIT_ROOT/bin/compute-sanitizer}"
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
  [ "${#PRESETS[@]}" -eq "${#EXPECTED_TESTS[@]}" ] ||
    stop "F13R1_PRESETS and F13R1_EXPECTED_TESTS have different lengths"
  GPU_CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 |
    tr -d ' \r')
  [ "$GPU_CC" = 8.9 ] ||
    stop "GPU 0 has compute capability '${GPU_CC:-unknown}': G3 needs 8.9 (RTX 4050 Laptop)"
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

# 3. run_tile_test PRESET BINARY STRICT: test_sb_tile alone; one TEST_SB_TILE line with the counts
# of its parts (and, in the production preset, the INFO_G3_G2 line); sets TEST_VERDICT. PASS: exit
# 0, SB_TILE_VERDICT: PASS, every check of H, T3, EQ and INV passed and at least one in each; T7
# likewise in cuda-strict and 0/0 in cuda, where the 14 INFO G3 G2_EQUAL lines must be there.
run_tile_test() {
  local preset="$1" binary="$2" strict="$3" file="$OUT/test_sb_tile_$1.txt" line part
  local counts detail="" verdict=FAIL equal compared
  progress "test_sb_tile of $preset"
  RUN_STATUS=-
  if ! run_binary test_sb_tile "$preset" "$binary"; then
    TEST_VERDICT=FAIL
    say "TEST_SB_TILE_$preset: FAIL ($binary missing)"
    return
  fi
  line=$(grep -m 1 '^SB_TILE_SUMMARY: ' "$file")
  if [ "$RUN_STATUS" -eq 0 ] && grep -q '^SB_TILE_VERDICT: PASS$' "$file"; then
    verdict=PASS
  fi
  for part in H T3 T7 EQ INV; do
    counts=$(printf '%s' "$line" | grep -o " ${part}=[0-9]*/[0-9]*" | cut -d= -f2)
    if [ "$part" = T7 ] && [ "$strict" != 1 ]; then
      [ "$counts" = 0/0 ] || verdict=FAIL
      detail="$detail, T7 only in the strict presets"
    else
      all_passed "$counts" || verdict=FAIL
      detail="$detail, $part ${counts:--}"
    fi
  done
  if [ "$strict" != 1 ]; then
    equal=$(grep -c '^INFO G3 G2_EQUAL [^ ]*: EQUAL$' "$file")
    compared=$(grep -Ec '^INFO G3 G2_EQUAL [^ ]*: (EQUAL|DIFFERENT)' "$file")
    [ "$compared" -eq "$G3_G2_CASES" ] || verdict=FAIL
    say "INFO_G3_G2_$preset: $equal/$compared EQUAL (G3 against G2 bit for bit, production" \
      "preset, informative)"
  fi
  TEST_VERDICT=$verdict
  say "TEST_SB_TILE_$preset: $verdict (${detail#, }; exit $RUN_STATUS)"
  [ "$verdict" = PASS ] || say_failures "$file"
}

# run_gpu_test PRESET BINARY STRICT: test_sb_gpu alone (G1 and G2 unchanged, as in F12): one
# TEST_SB_GPU line with the counts of its parts; sets TEST_VERDICT.
run_gpu_test() {
  local preset="$1" binary="$2" strict="$3" file="$OUT/test_sb_gpu_$1.txt" line
  local h t3 t7 inv verdict=FAIL
  progress "test_sb_gpu of $preset"
  RUN_STATUS=-
  if ! run_binary test_sb_gpu "$preset" "$binary"; then
    TEST_VERDICT=FAIL
    say "TEST_SB_GPU_$preset: FAIL ($binary missing)"
    return
  fi
  line=$(grep -m 1 '^SB_GPU_SUMMARY: ' "$file")
  h=$(printf '%s' "$line" | grep -o ' H=[0-9]*/[0-9]*' | cut -d= -f2)
  t3=$(printf '%s' "$line" | grep -o ' T3=[0-9]*/[0-9]*' | cut -d= -f2)
  t7=$(printf '%s' "$line" | grep -o ' T7=[0-9]*/[0-9]*' | cut -d= -f2)
  inv=$(printf '%s' "$line" | grep -o ' INV=[0-9]*/[0-9]*' | cut -d= -f2)
  if [ "$RUN_STATUS" -eq 0 ] && grep -q '^SB_GPU_VERDICT: PASS$' "$file" && all_passed "$h" &&
    all_passed "$t3" && all_passed "$inv" && { [ "$strict" != 1 ] || all_passed "$t7"; }; then
    verdict=PASS
  fi
  local v part counts detail="" equal compared
  for v in G1 G2; do
    for part in H T3 T7 INV; do
      counts=$(printf '%s' "$line" | grep -o " ${v}_${part}=[0-9]*/[0-9]*" | cut -d= -f2)
      detail="$detail ${v}_${part}=${counts:--}"
      if [ "$part" = T7 ] && [ "$strict" != 1 ]; then
        [ "$counts" = 0/0 ] || verdict=FAIL
      else
        all_passed "$counts" || verdict=FAIL
      fi
    done
  done
  if [ "$strict" != 1 ]; then
    equal=$(grep -c '^INFO G1_G2_.*: EQUAL$' "$file")
    compared=$(grep -Ec '^INFO G1_G2_.*: (EQUAL|DIFFERENT)$' "$file")
    [ "$compared" -eq 12 ] || verdict=FAIL
    say "INFO G1_G2_$preset: $equal/$compared EQUAL"
  fi
  TEST_VERDICT=$verdict
  local t7_text="T7 ${t7:--}"
  if [ "$strict" != 1 ]; then
    t7_text="T7 only in the strict presets"
  fi
  say "TEST_SB_GPU_$preset: $verdict (H ${h:--}, T3 ${t3:--}, $t7_text, INV ${inv:--};" \
    "exit $RUN_STATUS;$detail)"
  [ "$verdict" = PASS ] || say_failures "$file"
}

# run_bits_test PRESET BINARY STRICT: test_sb_bits alone (G4 unchanged, as in F12); one
# TEST_SB_BITS line with the counts of its parts; sets TEST_VERDICT.
run_bits_test() {
  local preset="$1" binary="$2" strict="$3" file="$OUT/test_sb_bits_$1.txt" line part
  local counts detail="" verdict=FAIL
  progress "test_sb_bits of $preset"
  RUN_STATUS=-
  if ! run_binary test_sb_bits "$preset" "$binary"; then
    TEST_VERDICT=FAIL
    say "TEST_SB_BITS_$preset: FAIL ($binary missing)"
    return
  fi
  line=$(grep -m 1 '^SB_BITS_SUMMARY: ' "$file")
  if [ "$RUN_STATUS" -eq 0 ] && grep -q '^SB_BITS_VERDICT: PASS$' "$file"; then
    verdict=PASS
  fi
  for part in H T4 T7 EQ INV; do
    counts=$(printf '%s' "$line" | grep -o " ${part}=[0-9]*/[0-9]*" | cut -d= -f2)
    if [ "$part" = T7 ] && [ "$strict" != 1 ]; then
      [ "$counts" = 0/0 ] || verdict=FAIL
      detail="$detail, T7 only in the strict presets"
    else
      all_passed "$counts" || verdict=FAIL
      detail="$detail, $part ${counts:--}"
    fi
  done
  TEST_VERDICT=$verdict
  say "TEST_SB_BITS_$preset: $verdict (${detail#, }; exit $RUN_STATUS)"
  [ "$verdict" = PASS ] || say_failures "$file"
}

# TILE_CHOSEN line of PRESET: the shapes chosen by measurement, from the lines
# "INFO G3 CHOSEN <case> R=<R> product=<p> config=<name> ...", grouped by case and product.
tile_chosen() {
  local preset="$1" file="$OUT/test_sb_tile_$1.txt" text
  text=$(awk '$1 == "INFO" && $2 == "G3" && $3 == "CHOSEN" {
      config = $7; sub(/^config=/, "", config); product = $6; sub(/^product=/, "", product)
      key = $4 " " product
      if (!(key in seen)) { seen[key] = 1; order[++n] = key }
      list[key] = list[key] " " $5 "=" config
    }
    END {
      for (k = 1; k <= n; ++k) printf "%s%s:%s", (k > 1 ? "; " : ""), order[k], list[order[k]]
    }' \
    "$file" 2>/dev/null)
  say "TILE_CHOSEN_$preset: ${text:-none}"
}

# 4. sanitize CASE EXPECTED_APP COMMAND...: compute-sanitizer COMMAND (tool options first).
# Sets SANITIZER_VERDICT and reports the exit status, sanitizer summary and app verdict.
# ATTACHED_CLEAN: exit 0, zero errors (zero hazards for racecheck) and the expected app verdict.
# NOT_ATTACHED: the debugger interface is unavailable. TILE_UNSUPPORTED: as ATTACHED_CLEAN, but the
# tool reports that it does not support the CUDA Tile kernels (its message in the line). ERRORS:
# any other case (with the message of the tool about Tile, if any).
sanitize() {
  local name="$1" expected_app="$2" file="$OUT/sanitizer_$1.txt" status reason app summary clean
  local tile_message
  shift 2
  progress "compute-sanitizer $name"
  if [ ! -x "$SANITIZER" ]; then
    printf '%s missing\n' "$SANITIZER" >"$file"
    SANITIZER_VERDICT=ERRORS
    say "SANITIZER_$name: ERRORS (exit -; $SANITIZER missing; app -)"
    return
  fi
  printf '$ %s %s\n' "$SANITIZER" "$*" | tee "$file" "$LOGDIR/sanitizer_$name.log" >/dev/null
  timeout -k 10 "$SANITIZER_TIMEOUT_S" "$SANITIZER" "$@" 2>&1 |
    tee -a "$file" "$LOGDIR/sanitizer_$name.log" >&2
  status=${PIPESTATUS[0]}
  printf 'exit %d\n' "$status" | tee -a "$file" "$LOGDIR/sanitizer_$name.log" >/dev/null
  app=$(grep -m 1 -o -E 'SB_(GPU|BITS|TILE)_VERDICT: [A-Z]+' "$file" | cut -c1-70)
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
      summary="timeout after $SANITIZER_TIMEOUT_S s"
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
  local tile_strict="${F13R1_TILE_STRICT:-build/cuda-strict/tests/gpu/test_sb_tile}"
  local tile_prod="${F13R1_TILE:-build/cuda/tests/gpu/test_sb_tile}"
  local gpu_strict="${F13R1_GPU_STRICT:-build/cuda-strict/tests/gpu/test_sb_gpu}"
  local gpu_prod="${F13R1_GPU:-build/cuda/tests/gpu/test_sb_gpu}"
  local bits_strict="${F13R1_BITS_STRICT:-build/cuda-strict/tests/gpu/test_sb_bits}"
  local bits_prod="${F13R1_BITS:-build/cuda/tests/gpu/test_sb_bits}"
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
      builds_ok=0
    fi
  done
  local binary
  for binary in "$tile_strict" "$tile_prod" "$gpu_strict" "$gpu_prod" "$bits_strict" \
    "$bits_prod"; do
    [ -x "$binary" ] || stop "$binary missing: the build of cuda-strict or cuda failed"
  done

  # 3. test_sb_tile, test_sb_gpu and test_sb_bits alone.
  local tests_ok=1
  run_tile_test cuda-strict "$tile_strict" 1
  [ "$TEST_VERDICT" = PASS ] || tests_ok=0
  run_tile_test cuda "$tile_prod" 0
  [ "$TEST_VERDICT" = PASS ] || tests_ok=0
  run_gpu_test cuda-strict "$gpu_strict" 1
  [ "$TEST_VERDICT" = PASS ] || tests_ok=0
  run_gpu_test cuda "$gpu_prod" 0
  [ "$TEST_VERDICT" = PASS ] || tests_ok=0
  run_bits_test cuda-strict "$bits_strict" 1
  [ "$TEST_VERDICT" = PASS ] || tests_ok=0
  run_bits_test cuda "$bits_prod" 0
  [ "$TEST_VERDICT" = PASS ] || tests_ok=0
  tile_chosen cuda-strict
  tile_chosen cuda

  # 4. compute-sanitizer: ATTACHED_CLEAN, or TILE_UNSUPPORTED (clean, but the tool says that it
  # does not check the Tile kernels; the state of F13-C1 5.6.4).
  local sanitizers_ok=1
  sanitize memcheck_test_sb_tile_cuda-strict 'SB_TILE_VERDICT: PASS' \
    --tool memcheck --error-exitcode 1 --report-api-errors no "$tile_strict"
  [[ "$SANITIZER_VERDICT" =~ ^(ATTACHED_CLEAN|TILE_UNSUPPORTED)$ ]] || sanitizers_ok=0
  sanitize memcheck_test_sb_tile_cuda 'SB_TILE_VERDICT: PASS' \
    --tool memcheck --error-exitcode 1 --report-api-errors no "$tile_prod"
  [[ "$SANITIZER_VERDICT" =~ ^(ATTACHED_CLEAN|TILE_UNSUPPORTED)$ ]] || sanitizers_ok=0
  sanitize memcheck_test_sb_gpu_cuda-strict 'SB_GPU_VERDICT: PASS' \
    --tool memcheck --error-exitcode 1 --report-api-errors no "$gpu_strict"
  [[ "$SANITIZER_VERDICT" =~ ^(ATTACHED_CLEAN|TILE_UNSUPPORTED)$ ]] || sanitizers_ok=0
  sanitize racecheck_test_sb_tile_cuda-strict 'SB_TILE_VERDICT: PASS' \
    --tool racecheck --error-exitcode 1 --kernel-name kns=4sbmc3gpu6detail "$tile_strict"
  [[ "$SANITIZER_VERDICT" =~ ^(ATTACHED_CLEAN|TILE_UNSUPPORTED)$ ]] || sanitizers_ok=0

  # 5. Summary.
  git_status_line
  local verdict=FAIL
  if [ "$builds_ok" -eq 1 ] && [ "$tests_ok" -eq 1 ] && [ "$sanitizers_ok" -eq 1 ] &&
    [ "$GIT_OK" -eq 1 ]; then
    verdict=PASS
  fi
  say "F13R1_VERDICT: $verdict (total $(($(date +%s) - start_all)) s; full logs: $LOGDIR/)"
  emit_summary
  [ "$verdict" = PASS ]
}

trap 'exit 130' INT TERM

if [ "$#" -ne 0 ]; then
  echo "usage: bash scripts/laptop/f13r1.sh   (no arguments)" >&2
  exit 2
fi
run_all
