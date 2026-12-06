#!/usr/bin/env bash
# F12-R1 on the laptop: G4, dSB on the GPU with the bit product (phase 12, part 1 of 2), checked on
# the real GPU, with the regression of G1 and G2. Run from WSL, in the root of the repository,
# branch fase-12 with the commit of F12-R1:
#
#   bash scripts/laptop/f12r1.sh
#       1. checks: branch fase-12, a clean tree (changes only in results/f12/r1/, the outputs of an
#       earlier run), no tracked file other than *.sh with mode 100755 (MODES), the toolkit of the
#       project (CMakeUserPresets.json, nvcc V13.4.92) with its compute-sanitizer, the
#       prerequisites, the .venv and K2000; 2. build from scratch (rm -rf build/<preset>) and
#       ctest of cpu-strict, cpu, cuda-strict and cuda (36, 36, 50, 50 tests, none skipped, no
#       warning); 3. test_sb_bits alone in cuda-strict (H, T4, T7, EQ, INV) and in cuda (H, T4,
#       EQ, INV), test_sb_gpu alone in both (G1 and G2 unchanged); 4. the compute-sanitizer of the
#       toolkit with --error-exitcode 1: memcheck --report-api-errors no of test_sb_bits in
#       cuda-strict and in cuda and of test_sb_gpu in cuda-strict, racecheck of test_sb_bits in
#       cuda-strict filtered to the kernels of the project (--kernel-name kns=4sbmc3gpu6detail;
#       never without the filter); 5. the summary. No measurement.
#
# Outputs in results/f12/r1/ (build_summary.txt, test_sb_bits_<preset>.txt,
# test_sb_gpu_<preset>.txt, sanitizer_<case>.txt, summary.txt; those of an earlier run are removed
# first), full logs in ~/sbmc_logs/f12r1/, written while the steps run. Progress goes to stderr;
# stdout gets only the summary of about 20 lines (save it with tee), the same as
# results/f12/r1/summary.txt: MODES, BUILD x4, TEST_SB_BITS x2 with the counts of its parts,
# TEST_SB_GPU x2, BITS_CHOSEN x2 (the configurations chosen in prep, from the INFO G4 CHOSEN lines),
# SANITIZER x4, GIT_STATUS, F12R1_VERDICT. With a failure the summary starts with its ": FAIL"
# lines, then the other error lines, then the rest. F12R1_VERDICT is PASS when the four builds,
# the four test runs and the four sanitizer cases (ATTACHED_CLEAN) pass and git status shows
# changes only in results/f12/r1/. A problem that makes the rest meaningless stops the script with
# "STOP: <reason>". Exit status: 0 with F12R1_VERDICT PASS, 1 otherwise, 2 for a wrong command
# line (any argument), 130 when interrupted.
#
# Only for the test of the script in the sandbox (never on the laptop): F12R1_PRESETS and
# F12R1_EXPECTED_TESTS (empty: no build), F12R1_SANITIZER, F12R1_BITS_STRICT and F12R1_BITS (paths
# of test_sb_bits of cuda-strict and cuda), F12R1_GPU_STRICT and F12R1_GPU (test_sb_gpu).
set -u
export LC_ALL=C

OUT=results/f12/r1
LOGDIR="$HOME/sbmc_logs/f12r1"
read -r -a PRESETS <<<"${F12R1_PRESETS-cpu-strict cpu cuda-strict cuda}"
read -r -a EXPECTED_TESTS <<<"${F12R1_EXPECTED_TESTS-36 36 50 50}"
NVCC_BUILD=V13.4.92
SANITIZER_TIMEOUT_S=3600
TEST_TIMEOUT_S=1800
PY=.venv/bin/python

BRANCH=""
TOOLKIT_ROOT=""
SANITIZER=""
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
    elif [[ "$line" == *": ERRORS"* || "$line" == *": NOT_ATTACHED"* || "$line" == STOP:* ]]; then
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
  say "F12R1_VERDICT: FAIL (stopped; full logs: $LOGDIR/)"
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
  say "F12R1 $(date -u +%Y-%m-%dT%H:%M:%SZ) branch=$BRANCH commit=$commit cpu=\"$cpu\"" \
    "nproc=$(nproc) OMP=${omp:-none} gpu=\"${gpu:-unknown}\""
}

# 1. Checks.
checks() {
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f scripts/laptop/f12r1.sh ]; } ||
    stop "not in the root of the repository (F12-R1 applied?)"
  BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)
  [ "$BRANCH" = fase-12 ] || stop "branch ${BRANCH:-unknown}: the procedure runs on fase-12"
  local outside
  outside=$(git status --porcelain --no-renames --untracked-files=all | grep -v -E "^.. $OUT/" |
    cut -c4- | head -n 3 | paste -sd ' ' -)
  [ -z "$outside" ] || stop "the tree is not clean, commit F12-R1 first: $outside"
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
  SANITIZER="${F12R1_SANITIZER:-$TOOLKIT_ROOT/bin/compute-sanitizer}"
  [ -x "$SANITIZER" ] ||
    stop "compute-sanitizer missing in the toolkit ($SANITIZER): run scripts/setup_cuda_pypi.sh"
  local tool
  for tool in cmake ctest ninja g++ git timeout nvidia-smi; do
    command -v "$tool" >/dev/null 2>&1 || stop "missing prerequisite: $tool"
  done
  if ! "$PY" -I -c 'import numpy, matplotlib' >/dev/null 2>&1; then
    stop "NumPy or matplotlib missing in .venv: run scripts/setup_python.sh"
  fi
  [ -f data/raw/k2000/WK2000_1.rud ] ||
    stop "data/raw/k2000/WK2000_1.rud missing: run scripts/fetch_data.sh --k2000"
  [ "${#PRESETS[@]}" -eq "${#EXPECTED_TESTS[@]}" ] ||
    stop "F12R1_PRESETS and F12R1_EXPECTED_TESTS have different lengths"
}

# 2. build_preset PRESET EXPECTED: build from scratch and ctest, as in f08r3.sh; one BUILD line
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

# 3. run_gpu_test PRESET BINARY STRICT: test_sb_gpu alone (the regression of G1 and G2, as in F11):
# one TEST_SB_GPU line with the counts of its parts; sets TEST_VERDICT. PASS: exit 0,
# SB_GPU_VERDICT: PASS, every check of H, T3 and INV (and T7 when STRICT is 1) passed and at least
# one check in each of them.
run_gpu_test() {
  local preset="$1" binary="$2" strict="$3" file="$OUT/test_sb_gpu_$1.txt" status line
  local h t3 t7 inv verdict=FAIL
  progress "test_sb_gpu of $preset"
  if [ ! -x "$binary" ]; then
    printf '%s missing\n' "$binary" >"$file"
    TEST_VERDICT=FAIL
    say "TEST_SB_GPU_$preset: FAIL ($binary missing)"
    return
  fi
  timeout -k 10 "$TEST_TIMEOUT_S" "$binary" 2>&1 | tee "$file" "$LOGDIR/test_sb_gpu_$preset.log" >&2
  status=${PIPESTATUS[0]}
  line=$(grep -m 1 '^SB_GPU_SUMMARY: ' "$file")
  h=$(printf '%s' "$line" | grep -o ' H=[0-9]*/[0-9]*' | cut -d= -f2)
  t3=$(printf '%s' "$line" | grep -o ' T3=[0-9]*/[0-9]*' | cut -d= -f2)
  t7=$(printf '%s' "$line" | grep -o ' T7=[0-9]*/[0-9]*' | cut -d= -f2)
  inv=$(printf '%s' "$line" | grep -o ' INV=[0-9]*/[0-9]*' | cut -d= -f2)
  if [ "$status" -eq 0 ] && grep -q '^SB_GPU_VERDICT: PASS$' "$file" && all_passed "$h" &&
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
    "exit $status;$detail)"
  if [ "$verdict" != PASS ]; then
    say "  see: $file"
    while IFS= read -r line; do
      say "  | $line"
    done < <(grep -m 3 ': FAIL' "$file" | cut -c1-150)
  fi
}

# 4. sanitize CASE EXPECTED_APP COMMAND...: compute-sanitizer COMMAND (tool options first).
# Sets SANITIZER_VERDICT and reports the exit status, sanitizer summary and app verdict.
# ATTACHED_CLEAN: exit 0, zero errors (zero hazards for racecheck) and the expected app verdict.
# NOT_ATTACHED: the debugger interface is unavailable; ERRORS: any other case.
sanitize() {
  local name="$1" expected_app="$2" file="$OUT/sanitizer_$1.txt" status reason app summary clean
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
  app=$(grep -m 1 -o -E 'SB_(GPU|BITS)_VERDICT: [A-Z]+' "$file" | cut -c1-70)
  app=${app:-none}
  summary=$(grep -E 'ERROR SUMMARY: [0-9]+ error|RACECHECK SUMMARY: [0-9]+ hazard' "$file" |
    tail -n 1 | sed 's/^=* *//' | cut -c1-80)
  clean='ERROR SUMMARY: 0 errors'
  if [[ "$name" == racecheck* ]]; then
    clean='RACECHECK SUMMARY: 0 hazards'
  fi
  reason=$(grep -m 1 -o -E 'Failed to initialize WDDM debugger interface|Device not supported' \
    "$file")
  if [ -n "$reason" ]; then
    SANITIZER_VERDICT=NOT_ATTACHED
    say "SANITIZER_$name: NOT_ATTACHED (exit $status; $reason; app $app)"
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
  fi
}

# 3. run_bits_test PRESET BINARY STRICT: test_sb_bits alone; one TEST_SB_BITS line with the counts
# of its parts; sets TEST_VERDICT. PASS: exit 0, SB_BITS_VERDICT: PASS, every check of H, T4, EQ and
# INV passed and at least one in each; T7 likewise in cuda-strict and 0/0 in cuda.
run_bits_test() {
  local preset="$1" binary="$2" strict="$3" file="$OUT/test_sb_bits_$1.txt" status line part
  local counts detail="" verdict=FAIL
  progress "test_sb_bits of $preset"
  if [ ! -x "$binary" ]; then
    printf '%s missing\n' "$binary" >"$file"
    TEST_VERDICT=FAIL
    say "TEST_SB_BITS_$preset: FAIL ($binary missing)"
    return
  fi
  timeout -k 10 "$TEST_TIMEOUT_S" "$binary" 2>&1 |
    tee "$file" "$LOGDIR/test_sb_bits_$preset.log" >&2
  status=${PIPESTATUS[0]}
  line=$(grep -m 1 '^SB_BITS_SUMMARY: ' "$file")
  if [ "$status" -eq 0 ] && grep -q '^SB_BITS_VERDICT: PASS$' "$file"; then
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
  say "TEST_SB_BITS_$preset: $verdict (${detail#, }; exit $status)"
  if [ "$verdict" != PASS ]; then
    say "  see: $file"
    while IFS= read -r line; do
      say "  | $line"
    done < <(grep -m 3 ': FAIL' "$file" | cut -c1-150)
  fi
}

# BITS_CHOSEN line of PRESET: the configurations chosen by measurement, from the lines
# "INFO G4 CHOSEN <case> R=<R> product=<p> config=<name> ...", grouped by case.
bits_chosen() {
  local preset="$1" file="$OUT/test_sb_bits_$1.txt" text
  text=$(awk '$1 == "INFO" && $2 == "G4" && $3 == "CHOSEN" {
      config = $7; sub(/^config=/, "", config); product = $6; sub(/^product=/, "", product)
      key = $4 " " product
      if (!(key in seen)) { seen[key] = 1; order[++n] = key }
      list[key] = list[key] " " $5 "=" config
    }
    END {
      for (k = 1; k <= n; ++k) printf "%s%s:%s", (k > 1 ? "; " : ""), order[k], list[order[k]]
    }' \
    "$file" 2>/dev/null)
  say "BITS_CHOSEN_$preset: ${text:-none}"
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
  local bits_strict="${F12R1_BITS_STRICT:-build/cuda-strict/tests/gpu/test_sb_bits}"
  local bits_prod="${F12R1_BITS:-build/cuda/tests/gpu/test_sb_bits}"
  local gpu_strict="${F12R1_GPU_STRICT:-build/cuda-strict/tests/gpu/test_sb_gpu}"
  local gpu_prod="${F12R1_GPU:-build/cuda/tests/gpu/test_sb_gpu}"
  mkdir -p "$LOGDIR" "$OUT" || stop "cannot create $LOGDIR or $OUT"
  find "$LOGDIR" -maxdepth 1 -type f -delete || stop "cannot clear logs"
  rm -f -- "$OUT/build_summary.txt" "$OUT"/test_sb_bits_*.txt "$OUT"/test_sb_gpu_*.txt \
    "$OUT"/sanitizer_*.txt "$OUT/summary.txt" || stop "cannot clear previous outputs"
  OUT_READY=1
  header
  say "MODES: PASS"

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
  for binary in "$bits_strict" "$bits_prod" "$gpu_strict" "$gpu_prod"; do
    [ -x "$binary" ] || stop "$binary missing: the build of cuda-strict or cuda failed"
  done

  # 3. test_sb_bits and test_sb_gpu alone.
  local tests_ok=1
  run_bits_test cuda-strict "$bits_strict" 1
  [ "$TEST_VERDICT" = PASS ] || tests_ok=0
  run_bits_test cuda "$bits_prod" 0
  [ "$TEST_VERDICT" = PASS ] || tests_ok=0
  run_gpu_test cuda-strict "$gpu_strict" 1
  [ "$TEST_VERDICT" = PASS ] || tests_ok=0
  run_gpu_test cuda "$gpu_prod" 0
  [ "$TEST_VERDICT" = PASS ] || tests_ok=0
  bits_chosen cuda-strict
  bits_chosen cuda

  # 4. compute-sanitizer.
  local sanitizers_ok=1
  sanitize memcheck_test_sb_bits_cuda-strict 'SB_BITS_VERDICT: PASS' \
    --tool memcheck --error-exitcode 1 --report-api-errors no "$bits_strict"
  [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || sanitizers_ok=0
  sanitize memcheck_test_sb_bits_cuda 'SB_BITS_VERDICT: PASS' \
    --tool memcheck --error-exitcode 1 --report-api-errors no "$bits_prod"
  [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || sanitizers_ok=0
  sanitize memcheck_test_sb_gpu_cuda-strict 'SB_GPU_VERDICT: PASS' \
    --tool memcheck --error-exitcode 1 --report-api-errors no "$gpu_strict"
  [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || sanitizers_ok=0
  sanitize racecheck_test_sb_bits_cuda-strict 'SB_BITS_VERDICT: PASS' \
    --tool racecheck --error-exitcode 1 --kernel-name kns=4sbmc3gpu6detail "$bits_strict"
  [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || sanitizers_ok=0

  # 5. Summary.
  git_status_line
  local verdict=FAIL
  if [ "$builds_ok" -eq 1 ] && [ "$tests_ok" -eq 1 ] && [ "$sanitizers_ok" -eq 1 ] &&
    [ "$GIT_OK" -eq 1 ]; then
    verdict=PASS
  fi
  say "F12R1_VERDICT: $verdict (total $(($(date +%s) - start_all)) s; full logs: $LOGDIR/)"
  emit_summary
  [ "$verdict" = PASS ]
}

trap 'exit 130' INT TERM

if [ "$#" -ne 0 ]; then
  echo "usage: bash scripts/laptop/f12r1.sh   (no arguments)" >&2
  exit 2
fi
run_all
