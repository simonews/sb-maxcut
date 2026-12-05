#!/usr/bin/env bash
# F11-R1, updated in F11-R2: validate device/host checks, measure check cost and power,
# probe clocks and NCU, and run E2 pilots. Run in WSL from the committed fase-11 branch:
#   bash scripts/laptop/f11r1.sh "AC power; Windows power mode: Best performance; ..."
#   bash scripts/laptop/f11r1.sh --power-only "another profile"
# Full logs in ~/sbmc_logs/f11r2; summary on stdout and in results/f11/r2/summary.txt.
# Power-only preserves the previous full run. Exit 0 PASS, 1 FAIL/STOP, 2 usage, 130 interrupt.
# F11R1_* overrides are for sandbox fake-tool tests only, never for laptop measurements.
set -u
export LC_ALL=C

OUT=results/f11/r2
LOGDIR="$HOME/sbmc_logs/f11r2"
read -r -a PRESETS <<<"${F11R1_PRESETS-cpu-strict cpu cuda-strict cuda}"
read -r -a EXPECTED_TESTS <<<"${F11R1_EXPECTED_TESTS-36 36 49 49}"
NVCC_BUILD=V13.4.92
SANITIZER_TIMEOUT_S=3600
TEST_TIMEOUT_S=1800
PY=.venv/bin/python
RUN_STRICT="${F11R1_RUN_STRICT:-build/cuda-strict/apps/sbmc_run}"

BRANCH=""
TOOLKIT_ROOT=""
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
    printf '%s\n' "${SUMMARY[@]}" >"$OUT/$SUMMARY_FILE"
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
  if [ "${POWER_ONLY:-0}" -eq 1 ]; then
    say "F11R1_POWER_VERDICT: FAIL (stopped; full logs: $LOGDIR/)"
  else
    say "F11R1_VERDICT: FAIL (stopped; full logs: $LOGDIR/)"
  fi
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
  say "F11R1 $(date -u +%Y-%m-%dT%H:%M:%SZ) branch=$BRANCH commit=$commit cpu=\"$cpu\"" \
    "nproc=$(nproc) OMP=${omp:-none} gpu=\"${gpu:-unknown}\" NOTES=$NOTES"
}

# 1. Checks.
checks() {
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f scripts/laptop/f11r1.sh ]; } ||
    stop "not in the root of the repository (F11-R2 applied?)"
  BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)
  [ "$BRANCH" = fase-11 ] || stop "branch ${BRANCH:-unknown}: the procedure runs on fase-11"
  local outside
  outside=$(git status --porcelain --no-renames --untracked-files=all | grep -v -E "^.. $OUT/" |
    cut -c4- | head -n 3 | paste -sd ' ' -)
  [ -z "$outside" ] || stop "the tree is not clean, commit F11-R2 first: $outside"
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
  SANITIZER="${F11R1_SANITIZER:-$TOOLKIT_ROOT/bin/compute-sanitizer}"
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
  for tool in G23 G58 G60 G77; do
    [ -f "data/raw/gset/$tool" ] || stop "data/raw/gset/$tool missing"
  done
  [ "${#PRESETS[@]}" -eq "${#EXPECTED_TESTS[@]}" ] ||
    stop "F11R1_PRESETS and F11R1_EXPECTED_TESTS have different lengths"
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

# 3. run_test PRESET BINARY STRICT: test_sb_gpu alone; one TEST_SB_GPU line with the counts of
# its parts; sets TEST_VERDICT. PASS: exit 0, SB_GPU_VERDICT: PASS, every check of H, T3 and INV
# (and T7 when STRICT is 1) passed and at least one check in each of them.
run_test() {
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
# Pass 'none' for sbmc_run, which reports success through its exit status.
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
  app=$(grep -m 1 -o -E 'SB_GPU_VERDICT: [A-Z]+' "$file" | cut -c1-70)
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
  local test_strict="${F11R1_TEST_STRICT:-build/cuda-strict/tests/gpu/test_sb_gpu}"
  local test_prod="${F11R1_TEST:-build/cuda/tests/gpu/test_sb_gpu}"
  mkdir -p "$LOGDIR" "$OUT" || stop "cannot create $LOGDIR or $OUT"
  find "$LOGDIR" -maxdepth 1 -type f -delete || stop "cannot clear logs"
  rm -f -- "$OUT/build_summary.txt" "$OUT"/test_sb_gpu_*.txt "$OUT"/sanitizer_*.txt \
    "$OUT/summary.txt" "$OUT"/equal_*.csv "$OUT"/check_equal_*.csv \
    "$OUT"/check.csv "$OUT"/power.csv "$OUT"/pilot.csv "$OUT"/pilot_*_replicas.csv \
    "$OUT"/power_extra.csv "$OUT"/summary_power.txt \
    "$OUT"/algorithms.txt "$OUT"/clocks.txt || stop "cannot clear previous outputs"
  rm -rf -- "$OUT/ncu" || stop "cannot clear previous NCU outputs"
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
  if [ ! -x "$test_strict" ] || [ ! -x "$test_prod" ]; then
    stop "test_sb_gpu missing ($test_strict, $test_prod): the build of cuda-strict or cuda failed"
  fi

  # 3. test_sb_gpu alone.
  local tests_ok=1
  run_test cuda-strict "$test_strict" 1
  [ "$TEST_VERDICT" = PASS ] || tests_ok=0
  run_test cuda "$test_prod" 0
  [ "$TEST_VERDICT" = PASS ] || tests_ok=0

  # 4. compute-sanitizer.
  local sanitizers_ok=1
  sanitize memcheck_test_sb_gpu_cuda-strict 'SB_GPU_VERDICT: PASS' \
    --tool memcheck --error-exitcode 1 --report-api-errors no "$test_strict"
  [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || sanitizers_ok=0
  sanitize memcheck_test_sb_gpu_cuda 'SB_GPU_VERDICT: PASS' \
    --tool memcheck --error-exitcode 1 --report-api-errors no "$test_prod"
  [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || sanitizers_ok=0
  sanitize racecheck_test_sb_gpu_cuda-strict 'SB_GPU_VERDICT: PASS' \
    --tool racecheck --error-exitcode 1 --kernel-name kns=4sbmc3gpu6detail "$test_strict"
  [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || sanitizers_ok=0
  sanitize memcheck_sbmc_run_g2_n1031 none \
    --tool memcheck --error-exitcode 1 --report-api-errors no "$RUN_STRICT" \
    --dense 1031 --instance-seed 3 --algo dsb --variant g2 --replicas 1024 --steps 2 \
    --dt 1.25 --c0 auto --lt-candidates 8 --reps 1 --warmup 0 --target none \
    --no-telemetry --seed 1
  [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || sanitizers_ok=0
  sanitize memcheck_sbmc_run_g2_n2000 none \
    --tool memcheck --error-exitcode 1 --report-api-errors no "$RUN_STRICT" \
    --dense 2000 --instance-seed 1 --algo dsb --variant g2 --replicas 1024 --steps 2 \
    --dt 1.25 --c0 auto --lt-candidates 8 --reps 1 --warmup 0 --target none \
    --no-telemetry --seed 1
  [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || sanitizers_ok=0

  # Do not benchmark a build that has failed correctness validation.
  [ "$builds_ok" -eq 1 ] && [ "$tests_ok" -eq 1 ] && [ "$sanitizers_ok" -eq 1 ] ||
    stop "build, GPU test or sanitizer failed"
  local ok=1
  equal G1 data/gset/G1 200 --dt auto --dt-factor 0.5 --c0 lambda || ok=0
  equal K2000 data/raw/k2000/WK2000_1.rud 50 --dt auto --c0 lambda || ok=0
  check_equal || ok=0
  check_cost || ok=0
  power power.csv || ok=0
  probe_clocks
  probe_ncu
  pilot || ok=0
  git_status_line
  local verdict=FAIL
  if [ "$builds_ok" -eq 1 ] && [ "$tests_ok" -eq 1 ] && [ "$sanitizers_ok" -eq 1 ] &&
    [ "$GIT_OK" -eq 1 ] && [ "$ok" -eq 1 ]; then
    verdict=PASS
  fi
  say "F11R1_VERDICT: $verdict (total $(($(date +%s) - start_all)) s; full logs: $LOGDIR/)"
  emit_summary
  [ "$verdict" = PASS ]
}


equal() {
  local name="$1" file="$2" steps="$3" log variant
  shift 3
  local prefix="$OUT/equal_$name"
  local rc=0
  progress "strict equality on $name"
  for variant in g1 g2 c1; do
    log="$LOGDIR/equal_${name}_${variant}.log"
    local extra=(--threads 16)
    if [ "$variant" != c1 ]; then
      extra=(--no-telemetry)
    fi
    "$RUN_STRICT" --instance "$file" --name "$name" --algo dsb --variant "$variant" \
      --replicas 1024 --steps "$steps" --reps 1 --warmup 0 --target 0 --notes "$NOTES" \
      --out "${prefix}_${variant}.csv" --replica-out "${prefix}_${variant}_replicas.csv" \
      "${extra[@]}" "$@" 2>&1 | tee "$log" >&2
    rc=${PIPESTATUS[0]}
    [ "$rc" -eq 0 ] || break
  done
  if [ "$rc" -ne 0 ]; then
    say "EQUAL_$name: FAIL (sbmc_run exit $rc; see $log)"
    return 1
  fi
  local comparison
  comparison=$("$PY" -I -B - "$prefix" <<'PY'
import csv
import sys
from pathlib import Path
sys.path.insert(0, str(Path('python').resolve()))
from sbmc_tts import RESULTS_COLUMNS_2, REPLICA_COLUMNS
prefix = sys.argv[1]
try:
    for suffix, cols, expected, fields in (
        ('', RESULTS_COLUMNS_2, 1, ('best_cut','mean_cut','n_success','p_s','dt','c0')),
        ('_replicas', REPLICA_COLUMNS, 1024,
         [c for c in REPLICA_COLUMNS if c not in ('timestamp','variant')]),
    ):
        tables = []
        for variant in ('g1', 'g2', 'c1'):
            path = f'{prefix}_{variant}{suffix}.csv'
            with open(path, newline='', encoding='utf-8') as source:
                reader = csv.DictReader(source)
                if reader.fieldnames != cols:
                    raise ValueError(f'{path}: incorrect header')
                rows = list(reader)
            if len(rows) != expected:
                raise ValueError(f'{path}: {len(rows)} rows, expected {expected}')
            if any(None in row or None in row.values() or row['variant'] != variant
                   for row in rows):
                raise ValueError(f'{path}: malformed row or incorrect variant')
            tables.append(rows)
        for other in tables[:2]:
            for i, (a, b) in enumerate(zip(other, tables[2]), 2):
                for field in fields:
                    if a[field] != b[field]:
                        raise ValueError(f'{suffix or "results"} row {i}, {field}: '
                                         f'{a[field]!r} != {b[field]!r}')
except (ValueError, OSError, csv.Error) as exc:
    print(exc)
    sys.exit(1)
PY
  )
  rc=$?
  if [ "$rc" -eq 0 ]; then
    say "EQUAL_$name: PASS (G1 and G2 against C1, 1024 replicas)"
    return 0
  fi
  say "EQUAL_$name: FAIL (${comparison:-comparison exit $rc}; see $log)"
  return 1
}

# All measured invocations have independent logs. The caller collects their status.
RUN="${F11R1_RUN:-build/cuda/apps/sbmc_run}"
run_case() {
  local label="$1" file="$2" tag="$3" name="$4" rc
  shift 4
  progress "$label"
  "$RUN" --algo dsb --target none --notes "$NOTES" --tag "$tag" --name "$name" \
    --out "$OUT/$file" "$@" 2>&1 | tee "$LOGDIR/$label.log" >&2
  rc=${PIPESTATUS[0]}
  if [[ "$tag" == f11r1_check_* || "$tag" == f11r1_power || "$tag" == f11r1_pilot ]]; then
    # Extra power runs preserve algorithms.txt; their reports remain in their per-call logs.
    if [ "$POWER_ONLY" -eq 0 ]; then
      awk -v prefix="$tag $name " '/^sbmc_run: g2 call=/ {print prefix $0}' \
        "$LOGDIR/$label.log" >>"$OUT/algorithms.txt"
    fi
  fi
  if [ "$rc" -ne 0 ]; then
    say "RUN_$label: FAIL (exit $rc; see $LOGDIR/$label.log)"
    return 1
  fi
}

check_equal() {
  local ok=1 variant mode name prefix
  local common=()
  for name in K2000 dense_n2000_s1; do
    if [ "$name" = K2000 ]; then
      common=(--instance data/raw/k2000/WK2000_1.rud --dt auto --c0 lambda)
    else
      common=(--dense 2000 --instance-seed 1 --dt 1.25 --c0 auto)
    fi
    for variant in g1 g2; do
      prefix="check_equal_${name}_${variant}"
      for mode in host device; do
        run_case "${prefix}_$mode" "${prefix}_$mode.csv" f11r1_equal "$name" \
          --variant "$variant" --gpu-check "$mode" --replicas 1024 --steps 50 --reps 2 \
          --warmup 0 --no-telemetry --threads 16 \
          --replica-out "$OUT/${prefix}_${mode}_replicas.csv" "${common[@]}" || ok=0
      done
      if ! "$PY" -I -B - "$OUT/$prefix" <<'PY'
import csv
import sys
from pathlib import Path
sys.path.insert(0, str(Path('python').resolve()))
from sbmc_tts import RESULTS_COLUMNS_2, REPLICA_COLUMNS
prefix = sys.argv[1]
for suffix, columns, count, exclude in (
    ('', RESULTS_COLUMNS_2, 2, {'timestamp','threads','t_setup_ms','t_solve_ms',
                                 't_prep_ms','t_run_ms','t_check_ms','t_step_us'}),
    ('_replicas', REPLICA_COLUMNS, 2048, {'timestamp'}),
):
    tables = []
    for mode in ('host', 'device'):
        with open(f'{prefix}_{mode}{suffix}.csv', newline='') as source:
            reader = csv.DictReader(source)
            rows = list(reader)
            if reader.fieldnames != columns or len(rows) != count:
                raise ValueError('schema or row count')
            tables.append(rows)
    for i, (a, b) in enumerate(zip(*tables), 2):
        for field in columns:
            if field not in exclude and a[field] != b[field]:
                raise ValueError(f'{prefix}: row {i}, {field}: {a[field]} != {b[field]}')
PY
      then
        ok=0
        say "  | $prefix differs"
      fi
    done
  done
  if [ "$ok" -eq 1 ]; then say "CHECK_EQUAL: PASS"; else say "CHECK_EQUAL: FAIL"; fi
  [ "$ok" -eq 1 ]
}

# Read the exact result schema, verify expected counts, and summarize the measured values.
summarize_csv() {
  local kind="$1" file="$2" result line
  if ! result=$("$PY" -I -B - "$kind" "$OUT/$file" <<'PY'
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median
sys.path.insert(0, str(Path('python').resolve()))
from sbmc_tts import RESULTS_COLUMNS_2, REPLICA_COLUMNS
kind, path = sys.argv[1:]
with open(path, newline='') as source:
    reader = csv.DictReader(source)
    rows = list(reader)
    if reader.fieldnames != RESULTS_COLUMNS_2 or any(None in r or None in r.values() for r in rows):
        raise ValueError(f'{path}: wrong schema or malformed row')
def med(rows, column, optional=False):
    values = [float(row[column]) for row in rows if not optional or row[column]]
    if any(not math.isfinite(x) or x < 0 for x in values):
        raise ValueError(f'{path}: invalid {column}')
    return f'{median(values):.3f}' if values else 'N/A'
groups = defaultdict(list)
for row in rows:
    key = (row['instance'], row['variant']) if kind != 'PILOT' else row['instance']
    groups[key].append(row)
if kind == 'CHECK':
    expected = {('K2000','g1'):5, ('K2000','g2'):5, ('dense_n20000_s1','g2'):3}
    if groups.keys() != expected.keys():
        raise ValueError('unexpected check groups')
    for key, count in expected.items():
        text = []
        for mode in ('host', 'device'):
            rs = [r for r in groups[key] if r['run_tag'] == 'f11r1_check_'+mode]
            if len(rs) != count:
                raise ValueError(f'{key}/{mode}: wrong count')
            ratio = median(float(r['t_check_ms']) / float(r['t_solve_ms']) for r in rs)
            text.append(f'{mode}={med(rs,"t_check_ms")} ms ({ratio:.3%})')
        print(f'CHECK {key[0]} {key[1]}: '+', '.join(text))
elif kind == 'POWER':
    expected = {(n,v) for n in ('dense_n20000_s1','G81') for v in ('g1','g2')}
    if groups.keys() != expected or any(len(rs) != 3 for rs in groups.values()):
        raise ValueError('unexpected power groups/counts')
    for key, rs in sorted(groups.items()):
        metrics = ' '.join(f'{c}={med(rs,c,True)}' for c in
                           ('t_step_us','sm_clock_avg_mhz','power_avg_w','temp_max_c'))
        print(f'POWER {key[0]} {key[1]}: {metrics}')
    for v in ('g1','g2'):
        a = float(med(groups['dense_n20000_s1',v], 't_step_us'))
        b = float(med(groups['G81',v], 't_step_us'))
        print(f'POWER {v} dense/G81 step ratio: {a/b:.3f}')
else:
    expected = {f'dense_n{n}_s1':4 for n in (5000,10000,20000)}
    expected.update({n:12 for n in ('G23','G58','G60','G77')})
    ok = groups.keys() == expected.keys()
    for name, count in expected.items():
        rs = groups[name]
        ok &= len(rs) == count
        replica_path = Path(path).parent / f'pilot_{name}_replicas.csv'
        try:
            with replica_path.open(newline='') as source:
                reader = csv.DictReader(source)
                replica_count = 0
                ok &= reader.fieldnames == REPLICA_COLUMNS
                for row in reader:
                    ok &= (None not in row and None not in row.values()
                           and row.get('instance') == name and row.get('variant') == 'g2'
                           and row.get('replicas') == '1024')
                    replica_count += 1
                ok &= replica_count == count * 1024
        except OSError as exc:
            print(f'  | {replica_path}: {exc}', file=sys.stderr)
            ok = False
        parts = []
        for m in ('1000','4000'):
            sub = [r for r in rs if r['steps'] == m]
            ok &= len(sub) == count//2
            if sub:
                parts.append(f'M={m}: {med(sub,"t_step_us")} us, '
                             f'best={max(int(r["best_cut"]) for r in sub)}, '
                             f'mean={med(sub,"mean_cut")}')
        print(f'PILOT {name}: {len(rs)}/{count}; '+ '; '.join(parts))
    if not ok:
        sys.exit(1)
PY
  ); then
    while IFS= read -r line; do [ -z "$line" ] || say "$line"; done <<<"$result"
    say "$kind: FAIL (invalid or incomplete CSV: $file)"
    return 1
  fi
  while IFS= read -r line; do say "$line"; done <<<"$result"
}

check_cost() {
  local ok=1 variant mode
  for variant in g1 g2; do
    for mode in host device; do
      run_case "check_K2000_${variant}_$mode" check.csv "f11r1_check_$mode" K2000 \
        --instance data/raw/k2000/WK2000_1.rud --variant "$variant" --gpu-check "$mode" \
        --dt auto --c0 lambda --steps 200 --replicas 1024 --reps 5 --warmup 1 \
        --threads 16 --no-telemetry || ok=0
    done
  done
  for mode in host device; do
    run_case "check_dense_g2_$mode" check.csv "f11r1_check_$mode" dense_n20000_s1 \
      --dense 20000 --instance-seed 1 --variant g2 --gpu-check "$mode" \
      --dt 1.25 --c0 auto --steps 20 --replicas 1024 --reps 3 --warmup 1 \
      --threads 16 --no-telemetry || ok=0
  done
  summarize_csv CHECK check.csv || ok=0
  [ "$ok" -eq 1 ]
}

power() {
  local file="$1" ok=1 name variant
  local common=() extra=()
  for name in dense_n20000_s1 G81; do
    if [ "$name" = G81 ]; then
      common=(--instance data/gset/G81 --dt 0.5 --c0 auto)
    else
      common=(--dense 20000 --instance-seed 1 --dt 1.25 --c0 auto)
    fi
    for variant in g2 g1; do
      extra=(--steps 20)
      [ "$variant" != g2 ] || extra=(--steps 100 --lt-candidates 1)
      run_case "${file%.csv}_${name}_$variant" "$file" f11r1_power "$name" \
        --variant "$variant" --replicas 2048 --reps 3 --warmup 1 --threads 16 \
        "${common[@]}" "${extra[@]}" || ok=0
    done
  done
  summarize_csv POWER "$file" || ok=0
  [ "$ok" -eq 1 ]
}

probe_clocks() {
  local ok=1
  nvidia-smi -q -d CLOCK,PERFORMANCE,POWER 2>&1 | tee "$OUT/clocks.txt" >&2
  [ "${PIPESTATUS[0]}" -eq 0 ] || ok=0
  local field
  for field in power.limit enforced.power.limit power.max_limit clocks.max.sm clocks.max.mem; do
    printf '%s: ' "$field" >>"$OUT/clocks.txt"
    nvidia-smi --query-gpu="$field" --format=csv,noheader 2>/dev/null >>"$OUT/clocks.txt" ||
      printf 'N/A\n' >>"$OUT/clocks.txt"
  done
  if [ "$ok" -eq 1 ]; then say "PROBE_CLOCKS: OK"; else say "PROBE_CLOCKS: ERROR"; fi
}

probe_ncu() {
  local ncu="${F11R1_NCU-}" path name variant status=OK rc
  local common=() extra=()
  if [ -z "$ncu" ] && [ -z "${F11R1_NCU+x}" ]; then
    ncu=$(command -v ncu || true)
    if [ -z "$ncu" ]; then
      for path in /opt/nvidia/nsight-compute/*/ncu /usr/local/cuda*/bin/ncu; do
        [ ! -x "$path" ] || printf '%s\n' "$path"
      done >"$LOGDIR/ncu_candidates.txt"
      ncu=$(sort -V "$LOGDIR/ncu_candidates.txt" | tail -n 1)
    fi
  fi
  if [ ! -x "$ncu" ]; then say "PROBE_NCU: NOT_INSTALLED"; return; fi
  mkdir -p "$OUT/ncu"
  "$ncu" --version 2>&1 | tee "$LOGDIR/ncu_version.log" >&2
  [ "${PIPESTATUS[0]}" -eq 0 ] || status=ERROR
  for name in dense_n20000_s1 G81; do
    if [ "$name" = G81 ]; then common=(--instance data/gset/G81 --dt 0.5 --c0 auto)
    else common=(--dense 20000 --instance-seed 1 --dt 1.25 --c0 auto); fi
    for variant in g1 g2; do
      extra=(); [ "$variant" != g2 ] || extra=(--lt-candidates 1)
      local csv="$OUT/ncu/${variant}_${name}.csv" log="$LOGDIR/ncu_${variant}_${name}.log"
      local metrics=gpu__time_duration.sum,sm__cycles_elapsed.avg
      metrics+=,dram__bytes_read.sum,dram__bytes_write.sum
      # NVIDIA CLI: --page raw --csv prints metrics per launch; --log-file isolates tool output.
      "$ncu" --csv --page raw --log-file "$csv" --metrics "$metrics" \
        "$RUN" --algo dsb --variant "$variant" --name "$name" --replicas 1024 \
        --steps 2 --reps 1 --warmup 0 --no-telemetry --target none --threads 16 \
        "${common[@]}" "${extra[@]}" 2>&1 | tee "$log" >&2
      rc=${PIPESTATUS[0]}
      if grep -q ERR_NVGPUCTRPERM "$log" "$csv" 2>/dev/null; then
        [ "$status" = ERROR ] || status=NO_PERMISSION
      elif [ "$rc" -ne 0 ] || ! "$PY" -I -B - "$csv" <<'PY'
import csv
import sys
with open(sys.argv[1], newline='') as source:
    rows = list(csv.reader(source))
for i, row in enumerate(rows):
    if 'Kernel Name' in row and 'ID' in row:
        index = row.index('ID')
        if any(len(r) == len(row) and r[index].isdigit() for r in rows[i+1:]):
            sys.exit(0)
sys.exit(1)
PY
      then
        status=ERROR
        say "  | NCU $variant/$name: exit $rc or no kernel rows; see $log"
      fi
    done
  done
  say "PROBE_NCU: $status"
}

pilot() {
  local ok=1 name n m factor c0 pair
  local common=(--variant g2 --replicas 1024 --reps 2 --warmup 0 --threads 16)
  for n in 5000 10000 20000; do
    name="dense_n${n}_s1"
    for m in 1000 4000; do
      run_case "pilot_${name}_M$m" pilot.csv f11r1_pilot "$name" \
        --dense "$n" --instance-seed 1 --dt auto --c0 lambda --steps "$m" \
        --replica-out "$OUT/pilot_${name}_replicas.csv" "${common[@]}" || ok=0
    done
  done
  for name in G23 G58 G60 G77; do
    for pair in '1 auto' '1 lambda' '0.5 lambda'; do
      read -r factor c0 <<<"$pair"
      for m in 1000 4000; do
        run_case "pilot_${name}_${factor}_${c0}_M$m" pilot.csv f11r1_pilot "$name" \
          --instance "data/raw/gset/$name" --dt auto --dt-factor "$factor" --c0 "$c0" \
          --steps "$m" --replica-out "$OUT/pilot_${name}_replicas.csv" "${common[@]}" || ok=0
      done
    done
  done
  summarize_csv PILOT pilot.csv || ok=0
  [ "$ok" -eq 1 ]
}

trap 'exit 130' INT TERM
POWER_ONLY=0
SUMMARY_FILE=summary.txt
if [ "${1:-}" = --power-only ]; then
  POWER_ONLY=1
  SUMMARY_FILE=summary_power.txt
  shift
fi
if [ "$#" -ne 1 ] || [ -z "${1//[[:space:]]/}" ] ||
  [[ "$1" == *$'\n'* || "$1" == *$'\r'* || "$1" == *"<"* || "$1" == *">"* ]]; then
  echo 'usage: bash scripts/laptop/f11r1.sh [--power-only] "NOTES"' >&2
  exit 2
fi
NOTES=$1
if [ "$POWER_ONLY" -eq 1 ]; then
  checks
  [ -f "$OUT/summary.txt" ] && [ -x "$RUN" ] || stop "complete full run first"
  LOGDIR="$LOGDIR/power_extra"
  mkdir -p "$LOGDIR" || stop "cannot create logs"
  rm -f -- "$OUT/power_extra.csv" "$OUT/summary_power.txt"
  OUT_READY=1
  SUMMARY=()
  header
  verdict=FAIL
  if power power_extra.csv; then verdict=PASS; fi
  say "F11R1_POWER_VERDICT: $verdict"
  emit_summary
  [ "$verdict" = PASS ]
else
  run_all
fi
