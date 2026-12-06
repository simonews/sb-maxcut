#!/usr/bin/env bash
# F12-R2 on the laptop: G4 in sbmc_run, the roofs of POPC, IMMA and memory measured in the same
# campaign and E6, G4 against G2 as a function of R (phase 12, part 2 of 2). From WSL, in the root
# of the repository, branch fase-12 after the commit of F12-R2:
#
#   bash scripts/laptop/f12r2.sh "AC power; Windows power mode: Best performance; ..."
#
#   1. checks: NOTES (one nonempty line without < and >), branch fase-12, a clean tree (changes
#      only in results/f12/r2/), no tracked file other than *.sh with mode 100755 (MODES), the
#      toolkit of the project (CMakeUserPresets.json, nvcc V13.4.92) with its compute-sanitizer,
#      the prerequisites, the .venv, K2000 and G81; 2. build from scratch and ctest of cpu-strict,
#      cpu, cuda-strict and cuda (37, 37, 51, 51 tests, none skipped, no warning); 3. equality in
#      the cuda build (G4 and G2 have the same bits in every preset): g4 against g2, R 1024, one
#      repetition, --warmup 0, --target 0, --replica-out, on G1 (200 steps, --dt auto
#      --dt-factor 0.5 --c0 lambda, product popc_b2) and K2000 (50 steps, --dt auto --c0 lambda,
#      product popc_b1); results best_cut, mean_cut, n_success, p_s, dt, c0 and every replica
#      column but timestamp and variant equal; 4. memcheck (--report-api-errors no) of sbmc_run
#      g4 of the cuda build: G1, R 33, M 50, --dt 0.5; --dense 1031 --instance-seed 1, R 1031,
#      M 20, --dt 1.25 (both --no-telemetry --warmup 0); 5. the roofs (D4'): sbmc_bench bandwidth,
#      then compute, --round 1, default settings, into results/f12/r2/micro.csv; 6. E6 in the cuda
#      build (--algo dsb --warmup 1 --reps 3 --steps 20 --target none), R = 1, 2, 4, ..., 2048, on
#      dense_n8000_s1 and dense_n20000_s1 (--dt 1.25 --c0 auto) and G81 (--dt 0.5 --c0 auto):
#      steps.csv, per instance and R, g2 (tag f12r2_g2), g4 (f12r2_g4b1, dense only, encoding
#      auto) and g4 --bit-encoding 2 (f12r2_g4b2); configs.csv, dense_n20000_s1 only, g4
#      --bit-config warp_rows (R <= 32), tile_small and tile_large (f12r2_cfg_<name>); the lines
#      "sbmc_run: g4 call=" of every invocation, after "<tag> <instance> R=<R> ", in
#      algorithms.txt; 7. python/sbmc_g4.py analyze; 8. the summary.
# Steps 1 and 2 stop the script on a failure, and so does a failure of step 3 or 4 (no
# measurement). A problem that makes the rest meaningless stops it with "STOP: <reason>".
#
# Outputs in results/f12/r2/ (those of an earlier run are removed first): build_summary.txt,
# equal_<G1|K2000>_<g4|g2>[_replicas].csv, micro.csv, steps.csv, configs.csv, algorithms.txt, the
# outputs of sbmc_g4.py (g4_steps_summary.csv, g4_crossover.csv, g4_configs.csv, analysis.txt,
# plots/*.png) and summary.txt; full logs in ~/sbmc_logs/f12r2/, written while the steps run.
# Progress goes to stderr; stdout gets only the summary of about 24 lines (save it with tee), the
# same as results/f12/r2/summary.txt: the header with NOTES, commit, GPU and driver; MODES; BUILD
# x4; EQUAL x2; SANITIZER x2; ROOFS (rows of micro.csv, no check FAIL); MEASURE (rows written per
# file, invocations with a nonzero exit status); ALGORITHMS (lines, R with more than one
# configuration chosen among the recorded repetitions); the lines of analysis.txt; GIT_STATUS;
# F12R2_VERDICT. With a failure the summary starts with its ": FAIL" lines, then the other error
# lines, then the rest. F12R2_VERDICT is PASS when the builds, the equalities, the sanitizer
# cases, the roofs, the measurements and the algorithm reports are complete and the analysis
# exits with 0, and git status shows changes only in results/f12/r2/. Exit status: 0 with
# F12R2_VERDICT PASS, 1 otherwise, 2 for a wrong command line, 130 when interrupted.
#
# Only for the test of the script in the sandbox (never on the laptop): F12R2_PRESETS and
# F12R2_EXPECTED_TESTS (empty: no build), F12R2_SANITIZER, F12R2_RUN (sbmc_run of cuda) and
# F12R2_BENCH (sbmc_bench of cuda).
set -u
export LC_ALL=C

OUT=results/f12/r2
LOGDIR="$HOME/sbmc_logs/f12r2"
read -r -a PRESETS <<<"${F12R2_PRESETS-cpu-strict cpu cuda-strict cuda}"
read -r -a EXPECTED_TESTS <<<"${F12R2_EXPECTED_TESTS-37 37 51 51}"
NVCC_BUILD=V13.4.92
SANITIZER_TIMEOUT_S=3600
PY=.venv/bin/python
K2000=data/raw/k2000/WK2000_1.rud
RUN="${F12R2_RUN:-build/cuda/apps/sbmc_run}"
BENCH="${F12R2_BENCH:-build/cuda/apps/sbmc_bench}"
CONFIGS=(warp_rows tile_small tile_large)
STEP_ROWS=288     # (2 dense x 3 series + G81 x 2 series) x 12 R x 3 repetitions
CONFIG_ROWS=90    # (6 + 12 + 12) invocations x 3 repetitions
REPORT_LINES=360  # 90 invocations of g4 x 4 calls (1 warm-up, 3 repetitions)

NOTES=""
BRANCH=""
TOOLKIT_ROOT=""
SANITIZER=""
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
  say "F12R2_VERDICT: FAIL (stopped; full logs: $LOGDIR/)"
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
  say "F12R2 $(date -u +%Y-%m-%dT%H:%M:%SZ) branch=$BRANCH commit=$commit cpu=\"$cpu\"" \
    "nproc=$(nproc) OMP=${omp:-none} gpu=\"${gpu:-unknown}\" NOTES=$NOTES"
}

# 1. Checks.
checks() {
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f scripts/laptop/f12r2.sh ]; } ||
    stop "not in the root of the repository (F12-R2 applied?)"
  BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)
  [ "$BRANCH" = fase-12 ] || stop "branch ${BRANCH:-unknown}: the procedure runs on fase-12"
  local outside
  outside=$(git status --porcelain --no-renames --untracked-files=all | grep -v -E "^.. $OUT/" |
    cut -c4- | head -n 3 | paste -sd ' ' -)
  [ -z "$outside" ] || stop "the tree is not clean, commit F12-R2 first: $outside"
  local bad_modes line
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
  SANITIZER="${F12R2_SANITIZER:-$TOOLKIT_ROOT/bin/compute-sanitizer}"
  [ -x "$SANITIZER" ] ||
    stop "compute-sanitizer missing in the toolkit ($SANITIZER): run scripts/setup_cuda_pypi.sh"
  local tool
  for tool in cmake ctest ninja g++ git timeout nvidia-smi; do
    command -v "$tool" >/dev/null 2>&1 || stop "missing prerequisite: $tool"
  done
  if ! "$PY" -I -c 'import numpy, matplotlib' >/dev/null 2>&1; then
    stop "NumPy or matplotlib missing in .venv: run scripts/setup_python.sh"
  fi
  [ -f "$K2000" ] || stop "$K2000 missing: run scripts/fetch_data.sh --k2000"
  [ -f data/gset/G1 ] && [ -f data/gset/G81 ] || stop "data/gset/G1 or data/gset/G81 missing"
  [ "${#PRESETS[@]}" -eq "${#EXPECTED_TESTS[@]}" ] ||
    stop "F12R2_PRESETS and F12R2_EXPECTED_TESTS have different lengths"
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

# 3. equal NAME FILE STEPS PRODUCT OPTIONS...: g4 and g2 of the cuda build on the same rows and
# replicas (as in test_sbmc_run_gpu.py; only the first difference is reported), and the product
# of the g4 report.
equal() {
  local name="$1" file="$2" steps="$3" product="$4" log="$LOGDIR/equal_$1.log" variant rc=0
  local prefix="$OUT/equal_$name"
  shift 4
  progress "equality of g4 and g2 on $name"
  : >"$log"
  for variant in g4 g2; do
    "$RUN" --instance "$file" --name "$name" --algo dsb --variant "$variant" --replicas 1024 \
      --steps "$steps" --reps 1 --warmup 0 --target 0 --no-telemetry --notes "$NOTES" \
      --out "${prefix}_${variant}.csv" --replica-out "${prefix}_${variant}_replicas.csv" \
      "$@" 2>&1 | tee -a "$log" >&2
    rc=${PIPESTATUS[0]}
    [ "$rc" -eq 0 ] || break
  done
  if [ "$rc" -ne 0 ]; then
    say "EQUAL_$name: FAIL (sbmc_run $variant exit $rc; see $log)"
    return 1
  fi
  local reports
  reports=$(grep -c "^sbmc_run: g4 call=1 replicas=1024 product=$product " "$log")
  if [ "$reports" -ne 1 ] || [ "$(grep -c '^sbmc_run: g4 call=' "$log")" -ne 1 ]; then
    say "EQUAL_$name: FAIL (expected one g4 report with product=$product; see $log)"
    return 1
  fi
  local comparison
  comparison=$("$PY" -I -B - "$prefix" "$(pwd)/python" <<'PY'
import csv
import sys
sys.path.insert(0, sys.argv[2])
from sbmc_tts import RESULTS_COLUMNS_2, REPLICA_COLUMNS
prefix = sys.argv[1]
try:
    for suffix, cols, expected, fields in (
        ('', RESULTS_COLUMNS_2, 1, ('best_cut', 'mean_cut', 'n_success', 'p_s', 'dt', 'c0')),
        ('_replicas', REPLICA_COLUMNS, 1024,
         [c for c in REPLICA_COLUMNS if c not in ('timestamp', 'variant')]),
    ):
        tables = []
        for variant in ('g4', 'g2'):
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
        for i, (a, b) in enumerate(zip(*tables), 2):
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
    say "EQUAL_$name: PASS (1 result, 1024 replicas; product $product)"
    return 0
  fi
  say "EQUAL_$name: FAIL (${comparison:-comparison exit $rc}; see $log)"
  return 1
}

# 4. sanitize NAME SBMC_RUN_OPTIONS...: memcheck of sbmc_run g4 of the cuda build.
# ATTACHED_CLEAN: exit 0, zero errors and the line "rep 0: " of sbmc_run.
sanitize() {
  local name="$1" log="$LOGDIR/memcheck_$1.log" status summary reason
  shift
  progress "compute-sanitizer memcheck of sbmc_run g4 on $name"
  timeout -k 10 "$SANITIZER_TIMEOUT_S" "$SANITIZER" --tool memcheck --error-exitcode 1 \
    --report-api-errors no "$RUN" --algo dsb --variant g4 --no-telemetry --warmup 0 "$@" 2>&1 |
    tee "$log" >&2
  status=${PIPESTATUS[0]}
  summary=$(grep -E 'ERROR SUMMARY: [0-9]+ error' "$log" | tail -n 1 | sed 's/^=* *//')
  reason=$(grep -m 1 -o -E 'Failed to initialize WDDM debugger interface|Device not supported' \
    "$log")
  if [ -n "$reason" ]; then
    say "SANITIZER_$name: NOT_ATTACHED (exit $status; $reason; see $log)"
    return 1
  fi
  if [ "$status" -eq 0 ] && [ "$summary" = 'ERROR SUMMARY: 0 errors' ] &&
    grep -q '^rep 0: ' "$log"; then
    say "SANITIZER_$name: ATTACHED_CLEAN (exit 0; $summary; app rep 0)"
    return 0
  fi
  if [ "$status" -eq 124 ] || [ "$status" -eq 137 ]; then
    summary="timeout after $SANITIZER_TIMEOUT_S s"
  fi
  say "SANITIZER_$name: ERRORS (exit $status; ${summary:-no summary}; see $log)"
  return 1
}

# 5. The roofs: sbmc_bench bandwidth, then compute, in micro.csv.
roofs() {
  local kind status=() counts rc
  for kind in bandwidth compute; do
    progress "sbmc_bench $kind"
    "$BENCH" "$kind" --round 1 --notes "$NOTES" --out "$OUT/micro.csv" 2>&1 |
      tee "$LOGDIR/bench_$kind.log" >&2
    status+=("${PIPESTATUS[0]}")
  done
  counts=$("$PY" -I -B - "$OUT/micro.csv" "$(pwd)/python" <<'PY'
import csv
import sys
sys.path.insert(0, sys.argv[2])
from sbmc_micro import MICRO_COLUMNS
try:
    with open(sys.argv[1], newline='', encoding='utf-8') as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != MICRO_COLUMNS:
            raise ValueError('not micro schema 1')
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError('malformed row')
    print(len(rows), sum(row['check'] == 'FAIL' for row in rows))
except (OSError, ValueError, csv.Error) as exc:
    print(f'- - {exc}')
    sys.exit(1)
PY
  )
  rc=$?
  local rows fails detail
  read -r rows fails detail <<<"$counts"
  if [ "$rc" -eq 0 ] && [ "${status[0]}" -eq 0 ] && [ "${status[1]}" -eq 0 ] &&
    [ "$rows" -gt 0 ] && [ "$fails" -eq 0 ]; then
    say "ROOFS: PASS (micro.csv $rows rows, check FAIL 0; exit bandwidth 0, compute 0)"
    return 0
  fi
  say "ROOFS: FAIL (micro.csv ${rows:--} rows, check FAIL ${fails:--}${detail:+; $detail};" \
    "exit bandwidth ${status[0]}, compute ${status[1]}; see $LOGDIR/bench_*.log)"
  return 1
}

# 6. measure LABEL CSV TAG NAME R OPTIONS...: one invocation of sbmc_run of the cuda build; its
# g4 reports go to algorithms.txt after "<tag> <name> R=<R> ".
MEASURE_FAILURES=0
INVOCATIONS=0
measure() {
  local label="$1" csv="$2" tag="$3" name="$4" r="$5" log="$LOGDIR/$1.log" status line
  shift 5
  progress "measurement $label"
  INVOCATIONS=$((INVOCATIONS + 1))
  "$RUN" --algo dsb --warmup 1 --reps 3 --steps 20 --target none --notes "$NOTES" \
    --tag "$tag" --out "$csv" --name "$name" --replicas "$r" "$@" 2>&1 | tee "$log" >&2
  status=${PIPESTATUS[0]}
  while IFS= read -r line; do
    printf '%s %s R=%s %s\n' "$tag" "$name" "$r" "$line" >>"$OUT/algorithms.txt"
  done < <(grep '^sbmc_run: g4 call=' "$log")
  if [ "$status" -ne 0 ]; then
    MEASURE_FAILURES=$((MEASURE_FAILURES + 1))
    say "  | $label exit $status; see $log"
  fi
}

# The options of an instance of E6.
instance_options() {
  case "$1" in
    dense_n8000_s1) echo "--dense 8000 --instance-seed 1 --dt 1.25 --c0 auto" ;;
    dense_n20000_s1) echo "--dense 20000 --instance-seed 1 --dt 1.25 --c0 auto" ;;
    G81) echo "--instance data/gset/G81 --dt 0.5 --c0 auto" ;;
  esac
}

# rows_of FILE: the data rows of a results schema 2 file, -1 when it is not one.
rows_of() {
  "$PY" -I -B - "$1" "$(pwd)/python" <<'PY'
import csv
import sys
sys.path.insert(0, sys.argv[2])
from sbmc_tts import RESULTS_COLUMNS_2
try:
    with open(sys.argv[1], newline='', encoding='utf-8') as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != RESULTS_COLUMNS_2:
            raise ValueError('wrong header')
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError('malformed row')
    print(len(rows))
except (OSError, ValueError, csv.Error) as exc:
    print(f'{sys.argv[1]}: {exc}', file=sys.stderr)
    print(-1)
PY
}

measure_all() {
  local steps="$OUT/steps.csv" configs="$OUT/configs.csv" name r config
  local -a options
  : >"$OUT/algorithms.txt"
  for name in dense_n8000_s1 dense_n20000_s1 G81; do
    read -r -a options <<<"$(instance_options "$name")"
    for ((r = 1; r <= 2048; r *= 2)); do
      measure "steps_${name}_g2_R$r" "$steps" f12r2_g2 "$name" "$r" --variant g2 \
        "${options[@]}"
      if [ "$name" != G81 ]; then
        measure "steps_${name}_g4b1_R$r" "$steps" f12r2_g4b1 "$name" "$r" --variant g4 \
          "${options[@]}"
      fi
      measure "steps_${name}_g4b2_R$r" "$steps" f12r2_g4b2 "$name" "$r" --variant g4 \
        --bit-encoding 2 "${options[@]}"
    done
  done
  read -r -a options <<<"$(instance_options dense_n20000_s1)"
  for ((r = 1; r <= 2048; r *= 2)); do
    for config in "${CONFIGS[@]}"; do
      if [ "$config" = warp_rows ] && [ "$r" -gt 32 ]; then
        continue
      fi
      measure "configs_${config}_R$r" "$configs" "f12r2_cfg_$config" dense_n20000_s1 "$r" \
        --variant g4 --bit-config "$config" "${options[@]}"
    done
  done
  local step_rows config_rows
  step_rows=$(rows_of "$steps")
  config_rows=$(rows_of "$configs")
  local text="steps $step_rows/$STEP_ROWS, configs $config_rows/$CONFIG_ROWS;"
  text="$text invocations $INVOCATIONS, nonzero exits $MEASURE_FAILURES"
  if [ "$step_rows" -eq "$STEP_ROWS" ] && [ "$config_rows" -eq "$CONFIG_ROWS" ] &&
    [ "$MEASURE_FAILURES" -eq 0 ]; then
    say "MEASURE: PASS ($text)"
    return 0
  fi
  say "MEASURE: FAIL ($text)"
  return 1
}

# The lines of algorithms.txt: their count and the R whose recorded repetitions (the calls after
# the warm-up) chose more than one configuration. Products and forced configurations are checked
# by sbmc_g4.py.
algorithms() {
  local info status
  info=$("$PY" -I -B - "$OUT/algorithms.txt" "$REPORT_LINES" <<'PY'
import re
import sys
from collections import defaultdict
pattern = re.compile(r'(\S+) (\S+) R=(\d+) sbmc_run: g4 call=(\d+) replicas=\d+ '
                     r'product=\S+ candidates=\d+ chosen=\d+ tuning_ms=\d+\.\d{3} '
                     r'algorithm=(\S+)')
try:
    with open(sys.argv[1], encoding='utf-8') as source:
        lines = source.read().splitlines()
    chosen = defaultdict(set)
    for i, line in enumerate(lines, 1):
        match = pattern.fullmatch(line)
        if match is None:
            raise ValueError(f'line {i}: malformed report')
        tag, name, r, call, algorithm = match.groups()
        if int(call) > 1:
            chosen[tag, name, int(r)].add(algorithm)
    mixed = [f'{t}/{n}/R={r}' for (t, n, r), s in sorted(chosen.items()) if len(s) > 1]
    print(f'{len(lines)}/{sys.argv[2]} lines; R with mixed choices: {" ".join(mixed) or "none"}')
    if len(lines) != int(sys.argv[2]):
        sys.exit(1)
except (OSError, ValueError) as exc:
    print(exc)
    sys.exit(1)
PY
  )
  status=$?
  if [ "$status" -eq 0 ]; then
    say "ALGORITHMS: PASS ($info)"
    return 0
  fi
  say "ALGORITHMS: FAIL ($info)"
  return 1
}

# 7. The analysis; its lines go to the summary.
analysis() {
  local log="$LOGDIR/analysis.log" line
  progress "analysis"
  "$PY" -I -B python/sbmc_g4.py analyze --steps "$OUT/steps.csv" --configs "$OUT/configs.csv" \
    --micro "$OUT/micro.csv" --algorithms "$OUT/algorithms.txt" --out "$OUT" 2>&1 |
    tee "$log" >&2
  if [ "${PIPESTATUS[0]}" -eq 0 ] && [ -f "$OUT/analysis.txt" ]; then
    while IFS= read -r line; do say "$line"; done <"$OUT/analysis.txt"
    return 0
  fi
  say "ANALYSIS: FAIL ($(head -n 1 "$log" | cut -c1-150); see $log)"
  return 1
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
  local start_all i ok=1
  start_all=$(date +%s)
  checks
  mkdir -p "$LOGDIR" "$OUT" || stop "cannot create $LOGDIR or $OUT"
  find "$LOGDIR" -maxdepth 1 -type f -delete || stop "cannot clear logs"
  rm -f -- "$OUT"/build_summary.txt "$OUT"/equal_*.csv "$OUT"/micro.csv "$OUT"/steps.csv \
    "$OUT"/configs.csv "$OUT"/algorithms.txt "$OUT"/g4_steps_summary.csv \
    "$OUT"/g4_crossover.csv "$OUT"/g4_configs.csv "$OUT"/analysis.txt "$OUT"/summary.txt \
    "$OUT"/plots/steps_vs_r.png "$OUT"/plots/ratio_vs_r.png "$OUT"/plots/roofline.png \
    "$OUT"/plots/configs_vs_r.png || stop "cannot clear previous outputs"
  OUT_READY=1
  header
  say "MODES: PASS"

  # 2. Builds from scratch.
  printf 'toolchain cmake=%s ninja=%s gcc=%s nvcc=%s toolkit_root=%s\n' \
    "$(cmake --version | sed -n 's/^cmake version //p')" "$(ninja --version)" \
    "$(g++ -dumpfullversion)" "$NVCC_BUILD" "$TOOLKIT_ROOT" >"$OUT/build_summary.txt"
  for i in "${!PRESETS[@]}"; do
    build_preset "${PRESETS[$i]}" "${EXPECTED_TESTS[$i]}"
    [ "$BUILD_VERDICT" = PASS ] || ok=0
  done
  [ "$ok" -eq 1 ] || stop "build or ctest failed; no measurements"
  { [ -x "$RUN" ] && [ -x "$BENCH" ]; } || stop "sbmc_run or sbmc_bench of the cuda build missing"

  # 3. and 4. Equality and memcheck.
  equal G1 data/gset/G1 200 popc_b2 --dt auto --dt-factor 0.5 --c0 lambda || ok=0
  equal K2000 "$K2000" 50 popc_b1 --dt auto --c0 lambda || ok=0
  sanitize G1 --instance data/gset/G1 --replicas 33 --steps 50 --dt 0.5 || ok=0
  sanitize dense1031 --dense 1031 --instance-seed 1 --replicas 1031 --steps 20 --dt 1.25 || ok=0
  [ "$ok" -eq 1 ] || stop "equality or memcheck failed; no measurements"

  # 5. to 7. Roofs, measurements, reports and analysis.
  roofs || ok=0
  measure_all || ok=0
  algorithms || ok=0
  analysis || ok=0

  # 8. Summary.
  git_status_line
  [ "$GIT_OK" -eq 1 ] || ok=0
  local verdict=FAIL
  [ "$ok" -ne 1 ] || verdict=PASS
  say "F12R2_VERDICT: $verdict (total $(($(date +%s) - start_all)) s; full logs: $LOGDIR/)"
  emit_summary
  [ "$ok" -eq 1 ]
}

trap 'exit 130' INT TERM
if [ "$#" -ne 1 ] || [ -z "${1//[[:space:]]/}" ] || [[ "$1" == *$'\n'* || "$1" == *$'\r'* ]] ||
  [[ "$1" == *"<"* || "$1" == *">"* ]]; then
  echo 'usage: bash scripts/laptop/f12r2.sh "NOTES" (one nonempty line without < and >)' >&2
  exit 2
fi
NOTES=$1
run_all
