#!/usr/bin/env bash
# F10-R2: strict equality of G2 and C1, memcheck, then three G2 measurements.
# From WSL, on fase-10 after committing F10-R2:
#   bash scripts/laptop/f10r2.sh "AC; performance profile; Armoury Crate Turbo"
# Progress to stderr; stdout and results/f10/r2/summary.txt contain the same summary.
# Outputs are replaced on rerun; full logs: ~/sbmc_logs/f10r2/. Exit 0 PASS, 1 FAIL/STOP,
# 2 for bad arguments, 130 on interruption. F10R2_PRESETS, F10R2_EXPECTED_TESTS,
# F10R2_SANITIZER, F10R2_RUN_STRICT and F10R2_RUN are for sandbox fake-tool tests only.
set -u
export LC_ALL=C

OUT=results/f10/r2
LOGDIR="$HOME/sbmc_logs/f10r2"
read -r -a PRESETS <<<"${F10R2_PRESETS-cpu-strict cpu cuda-strict cuda}"
read -r -a EXPECTED_TESTS <<<"${F10R2_EXPECTED_TESTS-36 36 49 49}"
NVCC_BUILD=V13.4.92
SANITIZER_TIMEOUT_S=3600
PY=.venv/bin/python

BRANCH=""
TOOLKIT_ROOT=""
BUILD_VERDICT=""
SANITIZER_VERDICT=""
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
  say "F10R2_VERDICT: FAIL (stopped; full logs: $LOGDIR/)"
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
  say "F10R2 $(date -u +%Y-%m-%dT%H:%M:%SZ) branch=$BRANCH commit=$commit cpu=\"$cpu\"" \
    "nproc=$(nproc) OMP=${omp:-none} gpu=\"${gpu:-unknown}\" NOTES=$NOTES"
}

# 1. Checks.
checks() {
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f scripts/laptop/f10r2.sh ]; } ||
    stop "not in the root of the repository (F10-R2 applied?)"
  BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)
  [ "$BRANCH" = fase-10 ] || stop "branch ${BRANCH:-unknown}: the procedure runs on fase-10"
  local outside
  outside=$(git status --porcelain --untracked-files=all | grep -v -E "^.. $OUT/" |
    cut -c4- | head -n 3 | paste -sd ' ' -)
  [ -z "$outside" ] || stop "the tree is not clean, commit F10-R2 first: $outside"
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
  SANITIZER="${F10R2_SANITIZER:-$TOOLKIT_ROOT/bin/compute-sanitizer}"
  [ -x "$SANITIZER" ] ||
    stop "compute-sanitizer missing in the toolkit ($SANITIZER): run scripts/setup_cuda_pypi.sh"
  local tool
  for tool in cmake ctest ninja g++ git timeout nvidia-smi; do
    command -v "$tool" >/dev/null 2>&1 || stop "missing prerequisite: $tool"
  done
  if ! "$PY" -c 'import numpy, matplotlib' >/dev/null 2>&1; then
    stop "NumPy or matplotlib missing in .venv: run scripts/setup_python.sh"
  fi
  [ -f data/raw/k2000/WK2000_1.rud ] ||
    stop "data/raw/k2000/WK2000_1.rud missing: run scripts/fetch_data.sh --k2000"
  [ -f results/f08/layout/layout_steps.csv ] ||
    stop "results/f08/layout/layout_steps.csv missing: run the F08 layout analysis"
  [ -f results/f08/layout/roofs.csv ] ||
    stop "results/f08/layout/roofs.csv missing: run the F08 layout analysis"
  [ "${#PRESETS[@]}" -eq "${#EXPECTED_TESTS[@]}" ] ||
    stop "F10R2_PRESETS and F10R2_EXPECTED_TESTS have different lengths"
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

# GIT_STATUS line; sets GIT_OK.
git_status_line() {
  local entries count outside
  entries=$(git status --porcelain --untracked-files=all)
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

# The strict comparison is on the results fields and every replica field except timestamp and
# variant, exactly as in test_sbmc_run_gpu.py. Report only the first difference.
equal() {
  local name="$1" file="$2" steps="$3" log="$LOGDIR/equal_$1.log" variant
  shift 3
  local prefix="$OUT/equal_$name" binary="${F10R2_RUN_STRICT:-build/cuda-strict/apps/sbmc_run}"
  local rc=0
  progress "strict equality on $name"
  : >"$log"
  for variant in g2 c1; do
    local extra=(--threads 16)
    if [ "$variant" = g2 ]; then
      extra=(--no-telemetry)
    fi
    "$binary" --instance "$file" --name "$name" --algo dsb --variant "$variant" \
      --replicas 1024 --steps "$steps" --reps 1 --warmup 0 --target 0 --notes "$NOTES" \
      --out "${prefix}_${variant}.csv" --replica-out "${prefix}_${variant}_replicas.csv" \
      "${extra[@]}" "$@" 2>&1 | tee -a "$log" >&2
    rc=${PIPESTATUS[0]}
    [ "$rc" -eq 0 ] || break
  done
  if [ "$rc" -ne 0 ]; then
    say "EQUAL_$name: FAIL (sbmc_run exit $rc; see $log)"
    return 1
  fi
  local comparison
  comparison=$("$PY" -B - "$prefix" <<'PY'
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
        for variant in ('g2', 'c1'):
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
    say "EQUAL_$name: PASS (1 result, 1024 replicas)"
    return 0
  fi
  say "EQUAL_$name: FAIL (${comparison:-comparison exit $rc}; see $log)"
  return 1
}

sanitize() {
  local binary="$1" log="$LOGDIR/memcheck.log" status summary reason
  progress "compute-sanitizer memcheck on sbmc_run g2"
  timeout -k 10 "$SANITIZER_TIMEOUT_S" "$SANITIZER" --tool memcheck --error-exitcode 1 \
    --report-api-errors no "$binary" --instance data/gset/G1 --algo dsb --variant g2 \
    --replicas 33 --steps 50 --dt 0.5 --no-telemetry --warmup 0 2>&1 | tee "$log" >&2
  status=${PIPESTATUS[0]}
  summary=$(grep -E 'ERROR SUMMARY: [0-9]+ error' "$log" | tail -n 1 | sed 's/^=* *//')
  reason=$(grep -m 1 -o -E 'Failed to initialize WDDM debugger interface|Device not supported' "$log")
  if [ -n "$reason" ]; then
    say "SANITIZER: NOT_ATTACHED (exit $status; $reason; see $log)"
    return 1
  fi
  if [ "$status" -eq 0 ] && [ "$summary" = 'ERROR SUMMARY: 0 errors' ] &&
    grep -q '^rep 0: ' "$log"; then
    say "SANITIZER: ATTACHED_CLEAN (exit 0; $summary; app rep 0)"
    return 0
  fi
  say "SANITIZER: ERRORS (exit $status; ${summary:-no summary}; see $log)"
  return 1
}

MEASURE_FAILURES=0
measure() {
  local label="$1" csv="$2" tag="$3" name="$4" r="$5" k="$6" status
  local log="$LOGDIR/$1.log"
  shift 6
  progress "measurement $label"
  # Preserve the merged log live; the algorithm prefix occurs only on stderr.
  "${F10R2_RUN:-build/cuda/apps/sbmc_run}" --algo dsb --warmup 1 --target none \
    --notes "$NOTES" --tag "$tag" --out "$csv" --name "$name" --replicas "$r" \
    "$@" 2>&1 | tee "$log" >&2
  status=${PIPESTATUS[0]}
  if [ "$k" != - ]; then
    local line
    while IFS= read -r line; do
      printf '%s %s R=%s K=%s %s\n' "$tag" "$name" "$r" "$k" "$line" >>"$OUT/algorithms.txt"
    done < <(grep '^sbmc_run: g2 call=' "$log")
  fi
  if [ "$status" -ne 0 ]; then
    MEASURE_FAILURES=$((MEASURE_FAILURES + 1))
    say "  | $label exit $status; see $log"
  fi
}

measure_all() {
  local runs="$OUT/runs.csv" steps="$OUT/steps.csv" lt1="$OUT/lt1.csv" variant r k
  local extra=()
  : >"$OUT/algorithms.txt"
  for variant in g2 g1 c1; do
    extra=(); k=-
    if [ "$variant" = c1 ]; then extra=(--threads 16); fi
    if [ "$variant" = g2 ]; then k=8; fi
    measure "i_G1_$variant" "$runs" f10r2_i G1 1024 "$k" --instance data/gset/G1 \
      --variant "$variant" --reps 5 --steps 2000 --dt auto --dt-factor 0.5 --c0 lambda "${extra[@]}"
  done
  for variant in g2 g1 c1; do
    extra=(); k=-
    if [ "$variant" = c1 ]; then extra=(--threads 16); fi
    if [ "$variant" = g2 ]; then k=8; fi
    measure "i_K2000_$variant" "$runs" f10r2_i K2000 1024 "$k" \
      --instance data/raw/k2000/WK2000_1.rud --variant "$variant" --reps 5 --steps 200 \
      --dt auto --c0 lambda "${extra[@]}"
  done
  for ((r=1; r<=2048; r*=2)); do
    for variant in g2 g1; do
      k=-; if [ "$variant" = g2 ]; then k=8; fi
      measure "ii_dense_${variant}_R$r" "$steps" f10r2_ii dense_n20000_s1 "$r" "$k" \
        --dense 20000 --instance-seed 1 --variant "$variant" --reps 3 --steps 20 --dt 1.25 --c0 auto
    done
    for variant in g2 g1; do
      k=-; if [ "$variant" = g2 ]; then k=8; fi
      measure "ii_G81_${variant}_R$r" "$steps" f10r2_ii G81 "$r" "$k" \
        --instance data/gset/G81 --variant "$variant" --reps 3 --steps 20 --dt 0.5 --c0 auto
    done
  done
  for ((r=1; r<=2048; r*=2)); do
    measure "iii_dense_R$r" "$lt1" f10r2_iii dense_n20000_s1 "$r" 1 \
      --dense 20000 --instance-seed 1 --variant g2 --lt-candidates 1 \
      --reps 3 --steps 20 --dt 1.25 --c0 auto
  done
  local counts run_rows step_rows lt_rows status
  counts=$("$PY" -B - "$runs" "$steps" "$lt1" <<'PY'
import csv
import sys
from pathlib import Path
sys.path.insert(0, str(Path('python').resolve()))
from sbmc_tts import RESULTS_COLUMNS_2
counts = []
for path in sys.argv[1:]:
    try:
        with open(path, newline='', encoding='utf-8') as source:
            reader = csv.DictReader(source)
            if reader.fieldnames != RESULTS_COLUMNS_2:
                raise ValueError('wrong header')
            rows = list(reader)
            if any(None in row or None in row.values() for row in rows):
                raise ValueError('malformed row')
            counts.append(len(rows))
    except (OSError, ValueError, csv.Error) as exc:
        print(f'{path}: {exc}', file=sys.stderr)
        counts.append(-1)
print(*counts)
PY
  )
  status=$?
  read -r run_rows step_rows lt_rows <<<"$counts"
  if [ "$status" -eq 0 ] && [ "${run_rows:-0}" -eq 30 ] && [ "${step_rows:-0}" -eq 144 ] &&
    [ "${lt_rows:-0}" -eq 36 ] &&
    [ "$MEASURE_FAILURES" -eq 0 ]; then
    say "MEASURE: PASS (runs $run_rows/30, steps $step_rows/144, lt1 $lt_rows/36; nonzero exits $MEASURE_FAILURES)"
    return 0
  fi
  say "MEASURE: FAIL (runs ${run_rows:-0}/30, steps ${step_rows:-0}/144, lt1 ${lt_rows:-0}/36; nonzero exits $MEASURE_FAILURES)"
  return 1
}

algorithms() {
  local info status
  info=$("$PY" -B - "$OUT/algorithms.txt" <<'PYCODE'
import re
import sys
from collections import defaultdict
from pathlib import Path
path = Path(sys.argv[1])
pattern = re.compile(r'(\S+) (\S+) R=(\d+) K=(\d+) sbmc_run: g2 call=(\d+) '
                     r'replicas=(\d+) candidates=(\d+) chosen=(\d+) tuning_ms=(\d+\.\d{3}) '
                     r'algorithm=(.+)')
expected = {("f10r2_i", name, 1024, 8): 6 for name in ("G1", "K2000")}
for r in (2**i for i in range(12)):
    for name in ("dense_n20000_s1", "G81"):
        expected["f10r2_ii", name, r, 8] = 4
    expected["f10r2_iii", "dense_n20000_s1", r, 1] = 4
try:
    groups = defaultdict(list)
    for i, line in enumerate(path.read_text().splitlines(), 1):
        match = pattern.fullmatch(line)
        if not match:
            raise ValueError(f'line {i}: malformed report')
        tag, name = match.groups()[:2]
        r, k, call, replicas, count, chosen = map(int, match.groups()[2:8])
        key = tag, name, r, k
        if (key not in expected or r != replicas or not 1 <= count <= k
                or not 0 <= chosen < count or call != len(groups[key]) + 1):
            raise ValueError(f'line {i}: invalid report')
        groups[key].append(match.group(10))
    if {key: len(rows) for key, rows in groups.items()} != expected:
        raise ValueError('incomplete algorithm reports')
    mixed = [f'{tag}/{name}/R={r}/K={k}' for (tag, name, r, k), rows in groups.items()
             if len(set(rows[1:])) > 1]
    print(f'{sum(map(len, groups.values()))} lines; varied algorithms: {", ".join(mixed) or "none"}')
except (OSError, ValueError) as exc:
    print(exc)
    sys.exit(1)
PYCODE
  )
  status=$?
  if [ "$status" -eq 0 ]; then
    say "ALGORITHMS: PASS ($info)"
    return 0
  fi
  say "ALGORITHMS: FAIL ($info)"
  return 1
}

run_all() {
  local start_all i ok=1
  start_all=$(date +%s)
  checks
  local strict="${F10R2_RUN_STRICT:-build/cuda-strict/apps/sbmc_run}"
  local prod="${F10R2_RUN:-build/cuda/apps/sbmc_run}"
  mkdir -p "$LOGDIR" "$OUT" || stop "cannot create $LOGDIR or $OUT"
  find "$LOGDIR" -maxdepth 1 -type f -delete || stop "cannot clear logs"
  rm -f -- "$OUT"/equal_*.csv "$OUT"/runs.csv "$OUT"/steps.csv "$OUT"/lt1.csv "$OUT"/algorithms.txt \
    "$OUT"/g2_runs_summary.csv "$OUT"/g2_steps_summary.csv "$OUT"/analysis.txt \
    "$OUT"/plots/steps_vs_r.png "$OUT"/plots/per_replica_vs_r.png \
    "$OUT"/plots/roofline.png "$OUT"/plots/lt_candidates.png \
    "$OUT"/summary.txt "$OUT"/build_summary.txt || stop "cannot clear previous outputs"
  OUT_READY=1
  header
  say "MODES: PASS"
  printf 'toolchain cmake=%s ninja=%s gcc=%s nvcc=%s toolkit_root=%s\n' \
    "$(cmake --version | sed -n 's/^cmake version //p')" "$(ninja --version)" \
    "$(g++ -dumpfullversion)" "$NVCC_BUILD" "$TOOLKIT_ROOT" >"$OUT/build_summary.txt"
  for i in "${!PRESETS[@]}"; do
    build_preset "${PRESETS[$i]}" "${EXPECTED_TESTS[$i]}"
    [ "$BUILD_VERDICT" = PASS ] || ok=0
  done
  [ "$ok" -eq 1 ] || stop "build or ctest failed; no measurements"
  [ -x "$strict" ] && [ -x "$prod" ] || stop "sbmc_run of CUDA builds missing"
  equal G1 data/gset/G1 200 --dt auto --dt-factor 0.5 --c0 lambda || ok=0
  equal K2000 data/raw/k2000/WK2000_1.rud 50 --dt auto --c0 lambda || ok=0
  sanitize "$prod" || ok=0
  [ "$ok" -eq 1 ] || stop "strict equality or memcheck failed; no measurements"
  measure_all || ok=0
  algorithms || ok=0
  progress "analysis"
  "$PY" -B python/sbmc_g2.py analyze --runs "$OUT/runs.csv" --steps "$OUT/steps.csv" \
    --lt1 "$OUT/lt1.csv" --layout results/f08/layout/layout_steps.csv \
    --roofs results/f08/layout/roofs.csv --out "$OUT" 2>&1 | tee "$LOGDIR/analysis.log" >&2
  if [ "${PIPESTATUS[0]}" -eq 0 ] && [ -f "$OUT/analysis.txt" ]; then
    while IFS= read -r line; do say "$line"; done <"$OUT/analysis.txt"
  else
    say "ANALYSIS: FAIL (see $LOGDIR/analysis.log)"
    ok=0
  fi
  git_status_line
  [ "$GIT_OK" -eq 1 ] || ok=0
  local verdict=FAIL
  [ "$ok" -ne 1 ] || verdict=PASS
  say "F10R2_VERDICT: $verdict (total $(($(date +%s) - start_all)) s; full logs: $LOGDIR/)"
  emit_summary
  [ "$ok" -eq 1 ]
}

trap 'exit 130' INT TERM
if [ "$#" -ne 1 ] || [ -z "${1//[[:space:]]/}" ] || [[ "$1" == *$'\n'* || "$1" == *$'\r'* || "$1" == *"<"* || "$1" == *">"* ]]; then
  echo 'usage: bash scripts/laptop/f10r2.sh "NOTES" (one nonempty line without angle brackets)' >&2
  exit 2
fi
NOTES=$1
run_all
