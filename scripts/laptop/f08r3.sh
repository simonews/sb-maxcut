#!/usr/bin/env bash
# F08-R3 on the laptop: the N x R layout microbenchmark of sbmc_bench and its analysis with rule U5
# (phase 08, part 3 of 3; E4, first part). Run from WSL, in the root of the repository, branch
# fase-08 with the commit of F08-R3:
#
#   bash scripts/laptop/f08r3.sh run "$NOTES"
#       1. checks (as scripts/laptop/f08r2.sh, and results/f08/micro/micro_laptop.csv tracked in
#       git); 2. build from scratch (rm -rf build/<preset>) and ctest of cpu-strict, cpu,
#       cuda-strict and cuda (34, 34, 45, 45 tests, none skipped, no warning); 3. the
#       compute-sanitizer of the toolkit with --error-exitcode 1: memcheck on test_gpu_base and on
#       test_gpu_layout (with --report-api-errors no), memcheck on sbmc_bench layout --quick
#       --no-telemetry, racecheck on sbmc_bench layout --quick --no-telemetry --components
#       update,transpose,pack; 4. the measurement, build/cuda/apps/sbmc_bench layout --round k
#       --warmup-ms 200 --min-time-ms 300 --notes "$NOTES" --gset data/gset --out
#       results/f08/layout/layout_laptop.csv for k = 1, 2, 3, with 30 s of pause between the
#       rounds; 5. the analysis, .venv/bin/python -I python/sbmc_micro.py analyze with the micro
#       CSV of F08-R2, outputs in results/f08/layout/; 6. the summary.
#
# Outputs in results/f08/layout/ (layout_laptop.csv, build_summary.txt, sanitizer_<case>.txt,
# analysis.txt, the files of sbmc_micro.py: roofs.csv, layout_summary.csv, layout_steps.csv,
# plots/; summary.txt; the files of an earlier run are removed first), full logs in
# ~/sbmc_logs/f08r3/. Progress goes to stderr; stdout gets only the summary of about 20 lines
# (save it with tee), the same as results/f08/layout/summary.txt. With a failure the summary starts
# with its ": FAIL" lines, then the other error lines (": ERRORS", ": NOT_ATTACHED", "STOP",
# "  see:", "  |", ...), then the rest. F08R3_VERDICT is PASS when the four builds pass, the four
# sanitizer cases are ATTACHED_CLEAN, the three rounds exit with 0 with 648 rows each and no check
# FAIL, the analysis exits with 0, and git status shows changes only in results/f08/layout/; the
# verdict of the layout is informative. A problem that makes the rest meaningless stops the script
# with "STOP: <reason>". Exit status: 0 with F08R3_VERDICT PASS, 1 otherwise, 2 for a wrong command
# line, 130 when interrupted.
#
# Only for the test of the script in the sandbox (never on the laptop): F08R3_PRESETS and
# F08R3_EXPECTED_TESTS (empty: no build), F08R3_SANITIZER, F08R3_BENCH, F08R3_GPU_BASE,
# F08R3_GPU_LAYOUT (paths) and F08R3_PAUSE_S replace the values below.
set -u
export LC_ALL=C

OUT=results/f08/layout
CSV="$OUT/layout_laptop.csv"
MICRO_CSV=results/f08/micro/micro_laptop.csv
LOGDIR="$HOME/sbmc_logs/f08r3"
read -r -a PRESETS <<<"${F08R3_PRESETS-cpu-strict cpu cuda-strict cuda}"
read -r -a EXPECTED_TESTS <<<"${F08R3_EXPECTED_TESTS-34 34 45 45}"
GPU_PRESET=cuda
NVCC_BUILD=V13.4.92
ROUNDS=3
PAUSE_S="${F08R3_PAUSE_S-30}"
# layout: dense N 8000 and 20000 x 12 R x (5 products, 2 transposes, 2 packs) = 216; G22 and G81 x
# 12 R x 12 SpMM = 288; updates at N_pad 8000, 20000 and 2016 x 12 R x 4 = 144.
ROWS_PER_ROUND=648
SANITIZER_TIMEOUT_S=3600
BENCH_TIMEOUT_S=7200
PY=.venv/bin/python

MODE=""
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
    if [[ "$line" == *": FAIL"* ]]; then
      fail+=("$line")
    elif [[ "$line" == *": ERRORS"* || "$line" == *": NOT_ATTACHED"* || "$line" == STOP:* ||
      "$line" == "  "* ]]; then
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
  say "F08R3_VERDICT: FAIL (stopped; full logs: $LOGDIR/)"
  emit_summary
  exit 1
}

# first_errors LOG: up to 3 lines of LOG that name an error or a failed test.
first_errors() {
  grep -m 3 -E 'error|Error|FAILED|\*\*\*Failed|\*\*\*Exception|\*\*\*Timeout' "$1" |
    cut -c1-150
}

header() {
  local omp cpu commit
  omp=$(env | grep '^OMP_' | sort | tr '\n' ' ')
  omp=${omp% }
  cpu=$(sed -n 's/^model name[[:space:]]*:[[:space:]]*//p' /proc/cpuinfo | head -n 1)
  commit=$(git rev-parse --short HEAD)
  say "F08R3 $(date -u +%Y-%m-%dT%H:%M:%SZ) mode=$MODE branch=$BRANCH commit=$commit" \
    "cpu=\"$cpu\" nproc=$(nproc) OMP=${omp:-none}"
}

# 1. Checks, as in scripts/laptop/f08r2.sh, and the micro CSV of F08-R2 tracked in git.
checks() {
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f scripts/laptop/f08r3.sh ]; } ||
    stop "not in the root of the repository (F08-R3 applied?)"
  BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)
  [ "$BRANCH" = fase-08 ] || stop "branch ${BRANCH:-unknown}: the procedure runs on fase-08"
  local outside
  outside=$(git status --porcelain --untracked-files=all | grep -v -E '^.. results/' |
    cut -c4- | head -n 3 | paste -sd ' ' -)
  [ -z "$outside" ] || stop "changes outside results/, commit them first: $outside"
  git ls-files --error-unmatch "$MICRO_CSV" >/dev/null 2>&1 ||
    stop "$MICRO_CSV is not tracked in git: commit the results of F08-R2 first"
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
  for tool in cmake ctest ninja g++ git rsync unzip zip timeout; do
    command -v "$tool" >/dev/null 2>&1 || stop "missing prerequisite: $tool"
  done
  if ! "$PY" -c 'import numpy, matplotlib' >/dev/null 2>&1; then
    stop "NumPy or matplotlib missing in .venv: run scripts/setup_python.sh"
  fi
  [ -f data/raw/k2000/WK2000_1.rud ] ||
    stop "data/raw/k2000/WK2000_1.rud missing: run scripts/fetch_data.sh --k2000"
  [ "${#PRESETS[@]}" -eq "${#EXPECTED_TESTS[@]}" ] ||
    stop "F08R3_PRESETS and F08R3_EXPECTED_TESTS have different lengths"
}

# 2. build_preset PRESET EXPECTED: build from scratch and ctest, as in f08r2.sh; one BUILD line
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
  cmake --preset "$preset" >"${base}_configure.log" 2>&1
  configure=$?
  log="${base}_configure.log"
  if [ "$configure" -eq 0 ]; then
    cmake --build --preset "$preset" >"${base}_build.log" 2>&1
    build=$?
    log="${base}_build.log"
    if [ "$build" -eq 0 ]; then
      ctest --preset "$preset" >"${base}_ctest.log" 2>&1
      tests=$?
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

# 3. sanitize CASE COMMAND...: compute-sanitizer COMMAND (--tool, --error-exitcode 1 and the other
# options first); one SANITIZER line with three separate fields: the exit status, the summary line
# of the sanitizer (ERROR SUMMARY, or RACECHECK SUMMARY for racecheck) and the verdict line of the
# application; sets SANITIZER_VERDICT. ATTACHED_CLEAN: exit status 0 and "ERROR SUMMARY: 0 errors"
# (racecheck: "RACECHECK SUMMARY: 0 hazards"); NOT_ATTACHED: the debugger interface is not
# available; ERRORS: any other case.
sanitize() {
  local name="$1" file="$OUT/sanitizer_$1.txt" status reason app summary clean
  shift
  progress "compute-sanitizer $name"
  if [ ! -x "$SANITIZER" ]; then
    printf '%s missing\n' "$SANITIZER" >"$file"
    SANITIZER_VERDICT=ERRORS
    say "SANITIZER_$name: ERRORS (exit -; $SANITIZER missing; app -)"
    return
  fi
  printf '$ %s %s\n' "$SANITIZER" "$*" >"$file"
  timeout -k 10 "$SANITIZER_TIMEOUT_S" "$SANITIZER" "$@" >>"$file" 2>&1
  status=$?
  printf 'exit %d\n' "$status" >>"$file"
  app=$(grep -m 1 -o -E 'GPU_BASE_VERDICT: [A-Z]+|GPU_LAYOUT_VERDICT: [A-Z]+|BENCH_DONE .*' \
    "$file" | cut -c1-70)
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
    say "SANITIZER_$name: NOT_ATTACHED (exit $status; $reason; app ${app:-none})"
  elif [ "$status" -eq 0 ] && [[ "$summary" == "$clean"* ]]; then
    SANITIZER_VERDICT=ATTACHED_CLEAN
    say "SANITIZER_$name: ATTACHED_CLEAN (exit 0; $summary; app ${app:-none})"
  else
    SANITIZER_VERDICT=ERRORS
    if [ "$status" -eq 124 ] || [ "$status" -eq 137 ]; then
      summary="timeout after $SANITIZER_TIMEOUT_S s"
    fi
    say "SANITIZER_$name: ERRORS (exit $status; ${summary:-no summary line}; app ${app:-none})"
    say "  see: $file"
  fi
}

# 6. The summary of the measurement from the layout and micro CSV files: first line "COUNTS
# <rows> <fail> <unsupported> <rows of round 1>,<2>,<3>", then the PRODUCTS and TELEMETRY lines
# (medians over the rounds).
summarize_csv() {
  "$PY" -I - "$CSV" "$MICRO_CSV" "$ROUNDS" <<'PY'
import csv
import statistics
import sys

path, micro_path, rounds = sys.argv[1], sys.argv[2], int(sys.argv[3])
with open(path, newline="") as handle:
    rows = list(csv.DictReader(handle))
with open(micro_path, newline="") as handle:
    micro = list(csv.DictReader(handle))


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def show(value, digits=1, scale=1.0):
    return "N/A" if value is None else f"{value * scale:.{digits}f}"


per_round = [sum(1 for r in rows if r["round"] == str(k)) for k in range(1, rounds + 1)]
fails = sum(1 for r in rows if r["check"] == "FAIL")
unsupported = sum(1 for r in rows if r["check"] == "UNSUPPORTED")
print(f"COUNTS {len(rows)} {fails} {unsupported} {','.join(str(n) for n in per_round)}")

roof = {k: median(number(r["gops"]) for r in micro if r["bench"] == "compute"
                  and r["kernel"] == k) for k in ("ffma", "imma")}


def product(kernel, layout, n="20000", replicas="2048", instance="", algorithm=None):
    chosen = [r for r in rows if r["component"] == "product" and r["kernel"] == kernel
              and r["layout"] == layout and r["n"] == n and r["replicas"] == replicas
              and r["instance"] == instance
              and (algorithm is None or r["algorithm"] == algorithm)]
    if chosen and all(r["check"] == "UNSUPPORTED" for r in chosen):
        return "UNSUPPORTED", None
    return None, median(number(r["gops"]) for r in chosen if r["check"] == "PASS")


def percent_of(kernel, layout, reference, unit):
    state, gops = product(kernel, layout)
    if state:
        return f"{layout} {state}"
    share = "N/A" if gops is None or not roof[reference] else \
        f"{100.0 * gops / roof[reference]:.0f}%"
    return f"{layout} {show(gops, 2, 1e-3)} {unit} ({share} of {reference.upper()})"


parts = [f"sgemm {percent_of('sgemm', lay, 'ffma', 'TFLOPS')}" for lay in ("col", "row")]
parts += [f"lt_int8 {percent_of('lt_int8', lay, 'imma', 'TOPS')}" for lay in ("col", "row")]
best = []
for instance in sorted({r["instance"] for r in rows if r["instance"]},
                       key=lambda name: int(name[1:]) if name[1:].isdigit() else 0):
    times = {}
    for r in rows:
        if (r["instance"] == instance and r["replicas"] == "2048" and r["check"] == "PASS"
                and r["kernel"].startswith("spmm")):
            key = (r["kernel"], r["layout"], r["algorithm"])
            times.setdefault(key, []).append(number(r["t_median_ms"]))
    if times:
        key, t = min(((k, median(v)) for k, v in times.items()), key=lambda kv: kv[1])
        best.append(f"{instance} {key[0]} {key[1]} {key[2]} {show(t, 4)} ms")
    else:
        best.append(f"{instance} N/A")
print(f"PRODUCTS: N 20000, R 2048: {'; '.join(parts)}; best SpMM at R 2048: "
      f"{', '.join(best) or 'N/A'}")


def values(column):
    return [v for v in (number(r[column]) for r in rows) if v is not None]


samples = sum(int(r["samples"]) for r in rows if r["samples"])
minimum, average = values("sm_clock_min_mhz"), values("sm_clock_avg_mhz")
temperature, power = values("temp_max_c"), values("power_avg_w")
pstates = sorted({p for r in rows for p in r["pstates"].split(";") if p})
reasons = 0
for r in rows:
    if r["clock_event_reasons"]:
        reasons |= int(r["clock_event_reasons"], 16)
print(f"TELEMETRY: {samples} samples; SM clock min {show(min(minimum) if minimum else None, 0)}"
      f" / max of the means {show(max(average) if average else None, 0)} MHz; temperature max "
      f"{show(max(temperature) if temperature else None, 1)} C; power mean "
      f"{show(statistics.fmean(power) if power else None, 1)} / max "
      f"{show(max(power) if power else None, 1)} W; pstates {';'.join(pstates) or 'N/A'}; "
      f"clock_event_reasons 0x{reasons:016x}")
PY
}

# The LAYOUT_FAMILY lines of the analysis: for every family the dimension with the largest loss
# of either layout (max of max_loss_col and max_loss_row).
worst_families() {
  "$PY" -I - "$1" <<'PY'
import sys

worst = {}
for line in open(sys.argv[1], encoding="utf-8"):
    words = line.split()
    if len(words) != 5 or words[0] != "LAYOUT_FAMILY":
        continue
    losses = []
    for word in words[3:]:
        text = word.split("=", 1)[1].split("%", 1)[0]
        losses.append(float("inf") if text == "inf" else float(text))
    family = words[1]
    if family not in worst or max(losses) > worst[family][0]:
        worst[family] = (max(losses), line.strip())
for family in ("dense_fp32", "dense_int8", "sparse_fp32", "sparse_int8"):
    print(worst[family][1] if family in worst else f"LAYOUT_FAMILY {family}: N/A")
PY
}

# first_failed_round STATUSES: the first round (1, 2, ...) of the comma-separated exit statuses
# that is not 0; 1 when they are all 0.
first_failed_round() {
  local k=1 status
  local -a all
  IFS=, read -r -a all <<<"$1"
  for status in "${all[@]}"; do
    if [ "$status" != 0 ]; then
      printf '%s' "$k"
      return
    fi
    k=$((k + 1))
  done
  printf '1'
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

run_command() {
  local notes="$1" start_all
  start_all=$(date +%s)
  [ -n "$notes" ] || stop "NOTES is empty: set it first, on a line of its own"
  case "$notes" in *$'\n'* | *$'\r'*) stop "NOTES must be a single line" ;; esac

  # 1. Checks.
  checks
  SANITIZER="${F08R3_SANITIZER:-$TOOLKIT_ROOT/bin/compute-sanitizer}"
  BENCH="${F08R3_BENCH:-build/$GPU_PRESET/apps/sbmc_bench}"
  GPU_BASE="${F08R3_GPU_BASE:-build/$GPU_PRESET/tests/gpu/test_gpu_base}"
  GPU_LAYOUT="${F08R3_GPU_LAYOUT:-build/$GPU_PRESET/tests/gpu/test_gpu_layout}"
  mkdir -p "$LOGDIR" "$OUT" || stop "cannot create $LOGDIR or $OUT"
  find "$LOGDIR" -maxdepth 1 -type f -delete
  rm -rf -- "$CSV" "$OUT/build_summary.txt" "$OUT"/sanitizer_*.txt "$OUT/summary.txt" \
    "$OUT/analysis.txt" "$OUT/roofs.csv" "$OUT/layout_summary.csv" "$OUT/layout_steps.csv" \
    "$OUT/plots"
  OUT_READY=1
  header
  say "NOTES: $notes"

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
  [ -x "$BENCH" ] || stop "$BENCH missing: the build of $GPU_PRESET failed"

  # 3. compute-sanitizer.
  local sanitizers_ok=1
  sanitize memcheck_test_gpu_base --tool memcheck --error-exitcode 1 --report-api-errors no \
    "$GPU_BASE"
  [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || sanitizers_ok=0
  sanitize memcheck_test_gpu_layout --tool memcheck --error-exitcode 1 --report-api-errors no \
    "$GPU_LAYOUT"
  [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || sanitizers_ok=0
  sanitize memcheck_sbmc_bench_layout --tool memcheck --error-exitcode 1 "$BENCH" layout \
    --quick --no-telemetry
  [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || sanitizers_ok=0
  sanitize racecheck_sbmc_bench_layout --tool racecheck --error-exitcode 1 "$BENCH" layout \
    --quick --no-telemetry --components update,transpose,pack
  [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || sanitizers_ok=0

  # 4. Measurement: three rounds.
  local k status statuses="" start_bench
  start_bench=$(date +%s)
  for ((k = 1; k <= ROUNDS; k++)); do
    if [ "$k" -gt 1 ] && [ "$PAUSE_S" -gt 0 ]; then
      progress "pause of $PAUSE_S s"
      sleep "$PAUSE_S"
    fi
    progress "sbmc_bench layout, round $k of $ROUNDS"
    timeout -k 30 "$BENCH_TIMEOUT_S" "$BENCH" layout --round "$k" --warmup-ms 200 \
      --min-time-ms 300 --notes "$notes" --gset data/gset --out "$CSV" \
      >"$LOGDIR/bench_round_$k.log" 2>&1
    status=$?
    statuses+="${statuses:+,}$status"
  done
  local bench_seconds=$(($(date +%s) - start_bench))

  # 5. Analysis.
  progress "analysis (python/sbmc_micro.py)"
  local analysis=- analysis_log="$OUT/analysis.txt"
  if [ -s "$CSV" ]; then
    "$PY" -I python/sbmc_micro.py analyze --micro "$MICRO_CSV" --layout "$CSV" --out "$OUT" \
      >"$analysis_log" 2>&1
    analysis=$?
  else
    printf 'no layout CSV\n' >"$analysis_log"
  fi

  # 6. Summary.
  local bench_ok=0 lines counts rows=0 fails=0 unsupported=0 per_round="-" line
  if [ -s "$CSV" ] && lines=$(summarize_csv 2>"$LOGDIR/summary_python.log"); then
    counts=$(printf '%s\n' "$lines" | head -n 1)
    read -r _ rows fails unsupported per_round <<<"$counts"
    local expected_rows="" expected_statuses=""
    for ((k = 1; k <= ROUNDS; k++)); do
      expected_rows+="${expected_rows:+,}$ROWS_PER_ROUND"
      expected_statuses+="${expected_statuses:+,}0"
    done
    if [ "$statuses" = "$expected_statuses" ] && [ "$per_round" = "$expected_rows" ] &&
      [ "$fails" -eq 0 ]; then
      bench_ok=1
    fi
    say "LAYOUT_BENCH: $([ "$bench_ok" -eq 1 ] && echo PASS || echo FAIL) ($rows rows, per" \
      "round $per_round of $ROWS_PER_ROUND; check FAIL $fails, UNSUPPORTED $unsupported;" \
      "exits $statuses; $bench_seconds s)"
    if [ "$bench_ok" -eq 0 ]; then
      say "  see: $LOGDIR/bench_round_$(first_failed_round "$statuses").log"
    fi
    while IFS= read -r line; do
      [[ "$line" == PRODUCTS:* ]] && say "$line"
    done < <(printf '%s\n' "$lines" | tail -n +2)
  else
    local failed_round
    failed_round=$(first_failed_round "$statuses")
    say "LAYOUT_BENCH: FAIL (no rows or summary failed; exits $statuses; $bench_seconds s)"
    say "  see: $LOGDIR/bench_round_$failed_round.log"
    while IFS= read -r line; do
      say "  | $line"
    done < <(tail -n 3 "$LOGDIR/bench_round_$failed_round.log" 2>/dev/null | cut -c1-150)
  fi
  local analysis_ok=0 verdict_line
  if [ "$analysis" = 0 ]; then
    analysis_ok=1
    while IFS= read -r line; do
      say "$line"
    done < <(worst_families "$analysis_log")
    verdict_line=$(grep -m 1 '^LAYOUT_VERDICT ' "$analysis_log")
    say "LAYOUT_VERDICT: ${verdict_line#LAYOUT_VERDICT } (analysis exit 0; informative," \
      "approved at the review)"
  else
    say "LAYOUT_VERDICT: FAIL (analysis exit $analysis: $(grep -m 1 '^sbmc_micro: ' \
      "$analysis_log" | cut -c1-120))"
    say "  see: $analysis_log"
  fi
  if [ -n "${lines:-}" ]; then
    while IFS= read -r line; do
      [[ "$line" == TELEMETRY:* ]] && say "$line"
    done < <(printf '%s\n' "$lines" | tail -n +2)
  fi
  git_status_line
  local verdict=FAIL
  if [ "$builds_ok" -eq 1 ] && [ "$sanitizers_ok" -eq 1 ] && [ "$bench_ok" -eq 1 ] &&
    [ "$analysis_ok" -eq 1 ] && [ "$GIT_OK" -eq 1 ]; then
    verdict=PASS
  fi
  say "F08R3_VERDICT: $verdict (total $(($(date +%s) - start_all)) s; full logs: $LOGDIR/)"
  emit_summary
  [ "$verdict" = PASS ]
}

trap 'exit 130' INT TERM

case "${1:-}" in
  run)
    MODE=run
    run_command "${2:-}"
    ;;
  *)
    echo "usage: bash scripts/laptop/f08r3.sh run \"\$NOTES\"" >&2
    exit 2
    ;;
esac
