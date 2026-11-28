#!/usr/bin/env bash
# F08-R2 on the laptop: the base of the GPU code and the microbenchmarks of sbmc_bench (phase 08,
# part 2 of 3; E4, first part: the roofs of the roofline). Run from WSL, in the root of the
# repository, branch fase-08 with the commit of F08-R2:
#
#   bash scripts/laptop/f08r2.sh run "$NOTES"
#       1. checks (as scripts/laptop/f08r1.sh); 2. build from scratch (rm -rf build/<preset>)
#       and ctest of cpu-strict, cpu, cuda-strict and cuda (33, 33, 43, 43 tests, none skipped,
#       no warning); 3. the compute-sanitizer of the toolkit with --error-exitcode 1: memcheck on
#       test_gpu_base (with --report-api-errors no: the test provokes CUDA errors on purpose),
#       memcheck on sbmc_bench all --quick --no-telemetry, racecheck on sbmc_bench compute
#       --quick --no-telemetry (no child process under the sanitizer); 4. the measurement,
#       build/cuda/apps/sbmc_bench all --round k --notes "$NOTES" --out
#       results/f08/micro/micro_laptop.csv for k = 1, 2, 3, with 30 s of pause between the rounds;
#       5. the summary, with the median over the three rounds of the points shown.
#
# Outputs in results/f08/micro/ (micro_laptop.csv, build_summary.txt, sanitizer_<case>.txt,
# summary.txt; the files of an earlier run are removed first), full logs in ~/sbmc_logs/f08r2/.
# The terminal gets a summary of about 20 lines (save it with tee), the same as
# results/f08/micro/summary.txt. F08R2_VERDICT is PASS when the four builds pass, the three
# sanitizer cases are ATTACHED_CLEAN, the three rounds exit with 0 with 87 rows each and no check
# FAIL, and git status shows changes only in results/f08/micro/. A problem that makes the rest
# meaningless stops the script with "STOP: <reason>". Exit status: 0 with F08R2_VERDICT PASS, 1
# otherwise, 2 for a wrong command line, 130 when interrupted.
#
# Only for the test of the script in the sandbox (never on the laptop): F08R2_PRESETS and
# F08R2_EXPECTED_TESTS (empty: no build), F08R2_SANITIZER, F08R2_BENCH, F08R2_GPU_BASE (paths)
# and F08R2_PAUSE_S replace the values below.
set -u
export LC_ALL=C

OUT=results/f08/micro
CSV="$OUT/micro_laptop.csv"
LOGDIR="$HOME/sbmc_logs/f08r2"
read -r -a PRESETS <<<"${F08R2_PRESETS-cpu-strict cpu cuda-strict cuda}"
read -r -a EXPECTED_TESTS <<<"${F08R2_EXPECTED_TESTS-33 33 43 43}"
GPU_PRESET=cuda
NVCC_BUILD=V13.4.92
ROUNDS=3
PAUSE_S="${F08R2_PAUSE_S-30}"
ROWS_PER_ROUND=87  # all: bandwidth 11 sizes x 4, pcie 9 sizes x 4, compute 5, launch 2
SANITIZER_TIMEOUT_S=1800
BENCH_TIMEOUT_S=3600
# References of the summary (F08-R1): 96-bit bus at 8001 MHz; PCIe 4.0 x8.
DRAM_NOMINAL_GBPS=192
PCIE_NOMINAL_GBPS=15.75
PY=.venv/bin/python

MODE=""
BRANCH=""
TOOLKIT_ROOT=""
BUILD_VERDICT=""
SANITIZER_VERDICT=""
GIT_OK=0
OUT_READY=0
SUMMARY=()

# say WORDS...: one line of the summary (the words joined by spaces), on the terminal and in
# summary.txt.
say() {
  local line="$*"
  printf '%s\n' "$line"
  SUMMARY+=("$line")
}

write_summary() {
  printf '%s\n' "${SUMMARY[@]}" >"$OUT/summary.txt"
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
  say "F08R2_VERDICT: FAIL (stopped; full logs: $LOGDIR/)"
  if [ "$OUT_READY" -eq 1 ]; then
    write_summary
  fi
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
  say "F08R2 $(date -u +%Y-%m-%dT%H:%M:%SZ) mode=$MODE branch=$BRANCH commit=$commit" \
    "cpu=\"$cpu\" nproc=$(nproc) OMP=${omp:-none}"
}

# 1. Checks, as in scripts/laptop/f08r1.sh.
checks() {
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f scripts/laptop/f08r2.sh ]; } ||
    stop "not in the root of the repository (F08-R2 applied?)"
  BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)
  [ "$BRANCH" = fase-08 ] || stop "branch ${BRANCH:-unknown}: the procedure runs on fase-08"
  local outside
  outside=$(git status --porcelain --untracked-files=all | grep -v -E '^.. results/' |
    cut -c4- | head -n 3 | paste -sd ' ' -)
  [ -z "$outside" ] || stop "changes outside results/, commit them first: $outside"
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
    stop "F08R2_PRESETS and F08R2_EXPECTED_TESTS have different lengths"
}

# 2. build_preset PRESET EXPECTED: build from scratch and ctest, as in f08r1.sh; one BUILD line
# (more on a failure); sets BUILD_VERDICT.
build_preset() {
  local preset="$1" expected="$2" base="$LOGDIR/$1" start seconds
  local configure=- build=- tests=- log warnings total failed skipped passed verdict
  case "$preset" in
    '' | *[!a-z0-9-]*) stop "invalid preset name '$preset'" ;;
  esac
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

# 3. sanitize CASE TOOL COMMAND...: compute-sanitizer --tool TOOL --error-exitcode 1 [extra
# options before --] on COMMAND; one SANITIZER line; sets SANITIZER_VERDICT. ATTACHED_CLEAN: exit
# status 0 and a summary without errors ("ERROR SUMMARY: 0 errors"; for racecheck also
# "RACECHECK SUMMARY: 0 hazards"); NOT_ATTACHED: the debugger interface is not available;
# ERRORS: any other case.
sanitize() {
  local name="$1" file="$OUT/sanitizer_$1.txt" status reason app
  shift
  if [ ! -x "$SANITIZER" ]; then
    printf '%s missing\n' "$SANITIZER" >"$file"
    SANITIZER_VERDICT=ERRORS
    say "SANITIZER_$name: ERRORS ($SANITIZER missing)"
    return
  fi
  printf '$ %s %s\n' "$SANITIZER" "$*" >"$file"
  timeout -k 10 "$SANITIZER_TIMEOUT_S" "$SANITIZER" "$@" >>"$file" 2>&1
  status=$?
  printf 'exit %d\n' "$status" >>"$file"
  app=$(grep -m 1 -o -E 'GPU_BASE_VERDICT: [A-Z]+|BENCH_DONE .*' "$file" | cut -c1-60)
  reason=$(grep -m 1 -o -E 'Failed to initialize WDDM debugger interface|Device not supported' \
    "$file")
  if [ -n "$reason" ]; then
    SANITIZER_VERDICT=NOT_ATTACHED
    say "SANITIZER_$name: NOT_ATTACHED (exit $status: $reason)"
  elif [ "$status" -eq 0 ] && grep -q -E 'ERROR SUMMARY: 0 errors|RACECHECK SUMMARY: 0 hazards' \
    "$file"; then
    SANITIZER_VERDICT=ATTACHED_CLEAN
    say "SANITIZER_$name: ATTACHED_CLEAN ($(grep -m 1 -o -E \
      'ERROR SUMMARY: 0 errors|RACECHECK SUMMARY: 0 hazards' "$file"); ${app:-no verdict line})"
  else
    SANITIZER_VERDICT=ERRORS
    if [ "$status" -eq 124 ] || [ "$status" -eq 137 ]; then
      reason="timeout after $SANITIZER_TIMEOUT_S s"
    else
      reason=$(grep -m 1 -E 'Error|ERROR|SUMMARY' "$file" | sed 's/^=* *//' | cut -c1-100)
    fi
    say "SANITIZER_$name: ERRORS (exit $status: ${reason:-see $file}; ${app:-no verdict line})"
  fi
}

# 5. The summary of the measurement from the CSV: first line "COUNTS <rows> <fail> <rows of
# round 1>,<2>,<3>", then the lines of the summary (medians over the rounds).
summarize_csv() {
  "$PY" -I - "$CSV" "$ROUNDS" "$DRAM_NOMINAL_GBPS" "$PCIE_NOMINAL_GBPS" <<'PY'
import csv
import statistics
import sys

path, rounds, dram, pcie = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
with open(path, newline="") as handle:
    rows = list(csv.DictReader(handle))
MIB = 1 << 20


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def median(kernel, column, size=None):
    values = [number(r[column]) for r in rows if r["kernel"] == kernel
              and (size is None or r["size_bytes"] == str(size))]
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def show(value, digits=1, scale=1.0):
    return "N/A" if value is None else f"{value * scale:.{digits}f}"


def percent(value, reference):
    return "N/A" if value is None else f"{100.0 * value / reference:.0f}%"


per_round = [sum(1 for r in rows if r["round"] == str(k)) for k in range(1, rounds + 1)]
fails = sum(1 for r in rows if r["check"] != "PASS")
print(f"COUNTS {len(rows)} {fails} {','.join(str(n) for n in per_round)}")

read, copy = median("read", "gbps", 1024 * MIB), median("copy", "gbps", 1024 * MIB)
print(f"BW_DRAM: read {show(read)} GB/s ({percent(read, dram)} of {dram:g}), copy {show(copy)} "
      f"GB/s ({percent(copy, dram)}) at 1024 MiB")
print(f"BW_L2: read {show(median('read', 'gbps', 8 * MIB))} GB/s, copy "
      f"{show(median('copy', 'gbps', 8 * MIB))} GB/s at 8 MiB")
h2d, d2h = median("h2d_pinned", "gbps", 256 * MIB), median("d2h_pinned", "gbps", 256 * MIB)
print(f"PCIE: pinned H2D {show(h2d, 2)} GB/s ({percent(h2d, pcie)} of {pcie:g}), D2H "
      f"{show(d2h, 2)} GB/s ({percent(d2h, pcie)}); pageable H2D "
      f"{show(median('h2d_pageable', 'gbps', 256 * MIB), 2)}, D2H "
      f"{show(median('d2h_pageable', 'gbps', 256 * MIB), 2)} GB/s at 256 MiB")
for kernel, unit in (("ffma", "TFLOPS"), ("dp4a", "TOPS"), ("popc", "TOPS eq."),
                     ("imma", "TOPS"), ("hmma", "TFLOPS")):
    gops = median(kernel, "gops")
    per_clock = median(kernel, "ops_per_clk_sm")
    extra = ""
    if kernel == "popc":
        extra = (f" = {show(gops, 1, 1.0 / 64.0)} Gword/s, "
                 f"{show(per_clock, 2, 1.0 / 64.0)} words/clk/SM")
    print(f"{kernel.upper()}: {show(gops, 2, 1e-3)} {unit}{extra}, kernel "
          f"{show(median(kernel, 'sm_clock_kernel_mhz'), 0)} MHz, {show(per_clock, 1)} "
          f"ops/clk/SM, sampler {show(median(kernel, 'sm_clock_avg_mhz'), 0)} MHz")
latency = median("launch_latency", "t_median_ms")
batch = median("launch_batch_10000", "t_median_ms")
print(f"LAUNCH: latency {show(latency, 2, 1000.0)} us (launch + synchronize), "
      f"{show(batch, 2, 1000.0 / 10000.0)} us per launch in a batch of 10000")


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
  SANITIZER="${F08R2_SANITIZER:-$TOOLKIT_ROOT/bin/compute-sanitizer}"
  BENCH="${F08R2_BENCH:-build/$GPU_PRESET/apps/sbmc_bench}"
  GPU_BASE="${F08R2_GPU_BASE:-build/$GPU_PRESET/tests/gpu/test_gpu_base}"
  mkdir -p "$LOGDIR" "$OUT" || stop "cannot create $LOGDIR or $OUT"
  find "$LOGDIR" -maxdepth 1 -type f -delete
  rm -f -- "$CSV" "$OUT/build_summary.txt" "$OUT"/sanitizer_*.txt "$OUT/summary.txt"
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
  sanitize memcheck_sbmc_bench_all --tool memcheck --error-exitcode 1 "$BENCH" all --quick \
    --no-telemetry
  [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || sanitizers_ok=0
  sanitize racecheck_sbmc_bench_compute --tool racecheck --error-exitcode 1 "$BENCH" compute \
    --quick --no-telemetry
  [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || sanitizers_ok=0

  # 4. Measurement: three rounds.
  local k status statuses="" start_bench
  start_bench=$(date +%s)
  for ((k = 1; k <= ROUNDS; k++)); do
    if [ "$k" -gt 1 ] && [ "$PAUSE_S" -gt 0 ]; then
      sleep "$PAUSE_S"
    fi
    timeout -k 30 "$BENCH_TIMEOUT_S" "$BENCH" all --round "$k" --notes "$notes" --out "$CSV" \
      >"$LOGDIR/bench_round_$k.log" 2>&1
    status=$?
    statuses+="${statuses:+,}$status"
  done
  local bench_seconds=$(($(date +%s) - start_bench))

  # 5. Summary.
  local bench_ok=0 lines counts rows=0 fails=0 per_round="-" line
  if [ -s "$CSV" ] && lines=$(summarize_csv 2>"$LOGDIR/summary_python.log"); then
    counts=$(printf '%s\n' "$lines" | head -n 1)
    read -r _ rows fails per_round <<<"$counts"
    local expected_rows="" expected_statuses=""
    for ((k = 1; k <= ROUNDS; k++)); do
      expected_rows+="${expected_rows:+,}$ROWS_PER_ROUND"
      expected_statuses+="${expected_statuses:+,}0"
    done
    if [ "$statuses" = "$expected_statuses" ] && [ "$per_round" = "$expected_rows" ] &&
      [ "$fails" -eq 0 ]; then
      bench_ok=1
    fi
    say "BENCH: $([ "$bench_ok" -eq 1 ] && echo PASS || echo FAIL) ($rows rows, per round" \
      "$per_round of $ROWS_PER_ROUND; check FAIL $fails; exits $statuses; $bench_seconds s)"
    while IFS= read -r line; do
      say "$line"
    done < <(printf '%s\n' "$lines" | tail -n +2)
  else
    say "BENCH: FAIL (no rows or summary failed; exits $statuses; $bench_seconds s)"
    say "  see: $LOGDIR/bench_round_1.log"
    while IFS= read -r line; do
      say "  | $line"
    done < <(tail -n 3 "$LOGDIR/bench_round_1.log" 2>/dev/null | cut -c1-150)
  fi
  git_status_line
  local verdict=FAIL
  if [ "$builds_ok" -eq 1 ] && [ "$sanitizers_ok" -eq 1 ] && [ "$bench_ok" -eq 1 ] &&
    [ "$GIT_OK" -eq 1 ]; then
    verdict=PASS
  fi
  say "F08R2_VERDICT: $verdict (total $(($(date +%s) - start_all)) s; full logs: $LOGDIR/)"
  write_summary
  [ "$verdict" = PASS ]
}

trap 'exit 130' INT TERM

case "${1:-}" in
  run)
    MODE=run
    run_command "${2:-}"
    ;;
  *)
    echo "usage: bash scripts/laptop/f08r2.sh run \"\$NOTES\"" >&2
    exit 2
    ;;
esac
