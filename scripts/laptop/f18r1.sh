#!/usr/bin/env bash
# F18-R1: clean builds, ballistic solver, regressions, sanitizers, probes, STAT and timing.
# From the repository root on fase-18, run after committing the delivery.
# Estimate 16-22 min. F15-R1 took 867 s and F16-R4 took 844 s on this laptop.
# Allow extra time for the field references, STAT and 24 timing runs.
# stdout equals results/f18/r1/summary.txt after preflight; full logs in ~/sbmc_logs/f18r1/.
# Exit 0: PASS, 1: FAIL or STOP, 2: arguments, 130: interrupted.
set -u
export LC_ALL=C

OUT=results/f18/r1
LOGDIR="$HOME/sbmc_logs/f18r1"
PRESETS=(cpu-strict cpu cuda-strict cuda)
EXPECTED_TESTS=(42 42 61 61)
NVCC_BUILD=V13.4.92
POWER_SMI="${F18R1_POWER_SMI:-/mnt/c/Windows/system32/nvidia-smi.exe}"
MIN_POWER_W=55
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
  say "F18R1_VERDICT: FAIL (stopped; full logs: $LOGDIR/)"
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
  say "F18R1 $(date -u +%Y-%m-%dT%H:%M:%SZ) branch=$BRANCH commit=$commit cpu=\"$cpu\"" \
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
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f scripts/laptop/f18r1.sh ]; } ||
    stop "not in the root of the repository (F18-R1 applied?)"
  BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)
  [ "$BRANCH" = fase-18 ] || stop "branch ${BRANCH:-unknown}: the procedure runs on fase-18"
  local outside
  outside=$(git status --porcelain --no-renames --untracked-files=all | grep -v -E "^.. $OUT/" |
    cut -c4- | head -n 3 | paste -sd ' ' -)
  [ -z "$outside" ] || stop "the tree is not clean, commit F18-R1 first: $outside"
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
  SANITIZER="${F18R1_SANITIZER:-$TOOLKIT_ROOT/bin/compute-sanitizer}"
  [ -x "$SANITIZER" ] ||
    stop "compute-sanitizer missing in the toolkit ($SANITIZER): run scripts/setup_cuda_pypi.sh"
  local tool
  for tool in cmake ctest ninja g++ git timeout nvidia-smi awk; do
    command -v "$tool" >/dev/null 2>&1 || stop "missing prerequisite: $tool"
  done
  if ! "$PY" -I -c 'import numpy, matplotlib' >/dev/null 2>&1; then
    stop "NumPy or matplotlib missing in .venv: run scripts/setup_python.sh"
  fi
  [ -s data/gset/G1 ] || stop "missing data/gset/G1"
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
    all_passed "$counts" || verdict=FAIL
  done
  if [ "$name" = test_sb_ballistic ] || [ "$verdict" != PASS ]; then
    say "${name^^}_$preset: $verdict (${line#*: }; exit $RUN_STATUS)"
  fi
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
  timeout -k "$grace" "$limit" "$SANITIZER" "$@" 2>&1 |
    tee -a "$file" "$LOGDIR/sanitizer_$name.log" >&2
  status=${PIPESTATUS[0]}
  printf 'exit %d\n' "$status" | tee -a "$file" "$LOGDIR/sanitizer_$name.log" >/dev/null
  app=$(grep -m 1 -o -E '^SB_BALLISTIC_VERDICT: [A-Z]+|^rep 0:' "$file" | cut -c1-70)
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
  if [[ "$name" == racecheck* ]] &&
    grep -Eiq 'no (matching )?kernels? (were |was )?(launched|instrumented|matched)' "$file"; then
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
    progress "GIT_STATUS: PASS ($count entries, all in $OUT/)"
  else
    say "GIT_STATUS: FAIL (changes outside $OUT/: $outside)"
  fi
}

# Probe large operands in separate processes. A device fault must never poison the next run.
probe() {
  local name=$1 binary=$2 log="$LOGDIR/probe_$1.log" status error
  progress "probe $name"
  SBMC_BSB_PROBE=$name timeout -k 10 "$TEST_TIMEOUT_S" "$binary" >"$log" 2>&1
  status=$?
  if [ "$status" -eq 0 ] && grep -qx "PROBE_$name: OK" "$log"; then
    say "PROBE_$name: OK"
  else
    error=$(sed -e '/^[[:space:]]*$/d' -e "s/^PROBE_$name: FAULT //" "$log" | head -n 1)
    say "PROBE_$name: FAULT ${error:-exit $status}"
  fi
}

measure() {
  "$PY" -I -B - "$OUT" "$LOGDIR" "$1" "$NOTES" <<'PYTHON'
import csv
import math
from pathlib import Path
import re
import statistics as stats
import subprocess
import sys

out, logs = map(Path, sys.argv[1:3])
runner, notes = sys.argv[3:]
variants = ("g6-fp32", "g6-tf32", "g6-fp16", "g6-bf16")


def rows(path, variant, count):
    with path.open(newline="") as src:
        data = list(csv.DictReader(src))
    if len(data) != count or any(x["variant"] != variant for x in data):
        raise ValueError(f"{path}: wrong variant or row count")
    return data


def run(variant, r, stat):
    key = f"stat_{variant}" if stat else f"time_{variant}_{r}"
    print(f"... {key}", file=sys.stderr, flush=True)
    csv_path = out / (key + ".csv")
    csv_path.unlink(missing_ok=True)
    algo = "dsb" if variant in ("g1", "g2") else "bsb"
    cmd = [runner, "--variant", variant, "--algo", algo, "--replicas", str(r),
           "--seed", "1", "--target", "none", "--notes", notes, "--out", str(csv_path)]
    if variant != "c1":
        cmd += ["--no-telemetry"]
    if stat:
        per = out / (key + "_replicas.csv")
        per.unlink(missing_ok=True)
        cmd += ["--instance", "data/gset/G1", "--steps", "1000", "--dt", "auto",
                "--c0", "auto", "--eval-every", "50", "--warmup", "0", "--reps", "1",
                "--replica-out", str(per)]
    else:
        cmd += ["--dense", "20000", "--instance-seed", "1", "--steps", "20",
                "--dt", "1.25", "--c0", "auto", "--eval-every", "0",
                "--warmup", "1", "--reps", "3"]
    log = logs / (key + ".log")
    with log.open("w") as stream:
        subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=1800)
    data = rows(csv_path, variant, 1 if stat else 3)
    if stat:
        samples = rows(per, variant, r)
        if [int(x["replica"]) for x in samples] != list(range(r)):
            raise ValueError(f"{per}: wrong replica indices")
        return [int(x["best_cut"]) for x in samples]
    times = [float(x["t_run_ms"]) / 20 for x in data]
    if not all(math.isfinite(x) and x >= 0 for x in times):
        raise ValueError(f"{csv_path}: invalid time")
    algorithms = ["NN"] * 3
    if variant != "g1":
        matches = re.findall(rf"^sbmc_run: {variant} call=\d+ .* algorithm=(.+)$",
                             log.read_text(), re.M)
        if len(matches) != 4:
            raise ValueError(f"{log}: expected four algorithm reports")
        algorithms = matches[1:]
    return stats.median(times), algorithms


base = run("c1", 1024, True)
print(f"STAT_C1: INFO mean={stats.mean(base):.5f} delta=0 SE=0 (reference)")
ok = True
for v in variants:
    cuts = run(v, 1024, True)
    delta = stats.mean(cuts) - stats.mean(base)
    se = math.sqrt((stats.variance(base) + stats.variance(cuts)) / len(base))
    z = delta / se if se else (math.copysign(math.inf, delta) if delta else 0.)
    status = "INFO"
    if v == "g6-fp32":
        ok = abs(delta) <= 4 * se
        status = "PASS" if ok else "FAIL"
    print(f"STAT_{v[3:].upper()}: {status} mean={stats.mean(cuts):.5f} "
          f"delta={delta:+.5f} SE={se:.5f} delta/SE={z:+.3f}")

with (out / "timings.csv").open("w", newline="") as stream:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["variant", "R", "median_ms_per_step", "algorithm0", "algorithm1",
                     "algorithm2"])
    for r in (1, 64, 1024, 2048):
        line = []
        for v in (*variants, "g1", "g2"):
            median, alg = run(v, r, False)
            writer.writerow([v, r, median, *alg])
            choices = "|".join(dict.fromkeys(alg))
            line.append(f"{v}={median:.5f}[{choices}]")
        print(f"TIME_R{r}: INFO ms/step " + " ".join(line))
sys.exit(0 if ok else 1)
PYTHON
}

run_all() {
  local start_all
  start_all=$(date +%s)

  # 1. Checks.
  unset SBMC_BSB_PROBE
  local omp_name
  while IFS= read -r omp_name; do unset "$omp_name"; done < <(compgen -v OMP_)
  checks
  local strict=build/cuda-strict/tests/gpu
  mkdir -p "$LOGDIR" "$OUT" || stop "cannot create $LOGDIR or $OUT"
  rm -f -- "$OUT/build_summary.txt" "$OUT"/test_sb_*.txt "$OUT"/sanitizer_*.txt \
    "$OUT/power.txt" "$OUT/summary.txt" || stop "cannot clear previous outputs"
  OUT_READY=1
  power_check
  cp -- "$LOGDIR/power.log" "$OUT/power.txt" || stop "cannot write $OUT/power.txt"
  header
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
  local tests_ok=1 gpu_parts="H T3 T7 INV G1_H G1_T3 G1_T7 G1_INV G2_H G2_T3 G2_T7 G2_INV"
  local preset name tag parts regressions=""
  for preset in cuda-strict cuda; do
    solver_test test_sb_ballistic SB_BALLISTIC "$preset" \
      "build/$preset/tests/gpu/test_sb_ballistic" \
      "H T3S T3R TR EVAL DET CHK"
    [ "$TEST_VERDICT" = PASS ] || tests_ok=0
  done
  for name in gpu bits tile wmma sparse; do
    tag="SB_${name^^}"
    case "$name" in
      gpu) parts=$gpu_parts ;;
      sparse) parts="H T3 T7 EQ INV BIG" ;;
      bits) parts="H T4 T7 EQ INV" ;;
      *) parts="H T3 T7 EQ INV" ;;
    esac
    solver_test "test_sb_$name" "$tag" cuda-strict "$strict/test_sb_$name" "$parts"
    regressions+=" ${tag}_VERDICT: $TEST_VERDICT"
    [ "$TEST_VERDICT" = PASS ] || tests_ok=0
  done
  say "cuda-strict:$regressions"
  local sanitizers_ok=1 binary runner=build/cuda/apps/sbmc_run
  for preset in cuda-strict cuda; do
    binary="build/$preset/tests/gpu/test_sb_ballistic"
    sanitize "memcheck_$preset" 'SB_BALLISTIC_VERDICT: PASS' --tool memcheck --error-exitcode 1 \
      --report-api-errors no "$binary"
    [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || sanitizers_ok=0
  done
  for name in fp16 bf16; do
    rm -f -- "$OUT/memcheck_$name.csv" || stop "cannot clear previous CSV"
    sanitize "memcheck_$name" 'rep 0:' --tool memcheck --error-exitcode 1 --report-api-errors no \
      "$runner" --dense 3001 --instance-seed 1 --variant "g6-$name" --algo bsb \
      --replicas 2048 --steps 5 --dt 1.25 --c0 auto --eval-every 2 --warmup 0 --reps 1 \
      --target none --no-telemetry --out "$OUT/memcheck_$name.csv"
    [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || sanitizers_ok=0
  done
  sanitize racecheck 'SB_BALLISTIC_VERDICT: PASS' --tool racecheck --error-exitcode 1 \
    --kernel-name kns=bsb_ "$strict/test_sb_ballistic"
  [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || sanitizers_ok=0
  for name in fp16 fp32 g1; do
    probe "$name" "$strict/test_sb_ballistic"
  done

  local measurements_ok=1 report line
  report=$(measure "$runner") || measurements_ok=0
  if [ -n "$report" ]; then
    while IFS= read -r line; do say "$line"; done <<<"$report"
  fi
  if ! grep -q '^TIME_R2048: INFO' <<<"$report"; then
    measurements_ok=0
    say "MEASURE: FAIL (incomplete STAT or timing data, see $LOGDIR/)"
  fi

  # 5. Summary.
  git_status_line
  local verdict=FAIL
  if [ "$builds_ok" -eq 1 ] && [ "$tests_ok" -eq 1 ] && [ "$sanitizers_ok" -eq 1 ] &&
    [ "$measurements_ok" -eq 1 ] && [ "$GIT_OK" -eq 1 ]; then
    verdict=PASS
  fi
  say "F18R1_VERDICT: $verdict (total $(($(date +%s) - start_all)) s; full logs: $LOGDIR/)"
  emit_summary
  [ "$verdict" = PASS ]
}

trap 'exit 130' INT TERM

if (( $# > 1 )); then
  echo 'usage: bash scripts/laptop/f18r1.sh [NOTES]' >&2
  exit 2
fi
NOTES=${1:-F18-R1 laptop validation}
if [[ "$NOTES" == *'<'* || "$NOTES" == *'>'* ]]; then
  echo 'NOTES must be free of angle brackets' >&2
  exit 2
fi
run_all
