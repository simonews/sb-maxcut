#!/usr/bin/env bash
# F18-R3: run from the clean repository root on fase-18, after committing the changes.
# Estimate 35-55 min: 16-22 min for four builds and tests, 5-12 min for regressions and
# memcheck, 280 runs x 6 calls x 2000 steps x 0.20-0.30 ms on average (11-17 min),
# plus about 3 min for process startup, capture and plotting. Hardware timings may vary.
# Run again to resume E10. Each completed CSV is published after its graph reports.
# stdout and results/f18/r3/summary.txt carry the same summary. Logs in ~/sbmc_logs/f18r3/.
# Exit 0: PASS, 1: FAIL or STOP, 2: arguments, 130: interrupted.
set -u
export LC_ALL=C

OUT=results/f18/r3
LOGDIR="$HOME/sbmc_logs/f18r3"
PRESETS=(cpu-strict cpu cuda-strict cuda)
EXPECTED_TESTS=(45 45 65 65)
NVCC_BUILD=V13.4.92
POWER_SMI="${F18R3_POWER_SMI:-/mnt/c/Windows/system32/nvidia-smi.exe}"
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
  say "F18R3_VERDICT: FAIL (stopped; full logs: $LOGDIR/)"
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
  say "F18R3 $(date -u +%Y-%m-%dT%H:%M:%SZ) branch=$BRANCH commit=$commit cpu=\"$cpu\"" \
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
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f scripts/laptop/f18r3.sh ]; } ||
    stop "not in the root of the repository (F18-R3 applied?)"
  BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)
  [ "$BRANCH" = fase-18 ] || stop "branch ${BRANCH:-unknown}: the procedure runs on fase-18"
  mkdir -p "$OUT" "$LOGDIR" || stop "cannot create results or log directory"
  OUT_READY=1
  LOGDIR=$(mktemp -d "$LOGDIR/run.XXXXXXXX") || stop "cannot create a log folder"
  local outside entries
  entries=$(git status --porcelain --no-renames --untracked-files=all) || stop "git status failed"
  outside=$(printf '%s\n' "$entries" | grep -v -E '^.. results/f18/(r3|e10)/' |
    cut -c4- | head -n 3 | paste -sd ' ' -)
  [ -z "$outside" ] || stop "the tree is not clean, commit F18-R3 first: $outside"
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
  SANITIZER="${F18R3_SANITIZER:-$TOOLKIT_ROOT/bin/compute-sanitizer}"
  [ -x "$SANITIZER" ] ||
    stop "compute-sanitizer missing in the toolkit ($SANITIZER): run scripts/setup_cuda_pypi.sh"
  local tool
  for tool in cmake ctest ninja g++ git timeout nvidia-smi awk; do
    command -v "$tool" >/dev/null 2>&1 || stop "missing prerequisite: $tool"
  done
  if ! "$PY" -I -c 'import numpy, matplotlib' >/dev/null 2>&1; then
    stop "NumPy or matplotlib missing in .venv: run scripts/setup_python.sh"
  fi
  # The seven E10 instances are committed in data/gset.
  for tool in G1 G11 G14 G43 G22 G48 G55; do
    [ -s "data/gset/$tool" ] || stop "missing data/gset/$tool"
  done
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
  if [ "$name" = test_sb_graph ] || [ "$verdict" != PASS ]; then
    say "${name^^}_$preset: $verdict (${line#*: }; exit $RUN_STATUS)"
  fi
  [ "$verdict" = PASS ] || say_failures "$file"
  TEST_VERDICT=$verdict
}

# Require both application success and a clean, attached memcheck.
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
  app=$(grep -m 1 -o -E '^SB_GRAPH_VERDICT: [A-Z]+|^rep 0:' "$file" | cut -c1-70)
  app=${app:-none}
  summary=$(grep -E 'ERROR SUMMARY: [0-9]+ error' "$file" | tail -n 1 | sed 's/^=* *//')
  clean='ERROR SUMMARY: 0 errors'
  reason=$(grep -m 1 -o -E 'Failed to initialize WDDM debugger interface|Device not supported' \
    "$file")
  tile_message=$(grep '^========= ' "$file" | grep -i 'tile' |
    grep -m 1 -i -E 'not supported|unsupported|not instrumented' | sed 's/^=* *//' | cut -c1-100)
  if [ "$expected_app" = 'rep 0:' ] && ! grep -Eq '^sbmc_run: graph call=1 ' "$file"; then
    app="missing graph report"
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
  entries=$(git status --porcelain --no-renames --untracked-files=all) || stop "git status failed"
  count=$(printf '%s' "$entries" | grep -c .)
  outside=$(printf '%s\n' "$entries" | grep -v -E '^.. results/f18/(r3|e10)/' | grep . | cut -c4- |
    head -n 3 | paste -sd ' ' -)
  GIT_OK=0
  if [ -z "$outside" ]; then
    GIT_OK=1
    progress "GIT_STATUS: PASS ($count entries, all in r3 or e10)"
  else
    say "GIT_STATUS: FAIL (changes outside r3 or e10: $outside)"
  fi
}

# Run the grid with the production binary. Preserve stderr with the CSV so that resume
# does not depend on logs from a previous invocation. Ignore the warm-up graph timing.
measure() {
  "$PY" -I -B - "$LOGDIR" "$NOTES" <<'PYTHON'
import math
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path("python").resolve()))
import sbmc_e10 as e10  # noqa: E402
import sbmc_campaign as sc  # noqa: E402

logs = Path(sys.argv[1])
runs = e10.OUTPUT / "runs"
runs.mkdir(parents=True, exist_ok=True)
head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
env = {k: v for k, v in os.environ.items() if not k.startswith("OMP_")}
pattern = re.compile(r"sbmc_run: graph call=(\d+) nodes=(\d+) graph_ms=(\d+\.\d+)")


def load(path, stderr, expect, graph):
    rows = sc.read_rows(path)
    if len(rows) != e10.REPS:
        raise ValueError(f"{path}: incomplete CSV")
    for k, row in enumerate(rows):
        if any(row[key] != value for key, value in expect.items()):
            raise ValueError(f"{path}: configuration or commit mismatch")
        if (int(row["first_replica"]) != k * int(row["replicas"])
                or not math.isfinite(float(row["mean_cut"]))):
            raise ValueError(f"{path}: invalid repetition {k}")
    reports = []
    if graph:
        for line in stderr.read_text().splitlines():
            if line.startswith("sbmc_run: graph "):
                match = pattern.fullmatch(line)
                if not match or int(match[1]) != len(reports) + 1:
                    raise ValueError(f"{stderr}: invalid report {line}")
                reports.append((int(match[2]), float(match[3])))
        if len(reports) != e10.REPS + 1:
            raise ValueError(f"{stderr}: expected six reports")
    return rows, e10.aggregate(rows, reports[1:])


def run(instance, variant, r, graph):
    key = f"{instance}_{variant}_R{r}_{graph}"
    path = runs / (key + ".csv")
    stderr = runs / (key + ".stderr")
    folder = Path("data/gset")
    source = folder / instance
    with source.open() as f:
        n, nnz = f.readline().split()
    algo = "bsb" if variant == "g6-fp16" else "dsb"
    expect = dict(schema_version="2", git_hash=head, dirty="0", instance=instance, n=n, nnz=nnz,
                  variant=variant, replicas=str(r), algo=algo, seed="1", dt="0.5", c0_rule="sigma",
                  target_source="none", eval_every="0", run_tag=key)
    if path.exists():
        try:
            rows, summary = load(path, stderr, expect, graph)
            return rows, summary, 1
        except (sc.DataError, ValueError, OSError) as exc:
            print(f"... incomplete or stale {key}: {exc}", file=sys.stderr)
    print(f"... E10 {key}", file=sys.stderr, flush=True)
    tmp = path.with_suffix(".tmp.csv")
    tmp.unlink(missing_ok=True)
    cmd = ["build/cuda/apps/sbmc_run", "--instance", str(source), "--variant", variant,
           "--algo", algo, "--replicas", str(r), "--steps", str(e10.STEPS), "--dt", "0.5",
           "--c0", "auto", "--seed", "1", "--target", "none", "--warmup", "1",
           "--reps", str(e10.REPS), "--no-telemetry", "--tag", key, "--notes", sys.argv[2],
           "--out", str(tmp)]
    if algo == "bsb":
        # Separate processes: fix the Lt choice to avoid comparing different summation orders.
        cmd += ["--eval-every", "0", "--lt-candidates", "1"]
    if graph:
        cmd.append("--cuda-graph")
    log = logs / (key + ".stderr")
    with (logs / (key + ".stdout")).open("w") as out, log.open("w") as err:
        proc = subprocess.run(cmd, stdout=out, stderr=err, env=env)
    if proc.returncode in (-2, 130):
        sys.exit(130)
    if proc.returncode:
        raise ValueError(f"{key}: exit {proc.returncode}, see {log}")
    rows, summary = load(tmp, log, expect, graph)
    if graph:
        pending = stderr.with_suffix(".stderr.tmp")
        pending.write_bytes(log.read_bytes())
        pending.replace(stderr)
    tmp.replace(path)
    return rows, summary, 0


def main():
    data, mismatches = [], []
    reused = 0
    for instance in e10.INSTANCES:
        for variant in e10.VARIANTS:
            for r in e10.REPLICAS:
                pair = []
                for graph in (0, 1):
                    rows, summary, cached = run(instance, variant, r, graph)
                    reused += cached
                    data.append(summary)
                    pair.append(rows)
                for k, key, a, b in e10.differences(*pair):
                    mismatches.append(f"{instance} {variant} R={r} rep={k} {key} {a} != {b}")
    sc.write_csv(e10.OUTPUT / "e10.csv", e10.COLUMNS, data)
    print(f"E10_RUNS: {len(data)} (reused {reused})")
    if mismatches:
        (logs / "differences.log").write_text("\n".join(mismatches) + "\n")
        print(f"EQ_GRAPH: FAIL ({len(mismatches)} differences, first: {mismatches[0]})")
        sys.exit(1)
    print(f"EQ_GRAPH: PASS ({len(data)//2} pairs x {e10.REPS} repetitions)")


try:
    main()
except (OSError, ValueError, sc.DataError, subprocess.SubprocessError) as error:
    print(f"E10: FAIL ({error})")
    sys.exit(1)
PYTHON
}

run_all() {
  local start_all omp_name
  start_all=$(date +%s)
  unset SBMC_BSB_PROBE
  while IFS= read -r omp_name; do unset "$omp_name"; done < <(compgen -v OMP_)
  checks
  local strict=build/cuda-strict/tests/gpu
  power_check
  header
  say "MODES: PASS  POWER: PASS ($POWER_W W)"
  : >"$OUT/build_summary.txt" || stop "cannot write build summary"
  local i builds_ok=1
  for i in "${!PRESETS[@]}"; do
    build_preset "${PRESETS[$i]}" "${EXPECTED_TESTS[$i]}"
    [ "$BUILD_VERDICT" = PASS ] || builds_ok=0
  done
  [ "$builds_ok" -eq 1 ] || stop "a build or CTest failed"
  local tests_ok=1 gpu_parts="H T3 T7 INV G1_H G1_T3 G1_T7 G1_INV G2_H G2_T3 G2_T7 G2_INV"
  local preset name tag parts regressions=""
  for preset in cuda-strict cuda; do
    solver_test test_sb_graph SB_GRAPH "$preset" "build/$preset/tests/gpu/test_sb_graph" \
      "H EQ CHK REP"
    [ "$TEST_VERDICT" = PASS ] || tests_ok=0
  done
  for name in gpu bits tile wmma sparse ballistic; do
    tag="SB_${name^^}"
    case "$name" in
      gpu) parts=$gpu_parts ;;
      sparse) parts="H T3 T7 EQ INV BIG" ;;
      bits) parts="H T4 T7 EQ INV" ;;
      ballistic) parts="H T3S T3R TR EVAL DET CHK" ;;
      *) parts="H T3 T7 EQ INV" ;;
    esac
    solver_test "test_sb_$name" "$tag" cuda-strict "$strict/test_sb_$name" "$parts"
    regressions+=" $name=$TEST_VERDICT"
    [ "$TEST_VERDICT" = PASS ] || tests_ok=0
  done
  say "cuda-strict:$regressions"
  [ "$tests_ok" -eq 1 ] || stop "standalone tests failed"

  local runner=build/cuda-strict/apps/sbmc_run algo sanitizers_ok=1
  local mem=(--tool memcheck --error-exitcode 1 --report-api-errors no)
  sanitize graph 'SB_GRAPH_VERDICT: PASS' "${mem[@]}" "$strict/test_sb_graph"
  [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || sanitizers_ok=0
  for name in g5 g6-fp16; do
    algo=dsb
    [ "$name" != g6-fp16 ] || algo=bsb
    rm -f -- "$OUT/memcheck_$name.csv" || stop "cannot clear previous CSV"
    sanitize "$name" 'rep 0:' "${mem[@]}" "$runner" --instance data/gset/G22 \
      --variant "$name" --algo "$algo" --replicas 64 --steps 20 --dt 0.5 --c0 auto \
      --seed 1 --warmup 0 --reps 1 --target none --no-telemetry --cuda-graph \
      --out "$OUT/memcheck_$name.csv"
    [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || sanitizers_ok=0
  done
  [ "$sanitizers_ok" -eq 1 ] || stop "memcheck failed"

  power_check
  local status line report
  measure | tee "$LOGDIR/measure.log" >&2
  status=${PIPESTATUS[0]}
  [ "$status" -ne 130 ] || exit 130
  while IFS= read -r line; do say "$line"; done <"$LOGDIR/measure.log"
  if [ "$status" -ne 0 ] || ! grep -q '^EQ_GRAPH: PASS' "$LOGDIR/measure.log"; then
    stop "E10 measurements failed" "$LOGDIR/measure.log"
  fi
  report="$LOGDIR/analyze.log"
  "$PY" -I -B python/sbmc_e10.py analyze >"$report" 2>&1 || stop "E10 analysis failed" "$report"
  grep -qx E10_DONE "$report" || stop "incomplete E10 analysis" "$report"
  [ "$(grep -c '^E10 ' "$report")" -eq 56 ] || stop "expected 56 E10 lines" "$report"
  # Keep the 56 endpoint records verbatim, four per line. The log has one per line.
  while IFS= read -r line; do say "$line"; done < <(grep '^E10 ' "$report" | paste - - - -)
  git_status_line
  [ "$GIT_OK" -eq 1 ] || stop "unexpected changes"
  say "F18R3_VERDICT: PASS (total $(($(date +%s) - start_all)) s; full logs: $LOGDIR/)"
  emit_summary
}

trap 'exit 130' INT TERM
if (( $# > 1 )); then
  echo 'usage: bash scripts/laptop/f18r3.sh [NOTES]' >&2
  exit 2
fi
NOTES=${1:-F18-R3 laptop validation}
if [[ "$NOTES" == *'<'* || "$NOTES" == *'>'* || "$NOTES" == *$'\n'* || "$NOTES" == *$'\r'* ]]; then
  echo 'NOTES must be a single line without angle brackets' >&2
  exit 2
fi
run_all
