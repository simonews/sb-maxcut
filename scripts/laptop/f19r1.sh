#!/usr/bin/env bash
# F19-R1: O1 validation and pinned memory probe. Run after committing on fase-19.
# Estimate 24-37 min for a first-try BIG. F18-R1 and F18-R3 took 1108 and 1515 s.
# At n=100000 total_weight and three cut_direct calls cost about
# 4 * 5e9 pairs * 1.5-3.6 ns = 30-72 s. Allow 300-600 s for extra tests, memcheck,
# J generation, pinned transfers, EQ32 and SMOKE: 1438-2187 s. Retries can add minutes.
# stdout equals results/f19/r1/summary.txt after preflight; full logs in ~/sbmc_logs/f19r1/.
# Exit 0: PASS, 1: FAIL or STOP, 2: arguments, 130: interrupted.
set -u
export LC_ALL=C

OUT=results/f19/r1
LOGDIR="$HOME/sbmc_logs/f19r1"
PRESETS=(cpu-strict cpu cuda-strict cuda)
EXPECTED_TESTS=(45 45 66 66)
NVCC_BUILD=V13.4.92
POWER_SMI="${F19R1_POWER_SMI:-/mnt/c/Windows/system32/nvidia-smi.exe}"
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
  say "F19R1_VERDICT: FAIL (stopped; full logs: $LOGDIR/)"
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
  say "F19R1 $(date -u +%Y-%m-%dT%H:%M:%SZ) branch=$BRANCH commit=$commit cpu=\"$cpu\"" \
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
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f scripts/laptop/f19r1.sh ]; } ||
    stop "not in the root of the repository (F19-R1 applied?)"
  BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)
  [ "$BRANCH" = fase-19 ] || stop "branch ${BRANCH:-unknown}: the procedure runs on fase-19"
  local outside
  outside=$(git status --porcelain --no-renames --untracked-files=all | grep -v -E "^.. $OUT/" |
    cut -c4- | head -n 3 | paste -sd ' ' -)
  [ -z "$outside" ] || stop "the tree is not clean, commit F19-R1 first: $outside"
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
  SANITIZER="${F19R1_SANITIZER:-$TOOLKIT_ROOT/bin/compute-sanitizer}"
  [ -x "$SANITIZER" ] ||
    stop "compute-sanitizer missing in the toolkit ($SANITIZER): run scripts/setup_cuda_pypi.sh"
  local tool
  for tool in cmake ctest ninja g++ git timeout nvidia-smi awk; do
    command -v "$tool" >/dev/null 2>&1 || stop "missing prerequisite: $tool"
  done
  if ! "$PY" -I -c 'import numpy, matplotlib' >/dev/null 2>&1; then
    stop "NumPy or matplotlib missing in .venv: run scripts/setup_python.sh"
  fi
  for tool in G22 G81; do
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
  if [ "$name" = test_sb_stream ] || [ "$verdict" != PASS ]; then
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
  app=$(grep -m 1 -o -E '^SB_STREAM_VERDICT: [A-Z]+|^rep 0:' "$file" | cut -c1-70)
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

memory_check() {
  local file="${F19R1_MEMINFO:-/proc/meminfo}" mem swap
  mem=$(awk '/^MemTotal:/ {print $2}' "$file")
  swap=$(awk '/^SwapTotal:/ {print $2}' "$file")
  if ! [[ "$mem" =~ ^[0-9]+$ && "$swap" =~ ^[0-9]+$ ]] ||
    (( mem < 11534336 || swap < 3670016 )); then
    stop ".wslconfig with memory=12GB and swap=4GB, then wsl --shutdown"
  fi
  progress "D13: RAM $mem KiB, swap $swap KiB"
}

measure() {
  "$PY" -I -B - "$OUT" "$LOGDIR" "$NOTES" <<'PYTHON'
import csv
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

out, logs = map(Path, sys.argv[1:3])
notes = sys.argv[3]
apps = Path("build/cuda/apps")
stream = re.compile(r"sbmc_run: stream call=(\d+) panels=(\d+) panel_rows=(\d+) "
                    r"resident_panels=(\d+) buffers=(\d+) pinned_bytes=(\d+) "
                    r"copy_ms=[0-9.]+ panel_ms=[0-9.]+")
memory = re.compile(r"cudaErrorMemoryAllocation|out of memory|std::bad_alloc|cudaMallocHost|"
                    r"CUBLAS_STATUS_ALLOC_FAILED|run_sb_gpu_stream: the run needs \d+ MiB",
                    re.I)


def execute(name, args, big=None):
    env = os.environ.copy()
    if big:
        env["SBMC_STREAM_BIG"] = str(big)
    print("... " + name, file=sys.stderr, flush=True)
    job = subprocess.run(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, timeout=1800)
    (logs / (name + ".log")).write_text(job.stdout)
    if job.returncode in (130, -2, -15):
        sys.exit(130)
    return job.returncode, job.stdout


def read(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def pinned():
    path = out / "pinned.csv"
    path.unlink(missing_ok=True)
    status, _ = execute("pinned", [apps / "sbmc_bench", "pinned", "--out", path,
                                   "--notes", notes])
    rows = read(path)
    if len(rows) != 6 or any(x["bench"] != "pinned" or x["schema_version"] != "1" for x in rows):
        raise ValueError("invalid pinned.csv")
    by_key = {x["kernel"]: x for x in rows}
    for key, label, column, scale in (
            ("alloc_chunks", "PINNED_CHUNKS_GIB", "size_bytes", 2 ** 30),
            ("alloc_single", "PINNED_SINGLE_GIB", "size_bytes", 2 ** 30),
            ("h2d_alone", "H2D_ALONE_GBS", "gbps", 1),
            ("h2d_during_gemm", "H2D_DURING_GEMM_GBS", "gbps", 1),
            ("gemm_alone", "GEMM_ALONE_TOPS", "gops", 1000),
            ("gemm_during_h2d", "GEMM_DURING_H2D_TOPS", "gops", 1000)):
        row = by_key[key]
        print(f"{label}: INFO {float(row[column]) / scale:.3f} ({row['check']})")
    if status and (status != 1 or all(x["check"] == "PASS" for x in rows)):
        raise ValueError(f"pinned exit {status}")


def solve(name, n, r, m, reps, warmup, cap, retry=False):
    variant = "g2" if cap is None else "o1"
    path = out / (name + ".csv")
    path.unlink(missing_ok=True)
    args = [apps / "sbmc_run", "--dense", str(n), "--instance-seed", "1", "--algo", "dsb",
            "--variant", variant, "--replicas", str(r), "--steps", str(m), "--dt", "0.5",
            "--c0", "0.001", "--seed", "1", "--reps", str(reps), "--warmup", str(warmup),
            "--target", "none", "--no-telemetry", "--notes", notes, "--out", path]
    if cap is not None:
        args += ["--resident-bytes", cap]
    status, text = execute(name, args)
    if status:
        if retry and status == 1 and memory.search(text):
            return None
        raise ValueError(f"{name} exit {status}, see {logs}/{name}.log")
    rows = read(path)
    if len(rows) != reps or any(x["variant"] != variant or int(x["rep"]) != i
                                for i, x in enumerate(rows)):
        raise ValueError(f"invalid results in {path}")
    ms = median(float(x["t_run_ms"]) / m for x in rows)
    cuts = [(int(x["best_cut"]), x["mean_cut"]) for x in rows]
    if not math.isfinite(ms) or ms <= 0 or any(not math.isfinite(float(x[1])) for x in cuts):
        raise ValueError(f"invalid timing or cut in {path}")
    details = [stream.fullmatch(x) for x in text.splitlines() if x.startswith("sbmc_run: stream ")]
    if cap is not None and (len(details) != reps + warmup or any(
            not x or int(x[1]) != i for i, x in enumerate(details, 1))):
        raise ValueError(f"missing stream report for {name}")
    return cuts, ms, details


def compare(label, r, reps, warmup):
    times = []
    ref = None
    good = True
    for key, cap in (("g2", None), ("o1_zero", "0"), ("o1_auto", "auto")):
        name = f"{label}_{key}"
        cuts, ms, reports = solve(name, 32000, r, 20, reps, warmup, cap)
        times.append(f"{key}={ms:.3f}")
        if reports:
            print(f"{name}: INFO {reports[-1][0]}")
        if ref is None:
            ref = cuts
        elif label == "EQ32" and cuts != ref:
            good = False
            for i, (a, b) in enumerate(zip(ref, cuts)):
                if a != b:
                    print(f"  {name} rep={i} (best_cut, mean_cut) g2={a} o1={b}")
    tag = ("PASS" if good else "FAIL") if label == "EQ32" else "INFO"
    print(f"{label}: {tag} ms/step " + " ".join(times))
    return good


def big():
    for n in (100000, 90000, 80000, 70000):
        name = f"field_{n}"
        status, text = execute(name, ["build/cuda/tests/gpu/test_sb_stream"], n)
        (out / (name + ".txt")).write_text(text)
        if status == 3 and f"STREAM_BIG n={n}: ALLOC " in text:
            print(f"BIG_{n}: INFO ALLOC (field)")
            continue
        pattern = rf"^STREAM_BIG n={n} panels=\d+ resident=\d+ pinned_bytes=\d+ "
        if (status or "SB_STREAM_VERDICT: PASS" not in text
                or not re.search(pattern + r"rows=512 mismatches=0: OK$", text, re.M)):
            print(f"BIG: FAIL (field at n={n}, see {logs}/{name}.log)")
            return False
        run = solve(f"big_{n}", n, 64, 10, 1, 0, "auto", True)
        if run is None:
            print(f"BIG_{n}: INFO ALLOC (solver)")
            continue
        _, ms, reports = run
        x = reports[0]
        print(f"BIG_N: n={n} panels={x[2]} resident={x[4]} "
              f"pinned_MiB={int(x[6]) / 2**20:.2f} ms/step={ms:.3f}")
        print("BIG: PASS")
        return True
    print("BIG: FAIL (all sizes exhausted)")
    return False


try:
    pinned()
    equal = compare("EQ32", 64, 2, 0)
    valid = big()
    for r in (1, 1024):
        compare(f"SMOKE_R{r}", r, 3, 1)
    sys.exit(0 if equal and valid else 1)
except (ValueError, KeyError, OSError, subprocess.TimeoutExpired) as exc:
    print(f"MEASURE: FAIL ({exc})")
    sys.exit(1)
PYTHON
}

run_all() {
  local start_all
  start_all=$(date +%s)

  # 1. Checks.
  unset SBMC_BSB_PROBE SBMC_STREAM_BIG
  local omp_name
  while IFS= read -r omp_name; do unset "$omp_name"; done < <(compgen -v OMP_)
  checks
  local strict=build/cuda-strict/tests/gpu
  mkdir -p "$LOGDIR" "$OUT" || stop "cannot create $LOGDIR or $OUT"
  rm -f -- "$OUT/build_summary.txt" "$OUT"/test_sb_*.txt "$OUT"/sanitizer_*.txt \
    "$OUT/power.txt" "$OUT/summary.txt" || stop "cannot clear previous outputs"
  OUT_READY=1
  memory_check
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
    solver_test test_sb_stream SB_STREAM "$preset" "build/$preset/tests/gpu/test_sb_stream" \
      "H EQ REP CHK"
    [ "$TEST_VERDICT" = PASS ] || tests_ok=0
  done
  for name in gpu graph sparse ballistic; do
    tag="SB_${name^^}"
    case "$name" in
      gpu) parts=$gpu_parts ;;
      graph) parts="H EQ CHK REP" ;;
      sparse) parts="H T3 T7 EQ INV BIG" ;;
      ballistic) parts="H T3S T3R TR EVAL DET CHK" ;;
    esac
    solver_test "test_sb_$name" "$tag" cuda-strict "$strict/test_sb_$name" "$parts"
    regressions+=" ${tag}_VERDICT: $TEST_VERDICT"
    [ "$TEST_VERDICT" = PASS ] || tests_ok=0
  done
  say "cuda-strict:$regressions"
  local sanitizers_ok=1 runner=build/cuda-strict/apps/sbmc_run
  local memcheck=(--tool memcheck --error-exitcode 1 --report-api-errors no)
  sanitize memcheck_stream 'SB_STREAM_VERDICT: PASS' "${memcheck[@]}" "$strict/test_sb_stream"
  [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || sanitizers_ok=0
  for name in 0 auto; do
    rm -f -- "$OUT/memcheck_$name.csv" || stop "cannot clear previous CSV"
    sanitize "memcheck_$name" 'rep 0:' "${memcheck[@]}" "$runner" \
      --dense 3001 --instance-seed 1 --variant o1 --algo dsb --seed 1 \
      --replicas 2048 --steps 5 --dt 0.5 --c0 0.001 --warmup 0 --reps 1 \
      --panel-bytes 1 --resident-bytes "$name" --target none --no-telemetry \
      --notes "$NOTES" --out "$OUT/memcheck_$name.csv"
    [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || sanitizers_ok=0
  done

  local measurements_ok=1 report line status
  report=$(measure)
  status=$?
  [ "$status" -ne 130 ] || exit 130
  if [ -n "$report" ]; then
    while IFS= read -r line; do say "$line"; done <<<"$report"
  fi
  if [ "$status" -ne 0 ] || ! grep -q '^BIG: PASS' <<<"$report" ||
    ! grep -q '^EQ32: PASS' <<<"$report" || ! grep -q '^SMOKE_R1024: INFO' <<<"$report"; then
    measurements_ok=0
    progress "measurement failure, see $LOGDIR/"
  fi

  # 5. Summary.
  git_status_line
  local verdict=FAIL
  if [ "$builds_ok" -eq 1 ] && [ "$tests_ok" -eq 1 ] && [ "$sanitizers_ok" -eq 1 ] &&
    [ "$measurements_ok" -eq 1 ] && [ "$GIT_OK" -eq 1 ]; then
    verdict=PASS
  fi
  say "F19R1_VERDICT: $verdict (total $(($(date +%s) - start_all)) s; full logs: $LOGDIR/)"
  emit_summary
  [ "$verdict" = PASS ]
}

trap 'exit 130' INT TERM

if (( $# > 1 )); then
  echo 'usage: bash scripts/laptop/f19r1.sh [NOTES]' >&2
  exit 2
fi
NOTES=${1:-F19-R1 laptop validation}
if [[ "$NOTES" == *'<'* || "$NOTES" == *'>'* || "$NOTES" == *$'\n'* || "$NOTES" == *$'\r'* ]]; then
  echo 'NOTES must be free of angle brackets and line breaks' >&2
  exit 2
fi
run_all
