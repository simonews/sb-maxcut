#!/usr/bin/env bash
# F19-R2: E12 on fase-19 after committing. Allow 50-75 minutes for a fresh run.
# F19-R1 took 1029 s. At n=100000: 7.5 + 11.8 + 20 * 0.517 = 29.64 s per call (R=64).
# Scale by n squared including warm-ups: 252 * 0.32^2 + 60 * 0.8^2 + 12 = 76.2 calls.
# 1029 + 76.2 * 29.64 = 3288 s before skips, high-R compute and clock variation.
# stdout equals results/f19/r2/summary.txt after preflight; full logs in ~/sbmc_logs/f19r2/.
# Exit 0: PASS, 1: FAIL or STOP, 2: arguments, 130: interrupted.
set -u
export LC_ALL=C

OUT=results/f19/r2
LOGDIR="$HOME/sbmc_logs/f19r2"
PRESETS=(cpu-strict cpu cuda-strict cuda)
EXPECTED_TESTS=(46 46 67 67)
NVCC_BUILD=V13.4.92
POWER_SMI="${F19R2_POWER_SMI:-/mnt/c/Windows/system32/nvidia-smi.exe}"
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
  say "F19R2_VERDICT: FAIL (stopped; full logs: $LOGDIR/)"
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
  say "F19R2 $(date -u +%Y-%m-%dT%H:%M:%SZ) branch=$BRANCH commit=$commit cpu=\"$cpu\"" \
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
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f scripts/laptop/f19r2.sh ]; } ||
    stop "not in the root of the repository (F19-R2 applied?)"
  BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)
  [ "$BRANCH" = fase-19 ] || stop "branch ${BRANCH:-unknown}: the procedure runs on fase-19"
  local outside
  outside=$(git status --porcelain --no-renames --untracked-files=all |
    grep -v -E "^.. ($OUT|results/f19/e12)/" |
    cut -c4- | head -n 3 | paste -sd ' ' -)
  [ -z "$outside" ] || stop "the tree is not clean, commit F19-R2 first: $outside"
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
  SANITIZER="${F19R2_SANITIZER:-$TOOLKIT_ROOT/bin/compute-sanitizer}"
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
  outside=$(printf '%s\n' "$entries" |
    grep -v -E "^.. ($OUT|results/f19/e12)/" | grep . | cut -c4- |
    head -n 3 | paste -sd ' ' -)
  GIT_OK=0
  if [ -z "$outside" ]; then
    GIT_OK=1
    progress "GIT_STATUS: PASS ($count entries, only R2 or E12 outputs)"
  else
    say "GIT_STATUS: FAIL (changes outside R2 and E12: $outside)"
  fi
}

memory_check() {
  local file="${F19R2_MEMINFO:-/proc/meminfo}" mem swap
  mem=$(awk '/^MemTotal:/ {print $2}' "$file")
  swap=$(awk '/^SwapTotal:/ {print $2}' "$file")
  if ! [[ "$mem" =~ ^[0-9]+$ && "$swap" =~ ^[0-9]+$ ]] ||
    (( mem < 11534336 || swap < 3670016 )); then
    stop ".wslconfig with memory=12GB and swap=4GB, then wsl --shutdown"
  fi
  progress "D13: RAM $mem KiB, swap $swap KiB"
}

measure() {
  "$PY" -I -B - "$LOGDIR" "$NOTES" <<'PYTHON'
import json
import math
import os
from pathlib import Path
import re
from statistics import median, multimode, quantiles
import subprocess
import sys

sys.path.insert(0, str(Path("python").resolve()))
import sbmc_e12 as e  # noqa: E402
import sbmc_campaign as sc  # noqa: E402

logs = Path(sys.argv[1])
runs = e.OUTPUT / "runs"
runs.mkdir(parents=True, exist_ok=True)
head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
env = {k: v for k, v in os.environ.items() if not k.startswith("OMP_")}
memory = re.compile(r"cudaErrorMemoryAllocation|out of memory|std::bad_alloc|cudaMallocHost|"
                    r"CUBLAS_STATUS_ALLOC_FAILED|the run needs \d+ MiB on device", re.I)
stream = re.compile(r"sbmc_run: stream call=(\d+) panels=(\d+) panel_rows=(\d+) "
                    r"resident_panels=(\d+) buffers=(\d+) pinned_bytes=(\d+) "
                    r"copy_ms=([0-9.]+) panel_ms=([0-9.]+)")


def grid():
    for g, n, replicas, modes in (
            ("A", 32000, (1, 16, 64, 256, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192),
             ("g2", "none", "auto")),
            ("S", 32000, (1024,), ("none",)),
            ("B", 80000, (1, 64, 256, 1024, 2048), ("none", "auto", "g4")),
            ("C", 100000, (1, 1024, 2048), ("auto",))):
        for r in replicas:
            for mode in modes:
                for size in ((64, 256, 1024) if g == "S" else (256,)):
                    for slots in ((2, 3) if g == "S" else (2,)):
                        o1 = mode in ("none", "auto")
                        yield dict(group=g, n=n, replicas=r, variant="o1" if o1 else mode,
                                   resident=mode if o1 else "-",
                                   panel_bytes=size << 20 if o1 else 0,
                                   buffers=slots if o1 else 0)


def load(path, log, config, key, reps):
    n, r, v = config["n"], config["replicas"], config["variant"]
    expected = dict(git_hash=head, dirty="0", schema_version="2", n=str(n), replicas=str(r),
                    instance=f"dense_n{n}_s1", variant=v, algo="dsb", dt="0.5", c0_rule="value",
                    seed="1", target_source="none", steps="20", run_tag=key)
    rows = sc.read_rows(path)
    if len(rows) != reps or not path.read_bytes().endswith(b"\n"):
        raise ValueError(f"{key}: incomplete")
    for i, x in enumerate(rows):
        if (any(x[k] != value for k, value in expected.items()) or int(x["rep"]) != i
                or int(x["first_replica"]) != i * r or not math.isfinite(float(x["mean_cut"]))
                or not math.isclose(float(x["c0"]), 0.001, rel_tol=1e-6)):
            raise ValueError(f"{key}: invalid row {i}")
    times = [e.positive(x["t_run_ms"]) / 20 for x in rows]
    clocks = [e.positive(x["sm_clock_avg_mhz"]) for x in rows if x["sm_clock_avg_mhz"]]
    q1, _, q3 = quantiles(times, method="inclusive")
    lines = log.read_text().splitlines()
    alg = [re.fullmatch(rf"sbmc_run: {v} call=(\d+) replicas={r} .*algorithm=(.+)", line)
           for line in lines if line.startswith(f"sbmc_run: {v} call=")]
    if len(alg) != reps + 1 or any(not x or int(x[1]) != i for i, x in enumerate(alg, 1)):
        raise ValueError(f"{key}: invalid product reports")
    result = dict(config, status="ok", reason="", ms_per_step=median(times), iqr=q3 - q1,
                  algorithm=multimode(x[2] for x in alg[1:])[0],
                  sm_clock=median(clocks) if clocks else "",
                  best_cut=json.dumps([int(x["best_cut"]) for x in rows]),
                  mean_cut=json.dumps([float(x["mean_cut"]) for x in rows]))
    if v == "o1":
        reports = [stream.fullmatch(line) for line in lines if line.startswith("sbmc_run: stream ")]
        if len(reports) != reps + 1 or any(not x or int(x[1]) != i
                                           for i, x in enumerate(reports, 1)):
            raise ValueError(f"{key}: invalid stream reports")
        for j, field in enumerate(("panels", "panel_rows", "resident_panels", "buffers",
                                   "pinned_bytes", "copy_ms", "panel_ms"), 2):
            if field != "buffers":  # keep the configured slot count, even if fully resident
                convert = float if j >= 7 else int
                result[field] = median(convert(x[j]) for x in reports[1:])
    return result


def run(cfg):
    g, v, r, mode = (cfg[k] for k in ("group", "variant", "replicas", "resident"))
    key = f"{g}_{v}_{mode}_R{r}_P{cfg['panel_bytes']}_B{cfg['buffers']}"
    reps = 5 if g in "AS" else 3
    path = runs / (key + ".csv")
    log = runs / (key + ".log")
    if path.exists():
        try:
            return load(path, log, cfg, key, reps), 1
        except (OSError, ValueError, sc.DataError):
            path.unlink()
    tmp = path.with_suffix(".tmp.csv")
    tmp.unlink(missing_ok=True)
    cmd = ["build/cuda/apps/sbmc_run", "--dense", str(cfg["n"]), "--instance-seed", "1",
           "--algo", "dsb", "--variant", v, "--replicas", str(r), "--steps", "20",
           "--warmup", "1", "--reps", str(reps), "--target", "none", "--seed", "1",
           "--dt", "0.5", "--c0", "0.001", "--tag", key, "--notes", sys.argv[2], "--out", str(tmp)]
    if v == "o1":
        cmd += ["--resident-bytes", "0" if mode == "none" else "auto",
                "--panel-bytes", str(cfg["panel_bytes"]), "--stream-buffers", str(cfg["buffers"])]
    print("... " + key, file=sys.stderr, flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    (logs / (key + ".stdout")).write_text(proc.stdout)
    (logs / (key + ".stderr")).write_text(proc.stderr)
    log.write_text("".join(x for x in proc.stderr.splitlines(True) if x.startswith("sbmc_run: ")))
    if proc.returncode in (-2, -15, 130):
        sys.exit(130)
    if proc.returncode:
        tmp.unlink(missing_ok=True)
        reason = next((x for x in proc.stderr.splitlines() if memory.search(x)), "")
        if proc.returncode == 1 and reason:
            print(f"... SKIP {key}: {reason}", file=sys.stderr)
            return dict(cfg, status="skip", reason=reason), 0
        raise ValueError(f"{key}: exit {proc.returncode}, see {logs}/{key}.stderr")
    result = load(tmp, log, cfg, key, reps)
    tmp.replace(path)
    return result, 0


def main():
    rows, reference = [], {}
    reused = skips = 0
    equal = True
    for cfg in grid():
        row, hit = run(cfg)
        reused += hit
        rows.append(row)
        if row["status"] == "skip":
            skips += 1
            continue
        key = cfg["group"], cfg["n"], cfg["replicas"]
        ref = reference.setdefault(key, row)
        for field in ("best_cut", "mean_cut"):
            for i, (a, b) in enumerate(zip(json.loads(ref[field]), json.loads(row[field]))):
                if a != b:
                    print(f"  {cfg} rep={i} {field} {a} != {b}")
                    equal = False
    sc.write_csv(e.OUTPUT / "e12.csv", e.COLUMNS, ([x.get(k) for k in e.COLUMNS] for x in rows))
    print(f"E12_RUNS: {len(rows)} configurations, reused {reused}, skipped {skips}")
    print("EQ_E12: " + ("PASS" if equal else "FAIL"))
    return int(not equal)


try:
    sys.exit(main())
except (ValueError, KeyError, OSError, sc.DataError) as error:
    print(f"E12_RUNS: FAIL ({error})")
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
  local preset parts
  for preset in cuda-strict cuda; do
    solver_test test_sb_stream SB_STREAM "$preset" "build/$preset/tests/gpu/test_sb_stream" \
      "H EQ REP CHK G4"
    [ "$TEST_VERDICT" = PASS ] || tests_ok=0
    parts="H T4 EQ INV"
    [ "$preset" != cuda-strict ] || parts+=" T7"
    solver_test test_sb_bits SB_BITS "$preset" "build/$preset/tests/gpu/test_sb_bits" "$parts"
    [ "$TEST_VERDICT" = PASS ] || tests_ok=0
  done
  solver_test test_sb_gpu SB_GPU cuda-strict "$strict/test_sb_gpu" "$gpu_parts"
  [ "$TEST_VERDICT" = PASS ] || tests_ok=0
  say "REGRESSIONS: $([ "$tests_ok" = 1 ] && echo PASS || echo FAIL)"
  local sanitizers_ok=1
  rm -f -- "$OUT/memcheck_g4.csv" || stop "cannot clear previous CSV"
  sanitize memcheck_g4 'rep 0:' --tool memcheck --error-exitcode 1 --report-api-errors no \
    build/cuda-strict/apps/sbmc_run --dense 33000 --instance-seed 1 --variant g4 --algo dsb \
    --replicas 64 --steps 5 --dt 0.5 --c0 0.001 --seed 1 --target none --warmup 0 --reps 1 \
    --no-telemetry --notes "$NOTES" --out "$OUT/memcheck_g4.csv"
  [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || sanitizers_ok=0

  local measurements_ok=1 report line status
  report=$(measure 2> >(tee "$LOGDIR/campaign.log" >&2))
  status=$?
  [ "$status" -ne 130 ] || exit 130
  while IFS= read -r line; do say "$line"; done <<<"$report"
  if [ "$status" -ne 0 ] || ! grep -qx 'EQ_E12: PASS' <<<"$report"; then
    measurements_ok=0
  fi
  if grep -q '^EQ_E12: ' <<<"$report"; then
    report=$("$PY" -I -B python/sbmc_e12.py analyze 2>"$LOGDIR/analyze.log")
    status=$?
    [ "$status" -ne 130 ] || exit 130
    while IFS= read -r line; do say "$line"; done <<<"$report"
    if [ "$status" -ne 0 ] || ! grep -qx E12_DONE <<<"$report"; then
      measurements_ok=0
      say "ANALYZE: FAIL (see $LOGDIR/analyze.log)"
    fi
  fi

  # 5. Summary.
  git_status_line
  local verdict=FAIL
  if [ "$builds_ok" -eq 1 ] && [ "$tests_ok" -eq 1 ] && [ "$sanitizers_ok" -eq 1 ] &&
    [ "$measurements_ok" -eq 1 ] && [ "$GIT_OK" -eq 1 ]; then
    verdict=PASS
  fi
  say "F19R2_VERDICT: $verdict (total $(($(date +%s) - start_all)) s; full logs: $LOGDIR/)"
  emit_summary
  [ "$verdict" = PASS ]
}

trap 'exit 130' INT TERM

if (( $# > 1 )); then
  echo 'usage: bash scripts/laptop/f19r2.sh [NOTES]' >&2
  exit 2
fi
NOTES=${1:-F19-R2 laptop validation}
if [[ "$NOTES" == *'<'* || "$NOTES" == *'>'* || "$NOTES" == *$'\n'* || "$NOTES" == *$'\r'* ]]; then
  echo 'NOTES must be free of angle brackets and line breaks' >&2
  exit 2
fi
run_all
