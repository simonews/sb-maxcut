#!/usr/bin/env bash
# F20-R2 supersedes f20r1.sh. Run after committing on fase-20. Keep the F20-R1 runs.
# Estimate 45-53 min including one extra minute for the new checks. F20-R1 took 2935 s.
# Sum of median G8 batch times across instances: 135 s at R=1024, 203 s at R=8192.
# Other work including C2: 2935 - 6*135 - 4*203 = 1313 s. Assume 169 s at R=4096
# (midpoint), 406 s at R=16384 (twice R=8192) and a 1.5-2x G8 gain. With warm-ups:
# 1313 + 60 + (6*135 + 4*169 + 3*406) / (1.5 to 2) = 2725-3176 s.
# stdout equals results/f20/g8opt/summary.txt after preflight; full logs in ~/sbmc_logs/f20r2/.
# Exit 0: PASS, 1: FAIL or STOP, 2: arguments, 130: interrupted.
set -u
export LC_ALL=C

OUT=results/f20/g8opt
LOGDIR="$HOME/sbmc_logs/f20r2"
PRESETS=(cpu-strict cpu cuda-strict cuda)
EXPECTED_TESTS=(47 47 69 69)
NVCC_BUILD=V13.4.92
POWER_SMI="${F20R2_POWER_SMI:-/mnt/c/Windows/system32/nvidia-smi.exe}"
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
  local line fail=() errors=() rest=() verdict=()
  for line in "${SUMMARY[@]}"; do
    if [[ "$line" == F20R2_VERDICT:* ]]; then
      verdict+=("$line")
    elif [[ "$line" == "  "* ]]; then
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
  SUMMARY=("${fail[@]}" "${errors[@]}" "${rest[@]}" "${verdict[@]}")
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
  say "F20R2_VERDICT: FAIL (stopped; full logs: $LOGDIR/)"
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
  say "F20R2 $(date -u +%Y-%m-%dT%H:%M:%SZ) branch=$BRANCH commit=$commit cpu=\"$cpu\"" \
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
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f scripts/laptop/f20r2.sh ]; } ||
    stop "not in the root of the repository (F20-R2 applied?)"
  BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)
  [ "$BRANCH" = fase-20 ] || stop "branch ${BRANCH:-unknown}: the procedure runs on fase-20"
  local outside
  outside=$(git status --porcelain --no-renames --untracked-files=all | grep -v -E "^.. $OUT/" |
    cut -c4- | head -n 3 | paste -sd ' ' -)
  [ -z "$outside" ] || stop "the tree is not clean, commit F20-R2 first: $outside"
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
  SANITIZER="${F20R2_SANITIZER:-$TOOLKIT_ROOT/bin/compute-sanitizer}"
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
    [ -s "data/gset/$tool" ] || stop "missing data/gset/$tool: run scripts/fetch_data.sh"
  done
  for tool in gset/G23 gset/G58 gset/G60 gset/G77 k2000/WK2000_1.rud; do
    [ -s "data/raw/$tool" ] || stop "missing data/raw/$tool: run scripts/fetch_data.sh"
  done
  [ -d results/f20/g8/runs ] || stop "missing results/f20/g8/runs from F20-R1"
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
  app=$(grep -m 1 -o -E '^SA_GPU_VERDICT: [A-Z]+|^rep 0:' "$file" | cut -c1-70)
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

run_all() {
  local start_all
  start_all=$(date +%s)

  # 1. Checks.
  unset SBMC_SA_GPU_QUICK SBMC_BSB_PROBE SBMC_STREAM_BIG
  local omp_name
  while IFS= read -r omp_name; do unset "$omp_name"; done < <(compgen -v OMP_)
  checks
  local strict=build/cuda-strict/tests
  mkdir -p "$LOGDIR" "$OUT" || stop "cannot create $LOGDIR or $OUT"
  rm -f -- "$OUT/build_summary.txt" "$OUT"/test_sa_*.txt "$OUT"/sanitizer_*.txt \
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
  local preset name file part
  for preset in cuda-strict cuda; do
    file="$OUT/test_sa_gpu_$preset.txt"
    timeout "$TEST_TIMEOUT_S" "build/$preset/tests/gpu/test_sa_gpu" >"$file" 2>&1 ||
      stop "$preset test_sa_gpu failed" "$file"
    cp "$file" "$LOGDIR/test_sa_gpu_$preset.log" || stop "cannot save standalone log"
    for part in H EQ REP CHK; do
      grep -Eq "^SA_GPU_$part: [1-9][0-9]*/[1-9][0-9]* PASS$" "$file" ||
        stop "$preset test_sa_gpu: missing $part" "$file"
    done
    grep -qx 'SA_GPU_VERDICT: PASS' "$file" || stop "$preset test_sa_gpu verdict" "$file"
    say "TEST_$preset: PASS $(awk '/^SA_GPU_.* PASS$/ {print $1 $2}' "$file" | paste -sd ' ')"
  done
  for name in test_sa_openmp test_sa_sequential; do
    file="$OUT/${name}_cuda-strict.txt"
    timeout "$TEST_TIMEOUT_S" "$strict/cpu/$name" >"$file" 2>&1 || stop "$name failed" "$file"
    cp "$file" "$LOGDIR/$name.log" || stop "cannot save standalone log"
  done
  say "TEST_cuda-strict: test_sa_openmp and test_sa_sequential PASS"

  local runner=build/cuda-strict/apps/sbmc_run
  local memcheck=(--tool memcheck --error-exitcode 1 --report-api-errors no)
  local racecheck=(--tool racecheck --error-exitcode 1 --racecheck-report hazard)
  local common=(--variant g8 --algo sa --sweeps 2 --beta0 0.1 --beta1 3 --seed 1 --warmup 0
    --reps 1 --target none --no-telemetry --notes "$NOTES")
  SBMC_SA_GPU_QUICK=1 sanitize memcheck_sa 'SA_GPU_VERDICT: PASS' "${memcheck[@]}" \
    "$strict/gpu/test_sa_gpu"
  [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || stop "test_sa_gpu memcheck failed"
  local w n
  for n in 1000 1001; do
    for w in 1 4; do
      file="$OUT/racecheck_${n}_$w.csv"
      rm -f -- "$file" || stop "cannot clear $file"
      sanitize "racecheck_${n}_$w" 'rep 0:' "${racecheck[@]}" "$runner" "${common[@]}" \
        --dense "$n" --instance-seed 1 --replicas 8 --sa-warps "$w" --out "$file"
      [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || stop "racecheck n=$n w=$w failed"
    done
  done
  for name in G22 G81; do
    file="$OUT/memcheck_$name.csv"
    rm -f -- "$file" || stop "cannot clear $file"
    sanitize "memcheck_$name" 'rep 0:' "${memcheck[@]}" "$runner" "${common[@]}" \
      --instance "data/gset/$name" --replicas 64 --out "$file"
    [ "$SANITIZER_VERDICT" = ATTACHED_CLEAN ] || stop "$name memcheck failed"
  done

  local status line
  local pipeline
  measure 2>&1 | tee "$LOGDIR/measure.log" >&2
  pipeline=("${PIPESTATUS[@]}")
  status=${pipeline[0]}
  if [ "$status" -eq 130 ]; then exit 130; fi
  [ "${pipeline[1]}" -eq 0 ] || stop "cannot write measurement log"
  while IFS= read -r line; do say "$line"; done < <(grep '^REPORT ' "$LOGDIR/measure.log" |
    cut -c8-)
  [ "$status" -eq 0 ] || stop "measurement or EQ failure" "$LOGDIR/measure.log"
  git_status_line
  [ "$GIT_OK" -eq 1 ] || stop "unexpected changes"
  say "F20R2_VERDICT: PASS (total $(($(date +%s) - start_all)) s; full logs: $LOGDIR/)"
  emit_summary
}

measure() {
  "$PY" -I -B -u - "$OUT" "$NOTES" <<'PY'
import csv
import math
import shlex
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "python")
import sbmc_campaign as sc


previous = Path("results/f20/g8")
batches = {"c2_r1024": 5, "g8_r1024": 5, "g8_r4096": 3, "g8_r16384": 2}
order = tuple(batches)

out, notes = Path(sys.argv[1]), sys.argv[2]
runs = out / "runs"
names = ("G23", "G58", "G60", "G77", "K2000")


def one(path, **filters):
    with path.open(encoding="utf-8", newline="") as f:
        row, = [r for r in csv.DictReader(f) if all(r[k] == v for k, v in filters.items())]
    return row


def params(name):
    key, phase = ("dense_n2000_s1", "f07") if name == "K2000" else (name, "f11")
    root = Path("results") / phase / "e2"
    selected = one(root / "selected.csv", method="sa", tuning_instance=key)
    scale = one(root / "instances.csv", instance=key)
    a, b = float(selected["a"]), float(selected["b"])
    h, w = float(scale["h"]), float(scale["w"])
    beta0, beta1 = repr(a / h), repr(b / w)
    steps = selected["steps"]
    print(f"PARAM {name} S={steps} a={a} b={b} h={h} w={w} beta0={beta0} beta1={beta1}")
    path = "k2000/WK2000_1.rud" if name == "K2000" else "gset/" + name
    common = ["build/cuda/apps/sbmc_run", "--instance", "data/raw/" + path, "--name", name,
              "--algo", "sa", "--seed", "1", "--warmup", "1", "--beta0", beta0,
              "--beta1", beta1, "--notes", notes]
    return common, steps, int(scale["n"])


def execute(cmd):
    print("$", shlex.join(list(map(str, cmd))))
    status = subprocess.run(cmd, check=False).returncode
    if status in (-2, -15, 130, 143):
        raise SystemExit(130)
    if status:
        raise SystemExit(1)


def sweep_ms(path, name, size):
    rows = sc.read_rows(path)
    times = [float(r["t_run_ms"]) for r in rows]
    if (len(times) != 3 or not all(t > 0 and math.isfinite(t) for t in times)
            or any(r["instance"] != name or r["variant"] != "g8" or int(r["steps"]) != 50
                   or int(r["replicas"]) != size for r in rows)):
        raise ValueError(f"{path}: invalid scan")
    return statistics.median(times) / 50


def scan(config):
    winners = {}
    folder = out / "scan"
    folder.mkdir(exist_ok=True)
    for name, sizes, options in (("G23", [256, 1024, 4096, 16384, 65536], ["auto"]),
                                 ("G77", [1024, 4096, 16384], ["auto"]),
                                 ("K2000", [1024, 4096], [1, 2, 4, 8])):
        common, _, n = config[name]
        for size in sizes:
            choices = []
            for w in options:
                path = folder / f"{name}_r{size}_w{w}.csv"
                path.unlink(missing_ok=True)
                execute(common + ["--variant", "g8", "--sweeps", "50", "--replicas", str(size),
                                  "--sa-warps", str(w), "--reps", "3", "--target", "none",
                                  "--out", path])
                ms = sweep_ms(path, name, size)
                choices.append((ms, w))
                old = previous / "scan" / path.name
                ratio = f"{sweep_ms(old, name, size) / ms:.3f}" if old.exists() else "NA"
                print(f"SCAN {name} R={size} w={w} ms/sweep={ms:.5f} "
                      f"ms/sweep/1024={ms * 1024 / size:.5f} "
                      f"Gprop/s={n * size / ms / 1e6:.4f} R1/new={ratio}")
            if name == "K2000":
                winners[size] = min(choices)[1]
    a, b = winners[1024], winners[4096]
    rule = f"w={a}" if a == b else f"w={a} if R<=2048 else {b}"
    print("REPORT SCAN: INFO 16 measurements in scan/ and measure.log")
    print(f"REPORT WARPS K2000 R1024={a} R4096={b} recommended {rule}, keep auto elsewhere")


def series(config):
    done = skipped = 0
    for series_name in order:
        variant, size = series_name.split("_r")
        reps = batches[series_name]
        folder = runs / series_name
        folder.mkdir(parents=True, exist_ok=True)
        for name in names:
            common, steps, _ = config[name]
            path = folder / (name + ".csv")
            per = folder / (name + "_replicas.csv")
            tag = f"{series_name}_{name}"

            def complete():
                return (sc._complete_file(path, sc.RESULTS_COLUMNS_2, reps, tag)
                        and sc._complete_file(per, sc.REPLICA_COLUMNS, reps * int(size), None))

            if complete():
                print("SKIP", tag)
                skipped += 1
                continue
            if path.exists() or per.exists():
                print("RESTART", tag)
                path.unlink(missing_ok=True)
                per.unlink(missing_ok=True)
            opts = ["--threads", "16"] if variant == "c2" else []
            execute(common + opts + ["--variant", variant, "--replicas", size, "--sweeps", steps,
                                     "--reps", str(reps), "--target", "best-known", "--tag", tag,
                                     "--out", path, "--replica-out", per])
            if not complete():
                raise ValueError(f"{tag}: incomplete series")
            done += 1
    print(f"REPORT SERIES: PASS completed={done} skipped={skipped}")


def analyze():
    script = [sys.executable, "-I", "-B", "python/sbmc_g8.py"]
    failed = False
    for other in order[1:]:
        cmd = script + ["eq", "--a", runs / order[0], "--b", runs / other]
        status = subprocess.run(cmd, check=False).returncode
        if status in (-2, -15, 130, 143):
            raise SystemExit(130)
        failed |= bool(status)
        print(f"REPORT EQ c2_r1024 {other}: {'FAIL' if status else 'PASS'}")
    if failed:
        raise SystemExit(1)
    analysis = out / "analysis"
    execute(script + ["summary", "--runs", runs, "--out", analysis,
                      "--previous", previous / "runs"])
    with (analysis / "g8_summary.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print("REPORT SUMMARY: INFO T_batch_ms/P_s/TTS99_ms/speedup_per_replica")
    print("REPORT ORDER", *order, "R1/new(g8_r1024)")
    lookup = {(r["instance"], r["series"]): r for r in rows}
    for name in names:
        values = []
        for key in order:
            row = lookup[name, key]
            values.append("/".join(format(float(row[c]), ".4g") if row[c] else "NA"
                                   for c in ("t_batch_ms", "p_s", "tts99_ms",
                                             "speedup_per_replica")))
        ratio = lookup[name, "g8_r1024"]["previous_over_new"]
        if not ratio:
            raise ValueError(f"{name}: missing F20-R1 g8_r1024 comparison")
        print("REPORT", name, *values, f"{float(ratio):.4g}")


try:
    config = {name: params(name) for name in names}
    scan(config)
    series(config)
    analyze()
except KeyboardInterrupt:
    raise SystemExit(130)
PY
}

trap 'exit 130' INT TERM

if (( $# > 1 )); then
  echo 'usage: bash scripts/laptop/f20r2.sh [NOTES]' >&2
  exit 2
fi
NOTES=${1:-F20-R2 laptop validation}
if [[ "$NOTES" == *'<'* || "$NOTES" == *'>'* || "$NOTES" == *$'\n'* || "$NOTES" == *$'\r'* ]]; then
  echo 'NOTES must be free of angle brackets and line breaks' >&2
  exit 2
fi
run_all
