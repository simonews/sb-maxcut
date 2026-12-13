#!/usr/bin/env bash
# F16-R4: validate M2 panels on one RTX 4050. Allow 30-60 min for four clean builds,
# CTest, standalone tests, one MPI memcheck and three N=48000 runs. The unpanelled
# diagnostic can fail on large J without changing the verdict. Two ranks share GPU 0.
set -u
export LC_ALL=C

OUT=results/f16/r4
LOGDIR="$HOME/sbmc_logs/f16r4"
NVCC_BUILD=V13.4.92
POWER_SMI="${F16R4_POWER_SMI:-/mnt/c/Windows/system32/nvidia-smi.exe}"
MPIEXEC=${F16R4_MPIEXEC:-mpiexec}
MPICXX=${F16R4_MPICXX:-mpicxx}
MIN_POWER_W=55
PY=.venv/bin/python
PRESETS=(cpu-strict cpu cuda-strict cuda-mpi)
EXPECTED_TESTS=(42 42 60 68)
SANITIZER_TIMEOUT_S=3600
TEST_TIMEOUT_S=1800
BRANCH=""
TOOLKIT_ROOT=""
SANITIZER=""
POWER_W=""
GPU_CC=""
MPI_VERSION=""
NCCL_VERSION=""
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
  say "F16R4_VERDICT: FAIL (stopped; full logs: $LOGDIR/)"
  emit_summary
  exit 1
}

# first_errors LOG: up to 3 lines of LOG that name an error or a failed test.
first_errors() {
  grep -m 3 -E 'error|Error|FAILED|\*\*\*Failed|\*\*\*Exception|\*\*\*Timeout' "$1" |
    cut -c1-150
}

header() {
  local commit gpu
  commit=$(git rev-parse --short HEAD)
  gpu=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null |
    head -n 1)
  say "F16R4 estimate=30-60min $(date -u +%Y-%m-%dT%H:%M:%SZ) branch=$BRANCH" \
    "commit=$commit gpu=\"${gpu:-unknown}\" cc=$GPU_CC MPI=$MPI_VERSION" \
    "NCCL=$NCCL_VERSION NOTES=$NOTES"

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
    stop "Current Power Limit $value W is below $MIN_POWER_W W (AC, Best performance)"
  fi
  POWER_W=$value
}

# 1. Checks.
checks() {
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f scripts/laptop/f16r4.sh ]; } ||
    stop "not in the root of the repository (F16-R4 applied?)"
  BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)
  [ "$BRANCH" = fase-16 ] || stop "branch ${BRANCH:-unknown}: the procedure runs on fase-16"
  local outside entries
  entries=$(git status --porcelain --no-renames --untracked-files=all) || stop "git status failed"
  outside=$(printf '%s\n' "$entries" | grep -v -E "^.. $OUT/" |
    cut -c4- | head -n 3 | paste -sd ' ' -)
  [ -z "$outside" ] || stop "the tree is not clean, commit F16-R4 first: $outside"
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
  SANITIZER="${F16R4_SANITIZER:-$TOOLKIT_ROOT/bin/compute-sanitizer}"
  [ -x "$SANITIZER" ] ||
    stop "compute-sanitizer missing in the toolkit ($SANITIZER): run scripts/setup_cuda_pypi.sh"
  local tool
  for tool in cmake ctest ninja g++ git timeout nvidia-smi awk; do
    command -v "$tool" >/dev/null 2>&1 || stop "missing prerequisite: $tool"
  done
  if ! "$PY" -I -c 'import numpy, matplotlib' >/dev/null 2>&1; then
    stop "NumPy or matplotlib missing in .venv: run scripts/setup_python.sh"
  fi
  [ -f data/raw/k2000/WK2000_1.rud ] ||
    stop "data/raw/k2000/WK2000_1.rud missing: run scripts/fetch_data.sh --k2000"
  local instance
  for instance in G1 G22; do
    [ -s "data/gset/$instance" ] || stop "missing data/gset/$instance"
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
  local -a config=(--preset "$preset") compile=(--build --preset "$preset")
  local -a test=(--preset "$preset")
  if [ "$preset" = cuda-mpi ]; then
    config=(--preset cuda -B build/cuda-mpi -DSBMC_ENABLE_MPI=ON -DSBMC_ENABLE_NCCL=ON)
    compile=(--build build/cuda-mpi)
    test=(--test-dir build/cuda-mpi --output-on-failure)
  fi
  cmake "${config[@]}" 2>&1 | tee "${base}_configure.log" >&2
  configure=${PIPESTATUS[0]}
  log="${base}_configure.log"
  if [ "$configure" -eq 0 ]; then
    cmake "${compile[@]}" 2>&1 | tee "${base}_build.log" >&2
    build=${PIPESTATUS[0]}
    log="${base}_build.log"
    if [ "$build" -eq 0 ]; then
      ctest "${test[@]}" 2>&1 | tee "${base}_ctest.log" >&2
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

check_mpi() {
  local detail="sudo apt-get install -y openmpi-bin libopenmpi-dev"
  if ! command -v "$MPIEXEC" >/dev/null 2>&1 || ! command -v "$MPICXX" >/dev/null 2>&1; then
    stop "Open MPI tools missing. Run once: $detail"
  fi
  local version
  version=$("$MPIEXEC" --version 2>&1)
  if [[ ! "$version" =~ (Open\ MPI|OpenRTE)\)?[[:space:]]+(4\.[0-9]+\.[0-9]+) ]]; then
    stop "Open MPI 4.x required. Run once: $detail"
  fi
  MPI_VERSION=${BASH_REMATCH[2]}
}

check_nccl() {
  local root="$TOOLKIT_ROOT/../nccl" log="$LOGDIR/setup_nccl.log"
  if [ ! -d "$root" ]; then
    progress "install NCCL in the toolkit venv"
    scripts/setup_nccl_pypi.sh >"$log" 2>&1 || stop "NCCL setup failed" "$log"
  fi
  [ -f "$root/include/nccl.h" ] && [ -f "$root/lib/libnccl.so.2" ] ||
    stop "incomplete NCCL: run scripts/setup_nccl_pypi.sh"
  NCCL_VERSION=$(awk '$1 == "#define" { d[$2]=$3 }
    END { print d["NCCL_MAJOR"] "." d["NCCL_MINOR"] "." d["NCCL_PATCH"] }' "$root/include/nccl.h")
  [ "$NCCL_VERSION" = 2.28.9 ] ||
    stop "NCCL $NCCL_VERSION, expected 2.28.9: run scripts/setup_nccl_pypi.sh"
}

standalone() {
  local label="$1" tag="$2" parts="$3" summary value part result=PASS status
  local log="$LOGDIR/$1.log"
  shift 3
  progress "$label"
  timeout -k 10 "$TEST_TIMEOUT_S" "$@" 2>&1 | tee "$log" >&2
  status=${PIPESTATUS[0]}
  summary=$(grep -m 1 "^${tag}_SUMMARY: " "$log")
  [ "$status" -eq 0 ] && grep -qx "${tag}_VERDICT: PASS" "$log" || result=FAIL
  for part in $parts; do
    value=$(grep -o " $part=[0-9]*/[0-9]*" <<<"$summary" | cut -d= -f2)
    if [ "$part" = ERR ] && [[ $label == *_NP1 ]]; then
      [ "$value" = 0/0 ] || result=FAIL
    elif ! [[ "$value" =~ ^([1-9][0-9]*)/([1-9][0-9]*)$ ]] ||
      [ "${BASH_REMATCH[1]}" != "${BASH_REMATCH[2]}" ]; then
      result=FAIL
    fi
  done
  [ "$(grep -o ' T9=[0-9]*/[0-9]*' <<<"$summary")" = ' T9=30/30' ] || result=FAIL
  say "$label: $result (${summary#*: }; exit $status)"
  [ "$result" = PASS ] || say "  see: $log"
  [ "$result" = PASS ]
}

memcheck() {
  local label="$1" expected="$2" tag="$3" log="$LOGDIR/sanitizer_$1.log"
  local status count zero message mode=ATTACHED_CLEAN
  shift 3
  progress "compute-sanitizer $label"
  timeout -k 10 "$SANITIZER_TIMEOUT_S" "$@" 2>&1 | tee "$log" >&2
  status=${PIPESTATUS[0]}
  count=$(grep -c 'ERROR SUMMARY: [0-9][0-9]* error' "$log")
  zero=$(grep -c 'ERROR SUMMARY: 0 errors' "$log")
  message=$(grep -m 1 -o -E 'Failed to initialize WDDM debugger interface|Device not supported' \
    "$log")
  if [ -n "$message" ]; then
    mode=NOT_ATTACHED
  elif [ "$status" -ne 0 ] || [ "$count" -ne "$expected" ] || [ "$count" -ne "$zero" ] ||
    ! grep -Fxq "$tag: PASS" "$log"; then
    mode=ERRORS
  fi
  say "SANITIZER_$label: $mode (exit $status, zero-error reports $zero/$expected)"
  [ "$mode" = ATTACHED_CLEAN ] || say "  see: $log"
  [ "$mode" = ATTACHED_CLEAN ]
}

# Compare just the per-replica quantities and their global indices.
compare_results() {
  "$PY" -I -B - "$@" "$(pwd)/python" <<'PY'
import csv
import math
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[-1])
from sbmc_tts import REPLICA_COLUMNS, RESULTS_COLUMNS_2

replicas, tag = int(sys.argv[1]), sys.argv[2]

def load(prefix, ranks, variant):
    with open(prefix + ".csv", newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source, strict=True)
        if reader.fieldnames != RESULTS_COLUMNS_2:
            raise ValueError(f"{prefix}: expected results schema 2")
        summary = list(reader)
    if len(summary) != 1 or any(int(r["ranks"]) != ranks for r in summary):
        raise ValueError(f"{prefix}: expected 1 result with {ranks} rank(s)")
    if any(row["variant"] != variant or int(row["replicas"]) != replicas or
           int(row["rep"]) != k or int(row["first_replica"]) != k * replicas
           for k, row in enumerate(summary)):
        raise ValueError(f"{prefix}: inconsistent variant or repetition")
    run, comm = (float(summary[0][key]) for key in ("t_run_ms", "t_comm_ms"))
    if not all(math.isfinite(x) and x >= 0 for x in (run, comm)):
        raise ValueError(f"{prefix}: invalid timing")
    path = Path(prefix + "_replicas.csv")
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source, strict=True)
        if reader.fieldnames != REPLICA_COLUMNS:
            raise ValueError(f"{path}: expected replica schema 1")
        raw = list(reader)
        if any(row["variant"] != variant for row in raw):
            raise ValueError(f"{path}: wrong variant")
        rows = [tuple(int(r[key]) for key in ("rep", "replica", "best_cut", "best_step",
                                              "final_cut")) for r in raw]
    if len(rows) != replicas or any(row[:2] != (0, k) for k, row in enumerate(rows)):
        raise ValueError(f"{path}: unexpected replica count or order")
    return rows, run, comm

try:
    expected, t1, c1 = load(tag + "_nccl_np1", 1, "m2-nccl")
    got, t2, c2 = load(tag + "_mpi_np2", 2, "m2-mpi")
    for k, (a, b) in enumerate(zip(expected, got)):
        if a != b:
            raise ValueError(f"mpi_np2 differs at replica {k}: {b} vs {a}")
    print(f"nccl_np1 run={t1:.3f} comm={c1:.3f} mpi_np2 run={t2:.3f} comm={c2:.3f} ms")
except (OSError, ValueError, TypeError, csv.Error) as exc:
    print(exc)
    sys.exit(1)
PY
}

# Both ranks share the GPU. Account for all padded INT8 rows plus one GiB of headroom.
large_run() {
  local label=$1 name=$2 np=$3 exchange=$4
  shift 4
  local path="$OUT/large_$name" log="$LOGDIR/$name.log" free status reason
  local tiles=$(( (48000 + 128*np - 1) / (128*np) ))
  local padded=$(( tiles * 128 * np ))
  local need=$(( (padded*padded + 1048575) / 1048576 + 1024 ))
  rm -f -- "$path.csv" "${path}_replicas.csv" || stop "cannot clear previous $name CSVs"
  progress "$label"
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 |
    head -n 1 | tr -d ' \r')
  echo "free_mib=$free required_mib=$need" >"$log"
  if ! [[ "$free" =~ ^[0-9]+$ ]]; then
    say "$label: FAIL (cannot read GPU memory)"
    return 1
  fi
  if ((free < need)); then
    say "$label: SKIPPED (memoria) free=$free MiB required=$need MiB"
    return 77
  fi
  timeout -k 10 "$TEST_TIMEOUT_S" "$MPIEXEC" -n "$np" --oversubscribe \
    build/cuda-mpi/apps/sbmc_multi --mode m2 --exchange "$exchange" --variant g2 \
    --dense 48000 --instance-seed 1 --replicas 64 --algo dsb --dt 1.25 --c0 0.001 \
    --steps 20 --seed 1 --reps 1 --warmup 0 --target none --gpu-check device \
    --out "$path.csv" --replica-out "${path}_replicas.csv" --notes "$NOTES" "$@" 2>&1 |
    tee -a "$log" >&2
  status=${PIPESTATUS[0]}
  if ((status != 0)); then
    reason=$(grep '^sbmc_multi:' "$log" | grep -v ' m2 call=' | head -n 1 | cut -c1-180)
    say "$label: FAIL (${reason:-exit $status}; see $log)"
    return 1
  fi
  say "$label: PASS (free=$free MiB; see $log)"
}

application() {
  local a b detail
  large_run REPRO_PANEL0 repro 1 nccl --panel-bytes 0 || true
  large_run LARGE_NCCL_NP1 nccl_np1 1 nccl
  a=$?
  large_run LARGE_MPI_NP2 mpi_np2 2 mpi
  b=$?
  if ((a == 1 || b == 1)); then
    say "EQUAL_LARGE: FAIL (required run failed)"
    return 1
  elif ((a == 77 || b == 77)); then
    say "EQUAL_LARGE: SKIPPED (memoria)"
  elif detail=$(compare_results 64 "$OUT/large"); then
    say "EQUAL_LARGE: PASS (64 replicas; $detail)"
  else
    say "EQUAL_LARGE: FAIL ($detail)"
    return 1
  fi
}

run_all() {
  local start=$SECONDS i np verdict=FAIL ok=1 name
  while IFS= read -r name; do unset "$name"; done < <(compgen -v OMP_)
  checks
  mkdir -p "$OUT" "$LOGDIR" || stop "cannot create output folders"
  OUT_READY=1
  check_mpi
  power_check
  check_nccl
  cp -- "$LOGDIR/power.log" "$OUT/power.txt" || stop "cannot write power.txt"
  header
  say "POWER: PASS (Current Power Limit $POWER_W W, minimum $MIN_POWER_W W)"
  printf 'nvcc=%s mpi=%s toolkit_root=%s\n' "$NVCC_BUILD" "$MPI_VERSION" "$TOOLKIT_ROOT" \
    >"$OUT/build_summary.txt" || stop "cannot write build_summary.txt"

  printf 'nccl=%s\n' "$NCCL_VERSION" >>"$OUT/build_summary.txt" || stop "cannot record NCCL"

  for i in "${!PRESETS[@]}"; do
    build_preset "${PRESETS[i]}" "${EXPECTED_TESTS[i]}"
    [ "$BUILD_VERDICT" = PASS ] || ok=0
  done
  [ "$ok" -eq 1 ] || stop "a build or CTest failed"
  local m2=build/cuda-mpi/tests/multi/test_m2
  for np in 1 2 3; do
    standalone "TEST_M2_NP$np" M2 "H T9 PROD ERR PANEL" "$MPIEXEC" -n "$np" --oversubscribe \
      "$m2" --exchange mpi || ok=0
  done
  standalone TEST_M2_NCCL_NP1 M2 "H T9 PROD ERR PANEL" "$MPIEXEC" -n 1 --oversubscribe \
    "$m2" --exchange nccl || ok=0
  local -a sanitizer=("$SANITIZER" --tool memcheck --error-exitcode 1 --report-api-errors no)
  memcheck M2_NP2 2 M2_VERDICT "$MPIEXEC" -n 2 --oversubscribe "${sanitizer[@]}" \
    "$m2" --exchange mpi || ok=0
  application || ok=0
  if tar -czf "$LOGDIR.tar.gz" -C "$LOGDIR" .; then
    say "LOG_ARCHIVE: $LOGDIR.tar.gz"
  else
    say "LOG_ARCHIVE: FAIL"
    ok=0
  fi
  git_status_line
  if [ "$ok" -eq 1 ] && [ "$GIT_OK" -eq 1 ]; then
    verdict=PASS
  fi
  say "F16R4_VERDICT: $verdict (total $((SECONDS - start)) s; full logs: $LOGDIR/)"
  emit_summary
  [ "$verdict" = PASS ]
}

trap 'exit 130' INT TERM
if (( $# > 1 )); then
  echo 'usage: bash scripts/laptop/f16r4.sh [NOTES]' >&2
  exit 2
fi
NOTES=${1:-F16-R4 M2 panel validation}
if [[ "$NOTES" == *'<'* || "$NOTES" == *'>'* || "$NOTES" == *$'\n'* || "$NOTES" == *$'\r'* ]]; then
  echo 'NOTES must be one line without angle brackets' >&2
  exit 2
fi
run_all
