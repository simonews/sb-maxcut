#!/usr/bin/env bash
# F20-R3. Commit first on fase-20. Local correctness only, two MPI ranks share one GPU.
# Estimate 28-50 min: 14-18 min for the four F20-R2 build/test presets, 6-10 for
# cuda-mpi with CTest, 4-9 for standalone tests and 44 comparisons (F20-R3 workload),
# 6 local timings at 30-90 s each (3-9 min) and 1-4 min for the small memcheck.
# stdout matches results/f20/m3/summary.txt after preflight. Logs: ~/sbmc_logs/f20r3/.
# Exit 0: PASS, 1: FAIL or STOP, 2: arguments, 130: interrupted.
set -u
export LC_ALL=C

OUT=results/f20/m3
LOGDIR="$HOME/sbmc_logs/f20r3"
NVCC_BUILD=V13.4.92
POWER_SMI="${F20R3_POWER_SMI:-/mnt/c/Windows/system32/nvidia-smi.exe}"
MPIEXEC=${F20R3_MPIEXEC:-mpiexec}
MPICXX=${F20R3_MPICXX:-mpicxx}
MIN_POWER_W=55
PY=.venv/bin/python
PRESETS=(cpu-strict cpu cuda-strict cuda cuda-mpi)
EXPECTED_TESTS=(47 47 69 69 77)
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
  say "F20R3_VERDICT: FAIL (stopped; full logs: $LOGDIR/)"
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
  say "F20R3 estimate=28-50min $(date -u +%Y-%m-%dT%H:%M:%SZ) branch=$BRANCH" \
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
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f scripts/laptop/f20r3.sh ]; } ||
    stop "not in the root of the repository (F20-R3 applied?)"
  BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)
  [ "$BRANCH" = fase-20 ] || stop "branch ${BRANCH:-unknown}: the procedure runs on fase-20"
  local outside entries
  entries=$(git status --porcelain --no-renames --untracked-files=all) || stop "git status failed"
  outside=$(printf '%s\n' "$entries" | grep -v -E "^.. $OUT/" |
    cut -c4- | head -n 3 | paste -sd ' ' -)
  [ -z "$outside" ] || stop "the tree is not clean, commit F20-R3 first: $outside"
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
  SANITIZER="${F20R3_SANITIZER:-$TOOLKIT_ROOT/bin/compute-sanitizer}"
  local tool
  for tool in cmake ctest ninja g++ git timeout nvidia-smi awk; do
    command -v "$tool" >/dev/null 2>&1 || stop "missing prerequisite: $tool"
  done
  if ! "$PY" -I -c 'import numpy, matplotlib' >/dev/null 2>&1; then
    stop "NumPy or matplotlib missing in .venv: run scripts/setup_python.sh"
  fi
  for tool in G1 G22 G81; do
    [ -s "data/gset/$tool" ] || stop "missing data/gset/$tool: run scripts/fetch_data.sh"
  done
  for tool in gset/G23 gset/G58 gset/G60 gset/G77 k2000/WK2000_1.rud; do
    [ -s "data/raw/$tool" ] || stop "missing data/raw/$tool: run scripts/fetch_data.sh"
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
  if [ ! -f "$root/include/nccl.h" ] || [ ! -f "$root/lib/libnccl.so.2" ]; then
    stop "incomplete NCCL: run scripts/setup_nccl_pypi.sh"
  fi
  NCCL_VERSION=$(awk '$1 == "#define" { d[$2]=$3 }
    END { print d["NCCL_MAJOR"] "." d["NCCL_MINOR"] "." d["NCCL_PATCH"] }' "$root/include/nccl.h")
  [ "$NCCL_VERSION" = 2.28.9 ] ||
    stop "NCCL $NCCL_VERSION, expected 2.28.9: run scripts/setup_nccl_pypi.sh"
}

standalone() {
  local label="$1" backend="$2" np="$3" log="$LOGDIR/$1.log" status old new err=3/3
  progress "$label"
  timeout -k 10 "$TEST_TIMEOUT_S" "$MPIEXEC" -n "$np" --oversubscribe \
    build/cuda-mpi/tests/multi/test_m2 --exchange "$backend" 2>&1 | tee "$log" >&2
  status=${PIPESTATUS[0]}
  old=$(grep -m 1 '^M2_SUMMARY: ' "$log")
  new=$(grep -m 1 '^M3_SUMMARY: ' "$log")
  [ "$np" = 1 ] && err=0/0
  if [ "$status" = 0 ] && grep -qx 'M2_VERDICT: PASS' "$log" &&
    grep -qx 'M3_VERDICT: PASS' "$log" &&
    [ "$old" = "M2_SUMMARY: H=8/8 T9=30/30 PROD=1/1 ERR=$err PANEL=6/6" ] &&
    [ "$new" = "M3_SUMMARY: DEVICE=40/40 HOST=40/40" ]; then
    say "$label: PASS ($old; $new)"
  else
    say "$label: FAIL ($old; $new; exit $status; see $log)"
    return 1
  fi
}

# One fresh pair of CSVs per solver and configuration.
sample() {
  local name="$1" path="$OUT/$1" log="$LOGDIR/$1.log"
  shift
  progress "$name"
  rm -f -- "$path.csv" "${path}_replicas.csv" || stop "cannot clear previous $name CSVs"
  timeout -k 10 "$TEST_TIMEOUT_S" "$@" --algo dsb --variant g2 --seed 7 --target none \
    --notes "$NOTES" --out "$path.csv" --replica-out "${path}_replicas.csv" >"$log" 2>&1
}

# Compare all replica columns except timestamp and solver label. Validate both schemas.
check_csv() {
  "$PY" -I -B - "$OUT/$1" "$2" "$3" "$4" "$5" "${6:-}" "$PWD/python" <<'PY'
import csv
import math
import sys

sys.path.insert(0, sys.argv[-1])
from sbmc_tts import REPLICA_COLUMNS, RESULTS_COLUMNS_2  # noqa: E402

path, variant, ranks, width, count, ref = sys.argv[1:-1]
r, reps = int(width), int(count)


def read(file, fields, size):
    with open(file, newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source, strict=True)
        if reader.fieldnames != fields:
            raise ValueError(f"{file}: invalid header")
        rows = list(reader)
    if len(rows) != size or any(None in a or None in a.values() for a in rows):
        raise ValueError(f"{file}: invalid row count or width")
    return rows


def replicas(prefix):
    return read(prefix + "_replicas.csv", REPLICA_COLUMNS, r * reps)


try:
    summary = read(path + ".csv", RESULTS_COLUMNS_2, reps)
    for k, row in enumerate(summary):
        if (row["variant"], row["ranks"], row["replicas"], row["rep"],
                row["first_replica"]) != (variant, ranks, width, str(k), str(k*r)):
            raise ValueError("unexpected run metadata")
        run = float(row["t_run_ms"])
        comm = float(row["t_comm_ms"]) if variant != "g2" else 0
        if not all(math.isfinite(x) and x >= 0 for x in (run, comm)):
            raise ValueError("invalid run or communication time")
        if reps == 1:
            print(f"t_run_ms={run:.3f} comm_ms={comm:.3f}")
    rows = replicas(path)
    expected = replicas(ref) if ref else None
    for i, a in enumerate(rows):
        if a["variant"] != variant or (int(a["rep"]), int(a["replica"])) != (i // r, i):
            raise ValueError(f"invalid label or order at replica {i}")
        for key in ("best_cut", "best_step", "final_cut"):
            int(a[key])
        if expected is not None:
            for key in REPLICA_COLUMNS:
                if key not in ("variant", "timestamp") and a[key] != expected[i][key]:
                    raise ValueError(f"replica {i} differs in {key}")
except (OSError, ValueError, TypeError, csv.Error) as exc:
    print(exc)
    sys.exit(1)
PY
}

equal_case() {
  local label="$1" dt="$2" mode backend np c suffix name base ref detail
  shift 2
  local -a opts=(--replicas 8 --steps 50 --dt "$dt" --warmup 1 --reps 3 "$@") cmd flags
  name="${label}_g2"
  if ! sample "$name" build/cuda-mpi/apps/sbmc_run --no-telemetry "${opts[@]}"; then
    say "EQUAL_M3_$label: FAIL (see $LOGDIR/$name.log)"
    return 1
  fi
  if ! detail=$(check_csv "$name" g2 1 8 3); then
    say "EQUAL_M3_$label: FAIL ($name: $detail)"
    return 1
  fi
  for mode in mpi_np1 mpi_np2 nccl_np1; do
    backend=${mode%%_*}
    np=${mode##*np}
    cmd=("$MPIEXEC" -n "$np" --oversubscribe build/cuda-mpi/apps/sbmc_multi
      --exchange "$backend" "${opts[@]}")
    base="${label}_${mode}_m2"
    if ! sample "$base" "${cmd[@]}" --mode m2; then
      say "EQUAL_M3_$label: FAIL (see $LOGDIR/$base.log)"
      return 1
    fi
    if ! detail=$(check_csv "$base" "m2-$backend" "$np" 8 3 "$OUT/${label}_g2"); then
      say "EQUAL_M3_$label: FAIL ($base: $detail)"
      return 1
    fi
    for c in 1 2 4; do
      for suffix in "" -bits; do
        name="${label}_${mode}_c$c$suffix"
        flags=()
        [ -n "$suffix" ] && flags+=(--sign-bits)
        if ! sample "$name" "${cmd[@]}" --mode m3 --replica-blocks "$c" "${flags[@]}"; then
          say "EQUAL_M3_$label: FAIL (see $LOGDIR/$name.log)"
          return 1
        fi
        ref="$OUT/${label}_g2"
        if [ "$c$suffix" = 1 ]; then
          ref="$OUT/$base"  # M2 already matched G2 for this backend and rank count.
        fi
        if ! detail=$(check_csv "$name" "m3-$backend-c$c$suffix" "$np" 8 3 "$ref"); then
          say "EQUAL_M3_$label: FAIL ($name: $detail)"
          return 1
        fi
      done
    done
  done
  say "EQUAL_M3_$label: PASS (24 replicas each, 18 M3 and 3 M2 runs vs G2, M3 c1 vs M2)"
}

local_timing() {
  local c suffix name detail
  local -a flags
  say "LOCAL_TIMING: INFO (MPI np2, one shared GPU, n=20000 R=1024 M=50, no scaling claim)"
  for c in 1 2 4; do
    for suffix in "" -bits; do
      name="local_c$c$suffix"
      flags=()
      [ -n "$suffix" ] && flags+=(--sign-bits)
      if ! sample "$name" "$MPIEXEC" -n 2 --oversubscribe build/cuda-mpi/apps/sbmc_multi \
        --mode m3 --exchange mpi --replica-blocks "$c" "${flags[@]}" --dense 20000 \
        --instance-seed 1 --dt 1.25 --replicas 1024 --steps 50 --reps 1 --warmup 0; then
        say "LOCAL_TIMING: INFO ($name unavailable, see $LOGDIR/$name.log)"
      elif detail=$(check_csv "$name" "m3-mpi-c$c$suffix" 2 1024 1); then
        say "LOCAL_TIMING: INFO m3-mpi-c$c$suffix $detail"
      else
        say "LOCAL_TIMING: INFO ($name unavailable: $detail)"
      fi
    done
  done
}

memcheck() {
  local log="$LOGDIR/memcheck.log" status reason
  if [ ! -x "$SANITIZER" ]; then
    say "SANITIZER_M3: SKIP (compute-sanitizer missing at $SANITIZER)"
    return
  fi
  progress "M3 memcheck"
  timeout -k 10 "$SANITIZER_TIMEOUT_S" "$MPIEXEC" -n 1 --oversubscribe "$SANITIZER" \
    --tool memcheck --error-exitcode 1 --report-api-errors no build/cuda-mpi/apps/sbmc_multi \
    --mode m3 --exchange mpi --replica-blocks 2 --sign-bits --algo dsb --variant g2 \
    --dense 1000 --instance-seed 1 --replicas 8 --steps 5 --dt 1.25 --target none \
    --notes "$NOTES" >"$log" 2>&1
  status=$?
  reason=$(grep -m 1 -o -E 'Failed to initialize WDDM debugger interface|Device not supported' \
    "$log")
  if grep -Eq 'ERROR SUMMARY: [1-9][0-9]* error' "$log"; then
    say "SANITIZER_M3: FAIL (memcheck errors, see $log)"
    return 1
  elif [ -n "$reason" ]; then
    say "SANITIZER_M3: SKIP ($reason, see $log)"
  elif [ "$status" = 0 ] && grep -q '^rep 0:' "$log" &&
    grep -q 'ERROR SUMMARY: 0 errors' "$log"; then
    say "SANITIZER_M3: PASS (MPI np1, c2, bits, 0 errors)"
  else
    say "SANITIZER_M3: FAIL (exit $status, see $log)"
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
  local preset file part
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
  for np in 1 2; do
    standalone "TEST_M2_MPI_NP$np" mpi "$np" || ok=0
  done
  standalone TEST_M2_NCCL_NP1 nccl 1 || ok=0
  local equal=PASS
  equal_case dense3000 1.25 --dense 3000 --instance-seed 1 || equal=FAIL
  equal_case G22 0.5 --instance data/gset/G22 || equal=FAIL
  say "EQUAL_M3: $equal"
  [ "$equal" = PASS ] || ok=0
  local_timing
  memcheck || ok=0
  git_status_line
  if [ "$ok" -eq 1 ] && [ "$GIT_OK" -eq 1 ]; then
    verdict=PASS
  fi
  say "F20R3_VERDICT: $verdict (total $((SECONDS - start)) s; full logs: $LOGDIR/)"
  emit_summary
  [ "$verdict" = PASS ]
}

trap 'exit 130' INT TERM
if (( $# > 1 )); then
  echo 'usage: bash scripts/laptop/f20r3.sh [NOTES]' >&2
  exit 2
fi
NOTES=${1:-F20-R3 local MPI and NCCL validation}
if [[ "$NOTES" == *'<'* || "$NOTES" == *'>'* || "$NOTES" == *$'\n'* || "$NOTES" == *$'\r'* ]]; then
  echo 'NOTES must be one line without angle brackets' >&2
  exit 2
fi
run_all
