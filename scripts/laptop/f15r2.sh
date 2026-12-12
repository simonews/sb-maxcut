#!/usr/bin/env bash
# F15-R2: E7 crossover, real points, GPU profiles and the selected E2 dSB configurations.
# Run on fase-15 from the repository root, after committing the delivery.
# Budget about 60 minutes (rough estimate). At 20 steps x 4 calls, the F15-R1 worst
# point is 4 * (44.6 s prep + 20 * 0.588 s) = 225 s for one G5 point. The stop
# rule limits each arm to two points beyond its first >2x ratio. Use 12 arms x
# 9 sparse points x 10 s average = 18 min, 30 G2 controls x 4 s = 2 min,
# 180 real invocations x 2 s = 6 min, ~5 min E2 TTS, and ~20 min build, Nsight
# and headroom. Times depend on the crossover and preprocessing at the last points.
# Repeat the command to resume the G5 and G2 TTS campaigns.
set -u
export LC_ALL=C

OUT=results/f15/r2
GSET_OUT=results/f15/gset
E2=results/f11/e2
LOGDIR="$HOME/sbmc_logs/f15r2"
ESTIMATE_MIN=60
NVCC_BUILD=V13.4.92
POWER_SMI="${F15R2_POWER_SMI:-/mnt/c/Windows/system32/nvidia-smi.exe}"
MIN_POWER_W=55
NCU_ROOT="${F15R2_NCU_ROOT:-/opt/nvidia/nsight-compute}"
NCU_TIMEOUT_S=3600
PY=.venv/bin/python
RUN="${F15R2_RUN:-build/cuda/apps/sbmc_run}"
BENCH="${F15R2_BENCH:-build/cuda/apps/sbmc_bench}"
SMOKE="${F15R2_SMOKE:-build/cuda/tests/smoke/smoke_simt}"
K2000=data/raw/k2000/WK2000_1.rud
read -r -a PRESETS <<<"${F15R2_PRESETS:-cuda}"
SIZES=(8000 20000)
REPLICAS=(1 16 64 256 1024 2048)
DENSITIES=(0.0001 0.0002 0.0005 0.001 0.002 0.005 0.01 0.02 0.05 0.1 0.2 0.5)
REAL_INSTANCES=(G1 G2 G11 G12 G14 G15 G22 G43 G48 G55 G63 G70 G81 G77 K2000)
NCU_DONE=()
SUMMARY=()
OUT_READY=0
BRANCH=""
TOOLKIT_ROOT=""
POWER_W=""
GPU_CC=""
NCU=""
NCU_VERSION=""
BUILD_VERDICT=""
GIT_OK=0

WINDOW_BEFORE=2   # launches profiled before the first balance_kernel of pass 1
WINDOW_AFTER=3    # and after the second
NCU_METRICS=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum
NCU_METRICS="$NCU_METRICS,lts__t_sectors_op_read.sum"
NCU_METRICS="$NCU_METRICS,sm__throughput.avg.pct_of_peak_sustained_elapsed"
NCU_METRICS="$NCU_METRICS,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"
# The columns of the raw page read by python/sbmc_g5.py, and the L2 read
# sectors, asked with --metrics, hence required by the smoke test.
NCU_COLUMNS='ID,Kernel Name,gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum'
NCU_COLUMNS="$NCU_COLUMNS,sm__throughput.avg.pct_of_peak_sustained_elapsed"
NCU_COLUMNS="$NCU_COLUMNS,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"
NCU_COLUMNS="$NCU_COLUMNS,lts__t_sectors_op_read.sum"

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
    elif [[ "$line" == STOP:* ]]; then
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
  say "F15R2_VERDICT: FAIL (stopped; full logs: $LOGDIR/)"
  emit_summary
  exit 1
}

fail() {
  local section="$1" detail="$2"
  say "$section: FAIL ($detail)"
  say "F15R2_VERDICT: FAIL (full logs: $LOGDIR/)"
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
  say "F15R2 $(date -u +%Y-%m-%dT%H:%M:%SZ) branch=$BRANCH commit=$commit cpu=\"$cpu\"" \
    "nproc=$(nproc) OMP=${omp:-none} gpu=\"${gpu:-unknown}\" cc=$GPU_CC ncu=$NCU_VERSION" \
    "estimate=${ESTIMATE_MIN}min NOTES=$NOTES"
}

# The power limit: the first "Current Power Limit" of nvidia-smi.exe -q -d POWER of Windows (the
# query --query-gpu=power.limit gives [N/A] in WSL on this laptop). Sets POWER_W or stops.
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

ncu_check() {
  local newest listing
  NCU="${F15R2_NCU:-}"
  if [ -z "$NCU" ]; then
    newest=$(find "$NCU_ROOT" -mindepth 2 -maxdepth 2 -name ncu \( -type f -o -type l \) \
      2>/dev/null | sort -V | tail -n 1)
    NCU=${newest:-$NCU_ROOT/<version>/ncu}
  fi
  [ -x "$NCU" ] ||
    stop "Nsight Compute missing ($NCU): install Nsight Compute: see the block of cldArchitect"
  NCU_VERSION=$("$NCU" --version 2>&1 | grep -m 1 -o 'Version [0-9][0-9.]*' | cut -d' ' -f2)
  NCU_VERSION=${NCU_VERSION:-unknown}
  if ! listing=$("$NCU" --list-sections 2>&1); then
    printf '%s\n' "$listing" >"$LOGDIR/ncu_sections.log"
    stop "ncu --list-sections failed" "$LOGDIR/ncu_sections.log"
  fi
  printf '%s\n' "$listing" >"$LOGDIR/ncu_sections.log"
}

real_path() {
  case "$1" in
    G77) printf '%s\n' data/raw/gset/G77 ;;
    K2000) printf '%s\n' "$K2000" ;;
    *) printf 'data/gset/%s\n' "$1" ;;
  esac
}

outside_results() {
  grep -v -E "^.. ($OUT|$GSET_OUT)/" | cut -c4- | head -n 3 | paste -sd ' ' -
}

checks() {
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f scripts/laptop/f15r2.sh ]; } ||
    stop "not in the repository root (F15-R2 applied?)"
  BRANCH=$(git branch --show-current)
  [ "$BRANCH" = fase-15 ] || stop "branch ${BRANCH:-unknown}: the procedure runs on fase-15"
  local status outside
  status=$(git status --porcelain --no-renames --untracked-files=all) ||
    stop "git status failed"
  outside=$(printf '%s\n' "$status" | outside_results)
  [ -z "$outside" ] || stop "the tree is not clean, commit F15-R2 first: $outside"
  [ -f CMakeUserPresets.json ] ||
    stop "CMakeUserPresets.json missing: run scripts/setup_cuda_pypi.sh"
  local preset
  [ "${#PRESETS[@]}" -gt 0 ] || stop "F15R2_PRESETS is empty"
  for preset in "${PRESETS[@]}"; do
    case "$preset" in
      cpu | cpu-strict | cuda | cuda-strict | t4 | t4-strict) ;;
      *) stop "unknown preset $preset in F15R2_PRESETS" ;;
    esac
  done
  TOOLKIT_ROOT=$(sed -n \
    's/^[[:space:]]*"toolkit-root":[[:space:]]*"\(.*\)",\{0,1\}[[:space:]]*$/\1/p' \
    CMakeUserPresets.json)
  [ -x "$TOOLKIT_ROOT/bin/nvcc" ] ||
    stop "no nvcc in '$TOOLKIT_ROOT'; run scripts/setup_cuda_pypi.sh"
  local nvcc
  nvcc=$("$TOOLKIT_ROOT/bin/nvcc" --version 2>&1 | grep -o 'V[0-9][0-9.]*' | tail -n 1)
  [ "$nvcc" = "$NVCC_BUILD" ] || stop "nvcc ${nvcc:-unknown}, expected $NVCC_BUILD"
  local tool
  for tool in cmake ctest ninja g++ git timeout nvidia-smi awk; do
    command -v "$tool" >/dev/null 2>&1 || stop "missing prerequisite: $tool"
  done
  "$PY" -I -B -c 'import numpy, matplotlib' >/dev/null 2>&1 ||
    stop "NumPy or matplotlib missing in .venv: run scripts/setup_python.sh"
  local name path
  for name in "${REAL_INSTANCES[@]}"; do
    path=$(real_path "$name")
    [ -s "$path" ] || stop "$path missing"
  done
  for name in G23 G58 G60; do
    [ -s "data/raw/gset/$name" ] || stop "data/raw/gset/$name missing"
  done
  for name in selected.csv e2_summary.csv instances.csv; do
    [ -s "$E2/$name" ] || stop "$E2/$name missing"
  done
  GPU_CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null |
    head -n 1 | tr -d ' \r')
  [ "$GPU_CC" = 8.9 ] ||
    stop "GPU 0 has compute capability '${GPU_CC:-unknown}': expected 8.9 (RTX 4050 Laptop)"
}

# 2. build_preset PRESET EXPECTED: build from scratch and ctest, as in f12r2.sh; one BUILD line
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
    stop "cannot clear logs for $preset"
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

# The options of ncu for the smoke test and the profiles: sections and metrics.
ncu_options() {
  printf '%s\n' --clock-control none --target-processes all --section SpeedOfLight \
    --section MemoryWorkloadAnalysis
  printf '%s\n' --metrics "$NCU_METRICS"
}

# ncu_export REPORT CSV LOG: the raw page of REPORT in CSV (base units); 0 when it has a header
# and at least one more line (the analysis checks the rest).
ncu_export() {
  "$NCU" -i "$1" --csv --page raw --print-units base >"$2" 2>>"$3" &&
    [ "$(grep -c -v '^==' "$2")" -ge 2 ]
}

# The smoke test of Nsight Compute (after the builds, before anything long): one launch of
# smoke_simt with the options of the profiles; STOP without access to the counters (with the
# remedy) or when the raw page lacks a column read by sbmc_g5.py.
ncu_smoke() {
  local log="$LOGDIR/ncu_smoke.log" raw="$LOGDIR/ncu_smoke_raw.csv" status missing
  local -a options
  mapfile -t options < <(ncu_options)
  progress "Nsight Compute smoke test on smoke_simt"
  [ -x "$SMOKE" ] || stop "$SMOKE missing: the build of cuda failed"
  rm -f -- "$LOGDIR/ncu_smoke.ncu-rep" "$raw"
  timeout -k 10 600 "$NCU" "${options[@]}" --launch-count 1 -f -o "$LOGDIR/ncu_smoke" \
    "$SMOKE" >"$log" 2>&1
  status=$?
  if grep -q -E 'ERR_NVGPUCTRPERM|permission to access NVIDIA GPU Performance Counters' "$log"; then
    stop "Nsight Compute has no access to the GPU performance counters (ERR_NVGPUCTRPERM): NVIDIA$(
      ) Control Panel or NVIDIA App on Windows: Developer, Manage GPU Performance Counters, allow$(
      ) access to all users" "$log"
  fi
  if [ "$status" -ne 0 ] || [ ! -f "$LOGDIR/ncu_smoke.ncu-rep" ] ||
    ! ncu_export "$LOGDIR/ncu_smoke.ncu-rep" "$raw" "$log"; then
    stop "ncu cannot profile smoke_simt (exit $status)" "$log"
  fi
  missing=$("$PY" -I -B - "$raw" "$NCU_COLUMNS" <<'PY'
import csv
import sys
with open(sys.argv[1], newline='', encoding='utf-8') as source:
    lines = [line for line in source.read().splitlines() if line and not line.startswith('==')]
header = next(csv.reader(lines[:1]), [])
print(' '.join(c for c in sys.argv[2].split(',') if c not in header))
PY
  )
  [ -z "$missing" ] ||
    stop "the raw page of ncu has no column $missing (read by python/sbmc_g5.py)" "$raw"
}

roofs() {
  local kind status=() counts rc
  for kind in bandwidth compute; do
    progress "sbmc_bench $kind"
    "$BENCH" "$kind" --round 1 --notes "$NOTES" --out "$OUT/micro.csv" 2>&1 |
      tee "$LOGDIR/bench_$kind.log" >&2
    status+=("${PIPESTATUS[0]}")
  done
  counts=$("$PY" -I -B - "$OUT/micro.csv" "$(pwd)/python" <<'PY'
import csv
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[2])
from sbmc_micro import DataError as MicroDataError
from sbmc_g5 import DataError, read_roofs
try:
    roofs = read_roofs(Path(sys.argv[1]))
    print(f"DRAM {roofs['dram_read']:.3g} GB/s, IMMA {roofs['imma']:.3g} GOPS")
except (OSError, ValueError, csv.Error, DataError, MicroDataError) as exc:
    print(exc, file=sys.stderr)
    sys.exit(1)
PY
  )
  rc=$?
  if [ "$rc" -eq 0 ] && [ "${status[0]}" -eq 0 ] && [ "${status[1]}" -eq 0 ]; then
    say "ROOFS: PASS ($counts)"
    return 0
  fi
  say "ROOFS: FAIL (exit bandwidth ${status[0]}, compute ${status[1]}; see $LOGDIR/bench_*.log)"
  return 1
}

# Run one point and keep the warm-up and the measured algorithm reports in call order.
measure() {
  local csv="$1" tag="$2" name="$3" r="$4" log="$LOGDIR/${2}_${3}_R$4.log" status line
  shift 4
  progress "$tag $name R=$r"
  "$RUN" --algo dsb --variant "${tag##*_}" --steps 20 --dt 1.25 --c0 auto --warmup 1 \
    --reps 3 --target none --gpu-check device --notes "$NOTES" --tag "$tag" \
    --out "$OUT/$csv" --name "$name" --replicas "$r" "$@" 2>&1 | tee "$log" >&2
  status=${PIPESTATUS[0]}
  if [ "$status" -ne 0 ]; then
    fail "${tag%%_*}" "$tag $name R=$r exit $status; see $log"
  fi
  while IFS= read -r line; do
    printf '%s %s R=%s %s\n' "$tag" "$name" "$r" "$line" >>"$OUT/algorithms.txt" ||
      stop "cannot write algorithms.txt"
  done < <(grep -E '^sbmc_run: g[25] call=' "$log")
}

# Exit 0 when the new point first qualifies for the stop rule, 1 below or at 2, 2 on data error.
above_two() {
  "$PY" -I -B - "$OUT/e7_steps.csv" "$1" "$2" "$3" "$(pwd)/python" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[5])
from sbmc_g5 import DataError, step_ratio

try:
    ratio = step_ratio(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
except (DataError, OSError) as exc:
    print(f"cannot apply the E7 stopping rule: {exc}", file=sys.stderr)
    sys.exit(2)
sys.exit(0 if ratio > 2 else 1)
PY
}

measure_e7() {
  local n r p k stop_after status dense=0 sparse=0 controls=0 skips=0
  printf '%s\n' 'n,replicas,density,reason' >"$OUT/e7_skipped.csv" ||
    stop "cannot write e7_skipped.csv"
  for n in "${SIZES[@]}"; do
    for r in "${REPLICAS[@]}"; do
      measure e7_steps.csv e7_g2 "dense_n${n}_s1" "$r" --dense "$n" --instance-seed 1
      dense=$((dense + 1))
      stop_after=${#DENSITIES[@]}
      for k in "${!DENSITIES[@]}"; do
        p=${DENSITIES[$k]}
        if (( k > stop_after )); then
          printf '%d,%d,%s,stop_rule\n' "$n" "$r" "$p" >>"$OUT/e7_skipped.csv" ||
            stop "cannot write e7_skipped.csv"
          skips=$((skips + 1))
          continue
        fi
        measure e7_steps.csv e7_g5 "sparse_n${n}_p${p}_s1" "$r" \
          --sparse "$n" --density "$p" --instance-seed 1
        sparse=$((sparse + 1))
        if (( stop_after == ${#DENSITIES[@]} )); then
          above_two "$n" "$r" "$p"
          status=$?
          case "$status" in
            0) stop_after=$((k + 2)) ;;
            1) ;;
            *) fail E7 "stopping rule failed for n=$n R=$r P=$p" ;;
          esac
        fi
      done
      case "$r" in
        1 | 256 | 2048)
          for p in 0.0001 0.01 0.2; do
            measure e7_steps.csv e7_g2 "sparse_n${n}_p${p}_s1" "$r" \
              --sparse "$n" --density "$p" --instance-seed 1
            controls=$((controls + 1))
          done ;;
      esac
    done
  done
  say "E7: $sparse sparse G5, $skips skipped, $dense dense G2, $controls sparse G2 points"
}

measure_real() {
  local name r variant path
  for name in "${REAL_INSTANCES[@]}"; do
    path=$(real_path "$name")
    for r in "${REPLICAS[@]}"; do
      for variant in g5 g2; do
        measure real_steps.csv "real_$variant" "$name" "$r" --instance "$path"
      done
    done
  done
  say "REAL: ${#REAL_INSTANCES[@]} instances x ${#REPLICAS[@]} R x 2 variants"
}

# balance_ids RAW: the IDs of the first two balance_kernel launches of a raw page ("b1 b2", exit
# 0), or a message (exit 1).
balance_ids() {
  "$PY" -I -B - "$1" "$(pwd)/python" <<'PY'
import csv
import sys
sys.path.insert(0, sys.argv[2])
from sbmc_g3 import base_name
try:
    with open(sys.argv[1], newline='', encoding='utf-8') as source:
        lines = [line for line in source.read().splitlines() if line and not line.startswith('==')]
    table = list(csv.reader(lines))
    head = table[0]
    column, kernel = head.index('ID'), head.index('Kernel Name')
    rows = [row for row in table[1:] if row[column].strip()]  # not the row of units
    ids = sorted(int(row[column].replace(',', '')) for row in rows
                 if base_name(row[kernel]) == 'balance_kernel')
    if len(ids) < 2:
        print(f'{len(ids)} balance_kernel launch(es) among {len(rows)}, 2 needed')
        sys.exit(1)
    print(ids[0], ids[1])
except (OSError, ValueError, IndexError, csv.Error) as exc:
    print(f'unreadable raw page: {exc}')
    sys.exit(1)
PY
}

# ncu_pass_reason STATUS REPORT LOG: why a pass of ncu failed ("" when it did not).
ncu_pass_reason() {
  if [ "$1" -eq 124 ] || [ "$1" -eq 137 ]; then
    echo "timeout after $NCU_TIMEOUT_S s"
  elif [ "$1" -ne 0 ]; then
    echo "ncu exit $1"
  elif [ ! -f "$2.ncu-rep" ]; then
    echo "no report"
  elif ! grep -q '^rep 0: ' "$3"; then
    echo "sbmc_run did not finish its repetition"
  fi
}

# The raw pages of the profiles in one file, with series, instance and replicas in front: the
# union of the columns (in their first order), one row of units, one row per launch.
merge_ncu() {
  "$PY" -I -B - "$OUT/ncu_raw.csv" "${NCU_DONE[@]}" <<'PY'
import csv
import sys
out, items = sys.argv[1], sys.argv[2:]
header, units, rows = ['series', 'instance', 'replicas'], {}, []
try:
    for k in range(0, len(items), 5):
        path, series, name, replicas, edges = items[k:k + 5]
        with open(path, newline='', encoding='utf-8') as source:
            lines = [line for line in source.read().splitlines()
                     if line and not line.startswith('==')]
        table = list(csv.reader(lines))
        head, body = table[0], table[1:]
        header += [column for column in head if column not in header]
        if body and 'ID' in head and body[0][head.index('ID')].strip() == '':
            for column, unit in zip(head, body.pop(0)):
                if unit and units.setdefault(column, unit) != unit:
                    raise ValueError(f'{path}: unit {unit} of {column}, not {units[column]}')
        for values in body:
            if len(values) != len(head):
                raise ValueError(f'{path}: {len(values)} fields instead of {len(head)}')
            row = dict(zip(head, values))
            row.update(series=series, instance=name, replicas=replicas, edges=edges)
            rows.append(row)
    with open(out, 'w', newline='', encoding='utf-8') as sink:
        writer = csv.writer(sink, lineterminator='\n', quoting=csv.QUOTE_ALL)
        header.append('edges')
        writer.writerow(header)
        writer.writerow([units.get(column, '') for column in header])
        writer.writerows([row.get(column, '') for column in header] for row in rows)
    print(len(rows))
except (OSError, ValueError, IndexError, AttributeError, csv.Error) as exc:
    print(f'- {exc}')
    sys.exit(1)
PY
}

# A short pilot chooses G5's algorithm. Both profiler passes then use that fixed algorithm,
# so profiling overhead cannot change the measured kernel sequence through auto-tuning.
profile() {
  local series="$1" r="$2" label="$1_R$2" v=g2 n=20000 p
  local name=dense_n20000_s1 status reason ids skip count b1 b2 alg edges
  local stem="$LOGDIR/ncu_$label" log="$LOGDIR/ncu_$label.log"
  local -a instance=(--dense 20000 --instance-seed 1) options command
  if [[ "$series" = g5_p* ]]; then
    v=g5
    p=${series#g5_p}
    name="sparse_n${n}_p${p}_s1"
    instance=(--sparse "$n" --density "$p" --instance-seed 1)
  fi
  command=("$RUN" "${instance[@]}" --name "$name" --algo dsb --variant "$v" --dt 1.25 --c0 auto
    --replicas "$r" --steps 2 --warmup 0 --reps 1 --target none --no-telemetry --gpu-check device)
  if [ "$v" = g5 ]; then
    "${command[@]}" >"${stem}_pilot.log" 2>&1 ||
      stop "ncu $label pilot failed" "${stem}_pilot.log"
    alg=$(sed -n 's/^sbmc_run: g5 call=1 .* algorithm=\(ALG[123]\)$/\1/p' "${stem}_pilot.log")
    [[ "$alg" =~ ^ALG[123]$ ]] ||
      stop "ncu $label pilot did not report one G5 algorithm" "${stem}_pilot.log"
    command+=(--spmm-alg "${alg,,}")
  fi
  rm -f -- "$stem.ncu-rep" "${stem}_ids.ncu-rep" "${stem}_point.csv" ||
    stop "could not clear the previous ncu $label outputs"
  progress "Nsight Compute $label, pass 1 (launch IDs)"
  timeout -k 10 "$NCU_TIMEOUT_S" "$NCU" --clock-control none --target-processes all \
    --section LaunchStats -f -o "${stem}_ids" "${command[@]}" >"${stem}_ids.log" 2>&1
  status=$?
  reason=$(ncu_pass_reason "$status" "${stem}_ids" "${stem}_ids.log")
  [ -z "$reason" ] || stop "ncu $label pass 1: $reason" "${stem}_ids.log"
  ncu_export "${stem}_ids.ncu-rep" "${stem}_ids_raw.csv" "${stem}_ids.log" ||
    stop "ncu $label pass 1 export failed" "${stem}_ids.log"
  ids=$(balance_ids "${stem}_ids_raw.csv") || stop "ncu $label pass 1: $ids" "${stem}_ids.log"
  read -r b1 b2 <<<"$ids"
  skip=$((b1 > WINDOW_BEFORE ? b1 - WINDOW_BEFORE : 0))
  count=$((b2 + WINDOW_AFTER + 1 - skip))

  mapfile -t options < <(ncu_options)
  progress "Nsight Compute $label, pass 2 (skip $skip, count $count)"
  timeout -k 10 "$NCU_TIMEOUT_S" "$NCU" "${options[@]}" --launch-skip "$skip" \
    --launch-count "$count" -f -o "$stem" "${command[@]}" --out "${stem}_point.csv" >"$log" 2>&1
  status=$?
  reason=$(ncu_pass_reason "$status" "$stem" "$log")
  [ -z "$reason" ] || stop "ncu $label pass 2: $reason" "$log"
  ncu_export "$stem.ncu-rep" "${stem}_raw.csv" "$log" ||
    stop "ncu $label pass 2 export failed" "$log"
  balance_ids "${stem}_raw.csv" >"${stem}_balance.txt" ||
    stop "ncu $label pass 2 lacks the two balances" "${stem}_balance.txt"
  edges=$("$PY" -I -B - "${stem}_point.csv" "$name" "$v" "$r" <<'PY'
import csv
import sys
try:
    with open(sys.argv[1], newline="", encoding="utf-8") as source:
        row, = csv.DictReader(source)
    if (row["schema_version"], row["instance"], row["variant"], row["replicas"], row["steps"]) != (
            "2", sys.argv[2], sys.argv[3], sys.argv[4], "2"):
        raise ValueError("unexpected profiled result row")
    count = int(row["nnz"])
    if count < 0:
        raise ValueError("negative edge count")
    print(count)
except (OSError, ValueError, KeyError) as exc:
    print(exc, file=sys.stderr)
    sys.exit(1)
PY
  ) || stop "ncu $label could not read the profiled edge count" "$log"
  NCU_DONE+=("${stem}_raw.csv" "$series" "$name" "$r" "$edges")
}

profiles() {
  local r series count
  for r in 1 2048; do
    for series in g5_p0.0002 g5_p0.01 g5_p0.1 g2; do
      profile "$series" "$r"
    done
  done
  count=$(merge_ncu) || stop "cannot merge ncu profiles ($count)"
  say "NCU: PASS ($((${#NCU_DONE[@]} / 5)) profiles, $count launch rows)"
}

analyze() {
  local path="$OUT/analysis" log="$LOGDIR/analysis_e7.log" status line v
  "$PY" -I -B python/sbmc_g5.py e7 --steps "$OUT/e7_steps.csv" --real "$OUT/real_steps.csv" \
    --skipped "$OUT/e7_skipped.csv" --algorithms "$OUT/algorithms.txt" --micro "$OUT/micro.csv" \
    --ncu "$OUT/ncu_raw.csv" --out "$path" 2>&1 | tee "$log" >&2
  status=${PIPESTATUS[0]}
  if [ "$status" -ne 0 ] || ! grep -Fxq E7_DONE "$log"; then
    fail ANALYSIS "E7 analysis failed; see $log"
  fi
  while IFS= read -r line; do say "$line"; done < <(grep '^E7 n=' "$log")
  for v in g5 g2; do
    log="$LOGDIR/tts_campaign_$v.log"
    "$PY" -I -B python/sbmc_campaign.py run "bench/configs/f15_gset_$v.toml" --notes "$NOTES" \
      2>&1 | tee "$log" >&2
    status=${PIPESTATUS[0]}
    [ "$status" -eq 0 ] || fail TTS "campaign $v exit $status; see $log"
  done
  log="$LOGDIR/analysis_tts.log"
  "$PY" -I -B python/sbmc_g5.py tts --g5 bench/configs/f15_gset_g5.toml \
    --g2 bench/configs/f15_gset_g2.toml --e2 "$E2" --out "$path" 2>&1 | tee "$log" >&2
  status=${PIPESTATUS[0]}
  if [ "$status" -ne 0 ] || ! grep -Fxq TTS_DONE "$log"; then
    fail ANALYSIS "TTS analysis failed; see $log"
  fi
  while IFS= read -r line; do say "$line"; done < <(grep '^TTS ' "$log")
  say "ANALYSIS: PASS ($path)"
}

git_status_line() {
  local entries outside
  entries=$(git status --porcelain --no-renames --untracked-files=all) || stop "git status failed"
  outside=$(printf '%s\n' "$entries" | outside_results)
  if [ -z "$outside" ]; then
    GIT_OK=1
    say "GIT_STATUS: PASS (changes confined to $OUT/ and $GSET_OUT/)"
  else
    say "GIT_STATUS: FAIL (changes outside campaign outputs: $outside)"
  fi
}

run_all() {
  local start=$SECONDS preset expected b
  while IFS= read -r b; do unset "$b"; done < <(compgen -v OMP_)
  checks
  mkdir -p "$LOGDIR" "$OUT" || stop "cannot create $LOGDIR or $OUT"
  OUT_READY=1
  power_check
  cp -- "$LOGDIR/power.log" "$OUT/power.txt" || stop "cannot write power.txt"
  ncu_check
  header
  say "POWER: PASS (Current Power Limit $POWER_W W, minimum $MIN_POWER_W W)"
  rm -f -- "$OUT"/{build_summary.txt,micro.csv,e7_steps.csv,e7_skipped.csv,real_steps.csv} \
    "$OUT"/{algorithms.txt,ncu_raw.csv} || stop "cannot clear the previous E7 outputs"
  for preset in "${PRESETS[@]}"; do
    case "$preset" in
      cpu*) expected=41 ;;
      cuda*) expected=58 ;;
      t4*) expected=55 ;;
    esac
    build_preset "$preset" "$expected"
    [ "$BUILD_VERDICT" = PASS ] || stop "$preset build or tests failed"
  done
  ncu_smoke
  roofs || fail RUN "GPU ceiling measurements failed"
  measure_e7
  measure_real
  profiles
  analyze
  git_status_line
  local verdict=FAIL
  [ "$GIT_OK" -ne 1 ] || verdict=PASS
  say "F15R2_VERDICT: $verdict (total $((SECONDS - start)) s; full logs: $LOGDIR/)"
  emit_summary
  [ "$GIT_OK" -eq 1 ]
}

trap 'exit 130' INT TERM
if [ "$#" -ne 1 ] || [ -z "${1//[[:space:]]/}" ] || [[ "$1" == *$'\n'* || "$1" == *$'\r'* ]] ||
  [[ "$1" == *"<"* || "$1" == *">"* ]]; then
  echo 'usage: bash scripts/laptop/f15r2.sh "NOTES" (one nonempty line without < and >)' >&2
  exit 2
fi
NOTES=$1
run_all

