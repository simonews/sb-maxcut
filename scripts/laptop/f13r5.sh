#!/usr/bin/env bash
# F13-R5 on the laptop: the 11 configurations of the CUDA Tile kernels of G3 and G3c (tile shapes,
# compiler hints, grouped order of the blocks), measured against G2 and against the campaign
# f13r2, with the roofs of the same campaign and the profiles of Nsight Compute (phase 13, F13-C5).
# From WSL, in the root of the repository, branch fase-13 after the commit of F13-R5:
#
#   bash scripts/laptop/f13r5.sh "AC power; Windows power mode: Best performance; ..."
#
# Estimated duration: about 70 minutes (ESTIMATE_MIN; the f13r2 run took 37 minutes): builds 15,
# smoke test and equalities 2, sanitizers 6 (memcheck 4 cases with the tuning of the 11
# configurations; racecheck 11 runs of test_sb_tile), roofs 1.5, steps.csv 14 (the f13r2 times
# without G81, with the tuning of 11 configurations instead of 3 in every g3 and g3c call),
# configs.csv 14 (11 configurations x R 1, 16, 256 and 2048, each as the mean forced shape of
# f13r2), 28 profiles in two passes 15, analysis 0.5.
#
#   1. checks: NOTES (one nonempty line without < and >), branch fase-13, a clean tree (changes only
#      in results/f13/r5/), no tracked file other than *.sh with mode 100755 (MODES), the toolkit of
#      the project (CMakeUserPresets.json, nvcc V13.4.92) with its compute-sanitizer, the
#      prerequisites, the .venv, K2000 and G1, results/f13/r2/g3_steps_summary.csv (the baseline),
#      the names of CONFIGS equal to the table kSbTileConfigs of src/gpu/sb_tile.hpp, a GPU of
#      compute capability 8.9, the power limit (the first "Current Power Limit" of nvidia-smi.exe
#      -q -d POWER of Windows, at least 55 W: the line POWER) and Nsight Compute (F13R5_NCU when
#      set, otherwise the newest /opt/nvidia/nsight-compute/*/ncu; its version in the header, its
#      Tile Statistics section from ncu --list-sections when there is one); 2. build from scratch
#      and ctest of cpu-strict, cpu, cuda-strict and cuda (38, 38, 53, 53 tests, none skipped, no
#      warning), then ncu on build/cuda/tests/smoke/smoke_simt with --launch-count 1 and the
#      sections and metrics of the profiles (no access to the counters, ERR_NVGPUCTRPERM: STOP with
#      the remedy; its raw page must have the columns read by sbmc_g3.py and
#      lts__t_sectors_op_read.sum); 3. equality in the cuda build, R 1024, one repetition,
#      --warmup 0, --target 0, --replica-out, on G1 (200 steps, --dt auto --dt-factor 0.5
#      --c0 lambda) and K2000 (50 steps, --dt auto --c0 lambda), with the automatic choice among
#      the 11 configurations: g3c against g2 is a check (EQUAL_G3C_<name>: results best_cut,
#      mean_cut, n_success, p_s, dt, c0 and every replica column but timestamp and variant), g3
#      against g2 is information (INFO_G3_<name>: EQUAL or DIFFERENT with the first difference; the
#      production build may contract the fused update differently), each with one report of
#      product tile_int8 or tile_fused; 4. compute-sanitizer with --error-exitcode 1: memcheck
#      --report-api-errors no of sbmc_run g3 and g3c (automatic choice: the tuning runs every
#      configuration, so every Tile kernel runs under memcheck) on G1 (R 33, M 50, --dt 0.5) and on
#      --dense 1031 --instance-seed 1 (R 1031, M 20, --dt 1.25), all --no-telemetry --warmup 0;
#      racecheck of test_sb_tile of cuda-strict, one run per configuration k with
#      --kernel-name kns=_kernelILi<k>EE (the mangled names of sb_tile_field_kernel<k> and
#      sb_tile_step_kernel<k>, and of no other kernel) and --launch-count RACE_LAUNCHES_F13R1 (21:
#      the 19 launches of the field kernel in T3 and the first 2 of the step kernel) for the
#      configurations 0-2, RACE_LAUNCHES_F13R5 (6: the 2 field and 4 step launches of T3) for 3-10;
#      every case ATTACHED_CLEAN or TILE_UNSUPPORTED (one SANITIZER line for the 11 racecheck runs,
#      one more per run that is not clean); 5. the roofs: sbmc_bench bandwidth, then compute,
#      --round 1, into results/f13/r5/micro.csv; 6. the measurement in the cuda build (--algo dsb
#      --warmup 1 --reps 3 --steps 20 --target none, --dt 1.25 --c0 auto): steps.csv, R = 1, 2, 4,
#      ..., 2048 on dense_n8000_s1 and dense_n20000_s1, per instance and R g2 (tag f13r5_g2), g3c
#      (f13r5_g3c) and g3 (f13r5_g3), automatic choice; configs.csv, dense_n20000_s1 only, R 1, 16,
#      256 and 2048, g3 --tile-config <name> for each of the 11 configurations (tag
#      f13r5_cfg_<name>); the lines "sbmc_run: g3 call=" and "sbmc_run: g3c call=" of every
#      invocation, after "<tag> <instance> R=<R> ", in algorithms.txt; 7. 28 profiles of Nsight
#      Compute in the cuda build on dense_n20000_s1 (--dt 1.25 --c0 auto, --steps 2 --warmup 0
#      --reps 1 --target none --no-telemetry --gpu-check device): g2 and g3c (automatic choice) at
#      R 1, 64 and 2048 (series g2 and g3c) and g3 forced on each configuration at R 1 and 2048
#      (series cfg_<name>), each in two passes with --clock-control none --target-processes all:
#      pass 1 with the section LaunchStats only, on every launch, gives the IDs b1 and b2 of the
#      first two balance_kernel launches; pass 2 profiles only the launches b1 - 2 to b2 + 3
#      (--launch-skip and --launch-count; the window of step m = 1 complete, both balance_kernel
#      launches included, with a margin for a choice of cuBLASLt with another number of kernels)
#      with the sections SpeedOfLight and MemoryWorkloadAnalysis (and the Tile Statistics section,
#      if listed) and, explicitly, the metrics read by the analysis (names of Nsight Compute
#      2026.2): gpu__time_duration.sum, dram__bytes_read.sum, dram__bytes_write.sum,
#      lts__t_bytes.sum, lts__t_sectors_op_read.sum,
#      sm__throughput.avg.pct_of_peak_sustained_elapsed and
#      gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed; its raw page must have two
#      balance_kernel launches; the reports in ~/sbmc_logs/f13r5/, their raw pages (ncu -i --csv
#      --page raw --print-units base) in one file, results/f13/r5/ncu_raw.csv, with the columns
#      series, instance and replicas in front; a failed profile is a FAIL of the line NCU, not a
#      STOP; 8. python/sbmc_g3.py analyze --prefix f13r5 --baseline
#      results/f13/r2/g3_steps_summary.csv; 9. the summary.
# Steps 1 and 2 stop the script on a failure, and so does a failure of step 3 or 4 (no
# measurement). A problem that makes the rest meaningless stops it with "STOP: <reason>".
#
# Outputs in results/f13/r5/ (those of an earlier run are removed first): power.txt,
# build_summary.txt, equal_<G1|K2000>_<g2|g3c|g3>[_replicas].csv, sanitizer_<case>.txt, micro.csv,
# steps.csv, configs.csv, algorithms.txt, ncu_raw.csv, the outputs of sbmc_g3.py
# (g3_steps_summary.csv, g3_fusion.csv, g3_configs.csv, g3_ncu.csv, g3_ncu_tile.csv, analysis.txt,
# plots/*.png) and summary.txt; full logs and the reports of Nsight Compute in ~/sbmc_logs/f13r5/,
# written while the steps run. Progress goes to stderr; stdout gets only the summary of about 40
# lines (save it with tee), the same as results/f13/r5/summary.txt: the header with NOTES, commit,
# GPU, driver, the version of ncu and the estimated duration; MODES; POWER; BUILD x4; EQUAL x2;
# INFO x2; SANITIZER x5 (memcheck x4, racecheck); ROOFS (rows of micro.csv, no check FAIL);
# MEASURE (rows written per file, invocations with a nonzero exit status); ALGORITHMS (lines, R
# with more than one configuration chosen among the recorded repetitions); NCU (profiles done out
# of 28, TILE_SECTION); the lines of analysis.txt; GIT_STATUS; F13R5_VERDICT. With a failure the
# summary starts with its ": FAIL" lines, then the other error lines, then the rest. F13R5_VERDICT
# is PASS when the builds, the equalities, the sanitizer cases, the roofs, the measurements, the
# algorithm reports and the 28 profiles are complete, the analysis exits with 0 and git status
# shows changes only in results/f13/r5/; the INFO lines do not count. Exit status: 0 with
# F13R5_VERDICT PASS, 1 otherwise, 2 for a wrong command line, 130 when interrupted.
#
# F13R5_NCU: the ncu to use. Only for the test of the script in the sandbox (never on the laptop):
# F13R5_PRESETS and F13R5_EXPECTED_TESTS (empty: no build), F13R5_SANITIZER, F13R5_POWER_SMI (the
# nvidia-smi.exe of the power limit), F13R5_NCU_ROOT (instead of /opt/nvidia/nsight-compute),
# F13R5_RUN (sbmc_run of cuda), F13R5_BENCH (sbmc_bench of cuda), F13R5_TILE_STRICT (test_sb_tile
# of cuda-strict) and F13R5_SMOKE (smoke_simt of cuda).
set -u
export LC_ALL=C

OUT=results/f13/r5
LOGDIR="$HOME/sbmc_logs/f13r5"
BASELINE=results/f13/r2/g3_steps_summary.csv
ESTIMATE_MIN=70
read -r -a PRESETS <<<"${F13R5_PRESETS-cpu-strict cpu cuda-strict cuda}"
read -r -a EXPECTED_TESTS <<<"${F13R5_EXPECTED_TESTS-38 38 53 53}"
NVCC_BUILD=V13.4.92
POWER_SMI="${F13R5_POWER_SMI:-/mnt/c/Windows/system32/nvidia-smi.exe}"
MIN_POWER_W=55
NCU_ROOT="${F13R5_NCU_ROOT:-/opt/nvidia/nsight-compute}"
SANITIZER_TIMEOUT_S=3600
NCU_TIMEOUT_S=3600
PY=.venv/bin/python
K2000=data/raw/k2000/WK2000_1.rud
RUN="${F13R5_RUN:-build/cuda/apps/sbmc_run}"
BENCH="${F13R5_BENCH:-build/cuda/apps/sbmc_bench}"
TILE_STRICT="${F13R5_TILE_STRICT:-build/cuda-strict/tests/gpu/test_sb_tile}"
SMOKE="${F13R5_SMOKE:-build/cuda/tests/smoke/smoke_simt}"
# kSbTileConfigs of src/gpu/sb_tile.hpp, in the order of the table (checked in step 1).
CONFIGS=(64x64x32 64x32x32 32x32x32 64x64x64w8 64x64x128w8 128x64x64w8 128x64x128w8
  64x64x128w8o2 64x64x32w8 64x64x128w8l8 64x64x128w8g8)
INSTANCES=(dense_n8000_s1 dense_n20000_s1)
CONFIG_R=(1 16 256 2048)
RACE_LAUNCHES_F13R1=21  # configurations 0-2
RACE_LAUNCHES_F13R5=6   # configurations 3-10
STEP_ROWS=216     # 2 instances x 3 series x 12 R x 3 repetitions
CONFIG_ROWS=132   # 11 configurations x 4 R x 3 repetitions
REPORT_LINES=368  # (48 + 44) invocations of g3 and g3c x 4 calls (1 warm-up, 3 repetitions)
PROFILES=28       # g2 and g3c at 3 R, g3 forced on 11 configurations at 2 R
WINDOW_BEFORE=2   # launches profiled before the first balance_kernel of pass 1
WINDOW_AFTER=3    # and after the second
NCU_METRICS=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum
NCU_METRICS="$NCU_METRICS,lts__t_sectors_op_read.sum"
NCU_METRICS="$NCU_METRICS,sm__throughput.avg.pct_of_peak_sustained_elapsed"
NCU_METRICS="$NCU_METRICS,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"
# The columns of the raw page read by python/sbmc_g3.py (see its docstring), and the L2 read
# sectors, asked with --metrics, hence required by the smoke test.
NCU_COLUMNS='ID,Kernel Name,gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum'
NCU_COLUMNS="$NCU_COLUMNS,sm__throughput.avg.pct_of_peak_sustained_elapsed"
NCU_COLUMNS="$NCU_COLUMNS,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"
NCU_COLUMNS="$NCU_COLUMNS,lts__t_sectors_op_read.sum"

NOTES=""
BRANCH=""
TOOLKIT_ROOT=""
SANITIZER=""
POWER_W=""
GPU_CC=""
NCU=""
NCU_VERSION=""
TILE_SECTION=none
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
  say "F13R5_VERDICT: FAIL (stopped; full logs: $LOGDIR/)"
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
  say "F13R5 $(date -u +%Y-%m-%dT%H:%M:%SZ) branch=$BRANCH commit=$commit cpu=\"$cpu\"" \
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
    stop "Current Power Limit $value W is below $MIN_POWER_W W: plug in the charger, set the$(
      ) power profile of Windows to the best performance and run again"
  fi
  POWER_W=$value
}

# Nsight Compute: F13R5_NCU, otherwise the newest $NCU_ROOT/*/ncu; its version and the
# identifier of its Tile Statistics section (none when ncu --list-sections has no Tile section).
ncu_check() {
  local newest listing
  NCU="${F13R5_NCU:-}"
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
  TILE_SECTION=$(printf '%s\n' "$listing" | awk 'tolower($1) ~ /tile/ { print $1; exit }')
  [[ "$TILE_SECTION" =~ ^[A-Za-z0-9_]+$ ]] || TILE_SECTION=none
}

# 1. Checks.
checks() {
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f scripts/laptop/f13r5.sh ]; } ||
    stop "not in the root of the repository (F13-R5 applied?)"
  BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)
  [ "$BRANCH" = fase-13 ] || stop "branch ${BRANCH:-unknown}: the procedure runs on fase-13"
  local outside
  outside=$(git status --porcelain --no-renames --untracked-files=all | grep -v -E "^.. $OUT/" |
    cut -c4- | head -n 3 | paste -sd ' ' -)
  [ -z "$outside" ] || stop "the tree is not clean, commit F13-R5 first: $outside"
  local bad_modes line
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
  SANITIZER="${F13R5_SANITIZER:-$TOOLKIT_ROOT/bin/compute-sanitizer}"
  [ -x "$SANITIZER" ] ||
    stop "compute-sanitizer missing in the toolkit ($SANITIZER): run scripts/setup_cuda_pypi.sh"
  local tool
  for tool in cmake ctest ninja g++ git timeout nvidia-smi awk; do
    command -v "$tool" >/dev/null 2>&1 || stop "missing prerequisite: $tool"
  done
  if ! "$PY" -I -c 'import numpy, matplotlib' >/dev/null 2>&1; then
    stop "NumPy or matplotlib missing in .venv: run scripts/setup_python.sh"
  fi
  [ -f "$K2000" ] || stop "$K2000 missing: run scripts/fetch_data.sh --k2000"
  [ -f data/gset/G1 ] || stop "data/gset/G1 missing"
  [ -f "$BASELINE" ] || stop "$BASELINE missing: the results of f13r2 are in the repository"
  local table
  table=$(sed -n '/kSbTileConfigs\[kSbTileConfigCount\] = {/,/^};/p' src/gpu/sb_tile.hpp |
    grep -o '{"[^"]*"' | tr -d '{"' | paste -sd ' ' -)
  [ "$table" = "${CONFIGS[*]}" ] ||
    stop "the configurations of src/gpu/sb_tile.hpp ($table) differ from CONFIGS of the script"
  [ "${#PRESETS[@]}" -eq "${#EXPECTED_TESTS[@]}" ] ||
    stop "F13R5_PRESETS and F13R5_EXPECTED_TESTS have different lengths"
  GPU_CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 |
    tr -d ' \r')
  [ "$GPU_CC" = 8.9 ] ||
    stop "GPU 0 has compute capability '${GPU_CC:-unknown}': G3 needs 8.9 (RTX 4050 Laptop)"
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
  rm -rf -- "build/$preset"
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
  [ "$TILE_SECTION" = none ] || printf '%s\n' --section "$TILE_SECTION"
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
# remedy) or when the raw page lacks a column read by sbmc_g3.py.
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
    stop "the raw page of ncu has no column $missing (read by python/sbmc_g3.py)" "$raw"
}

# compare PREFIX A B: results and replica files of the variants A and B on the same rows and
# replicas (as in test_sbmc_run_gpu.py); prints the first difference; 0 equal, 1 different, 2 an
# unreadable file.
compare() {
  "$PY" -I -B - "$1" "$2" "$3" "$(pwd)/python" <<'PY'
import csv
import sys
sys.path.insert(0, sys.argv[4])
from sbmc_tts import RESULTS_COLUMNS_2, REPLICA_COLUMNS
prefix, first, second = sys.argv[1:4]
try:
    for suffix, cols, expected, fields in (
        ('', RESULTS_COLUMNS_2, 1, ('best_cut', 'mean_cut', 'n_success', 'p_s', 'dt', 'c0')),
        ('_replicas', REPLICA_COLUMNS, 1024,
         [c for c in REPLICA_COLUMNS if c not in ('timestamp', 'variant')]),
    ):
        tables = []
        for variant in (first, second):
            path = f'{prefix}_{variant}{suffix}.csv'
            with open(path, newline='', encoding='utf-8') as source:
                reader = csv.DictReader(source)
                if reader.fieldnames != cols:
                    raise ValueError(f'{path}: incorrect header')
                rows = list(reader)
            if len(rows) != expected:
                raise ValueError(f'{path}: {len(rows)} rows, expected {expected}')
            if any(None in row or None in row.values() or row['variant'] != variant
                   for row in rows):
                raise ValueError(f'{path}: malformed row or incorrect variant')
            tables.append(rows)
        for i, (a, b) in enumerate(zip(*tables), 2):
            for field in fields:
                if a[field] != b[field]:
                    print(f'{suffix or "results"} row {i}, {field}: {a[field]!r} != {b[field]!r}')
                    sys.exit(1)
except (ValueError, OSError, csv.Error) as exc:
    print(exc)
    sys.exit(2)
PY
}

# 3. equal NAME FILE STEPS OPTIONS...: g2, g3c and g3 of the cuda build with R 1024; EQUAL_G3C_NAME
# (a check: g3c against g2, one report with product tile_int8) and INFO_G3_NAME (g3 against g2,
# one report with product tile_fused; information only).
equal() {
  local name="$1" file="$2" steps="$3" prefix="$OUT/equal_$1" variant rc=0 product log
  local -a status=()
  shift 3
  progress "equality of g3c and g3 with g2 on $name"
  for variant in g2 g3c g3; do
    log="$LOGDIR/equal_${name}_$variant.log"
    "$RUN" --instance "$file" --name "$name" --algo dsb --variant "$variant" --replicas 1024 \
      --steps "$steps" --reps 1 --warmup 0 --target 0 --no-telemetry --notes "$NOTES" \
      --out "${prefix}_${variant}.csv" --replica-out "${prefix}_${variant}_replicas.csv" \
      "$@" 2>&1 | tee "$log" >&2
    status+=("${PIPESTATUS[0]}")
  done
  local result=0 text index
  for variant in g3c g3; do
    log="$LOGDIR/equal_${name}_$variant.log"
    product=tile_int8
    index=1
    if [ "$variant" = g3 ]; then
      product=tile_fused
      index=2
    fi
    if [ "${status[0]}" -ne 0 ] || [ "${status[$index]}" -ne 0 ]; then
      text="NOT_RUN (exit g2 ${status[0]}, $variant ${status[$index]}; see $log)"
    elif [ "$(grep -c "^sbmc_run: $variant call=1 replicas=1024 product=$product " "$log")" \
      -ne 1 ] || [ "$(grep -c "^sbmc_run: $variant call=" "$log")" -ne 1 ]; then
      text="NOT_RUN (expected one $variant report with product=$product; see $log)"
    else
      text=$(compare "$prefix" "$variant" g2)
      rc=$?
      case $rc in
        0) text="EQUAL (1 result, 1024 replicas; product $product)" ;;
        1) text="DIFFERENT (first difference: $text)" ;;
        *) text="NOT_RUN (${text:-comparison exit $rc})" ;;
      esac
    fi
    if [ "$variant" = g3c ]; then
      if [[ "$text" == EQUAL* ]]; then
        say "EQUAL_G3C_$name: PASS (${text#EQUAL (}"
      else
        say "EQUAL_G3C_$name: FAIL ($text)"
        result=1
      fi
    else
      say "INFO_G3_$name: $text"
    fi
  done
  return "$result"
}

# sanitizer_say WORDS...: a line of sanitize, in the summary or (SANITIZE_SAY=0) in SANITIZE_HELD.
SANITIZE_SAY=1
SANITIZE_HELD=()
sanitizer_say() {
  if [ "$SANITIZE_SAY" -eq 1 ]; then
    say "$@"
  else
    SANITIZE_HELD+=("$*")
  fi
}

# 4. sanitize CASE EXPECTED_APP COMMAND...: compute-sanitizer COMMAND (tool options first), as in
# f13r2.sh. EXPECTED_APP: "rep 0:" (sbmc_run) or "SB_TILE_VERDICT: PASS" (test_sb_tile). Sets
# SANITIZER_VERDICT: ATTACHED_CLEAN (exit 0, zero errors or hazards, the expected app line),
# TILE_UNSUPPORTED (the same, but the tool says that it does not check the CUDA Tile kernels),
# NOT_ATTACHED (no debugger interface) or ERRORS.
sanitize() {
  local name="$1" expected_app="$2" file="$OUT/sanitizer_$1.txt" status reason app summary clean
  local tile_message
  shift 2
  progress "compute-sanitizer $name"
  printf '$ %s %s\n' "$SANITIZER" "$*" | tee "$file" "$LOGDIR/sanitizer_$name.log" >/dev/null
  timeout -k 10 "$SANITIZER_TIMEOUT_S" "$SANITIZER" "$@" 2>&1 |
    tee -a "$file" "$LOGDIR/sanitizer_$name.log" >&2
  status=${PIPESTATUS[0]}
  printf 'exit %d\n' "$status" | tee -a "$file" "$LOGDIR/sanitizer_$name.log" >/dev/null
  app=$(grep -m 1 -o -E '^rep 0:|SB_TILE_VERDICT: [A-Z]+' "$file" | cut -c1-70)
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
  if [ -n "$reason" ]; then
    SANITIZER_VERDICT=NOT_ATTACHED
    sanitizer_say "SANITIZER_$name: NOT_ATTACHED (exit $status; $reason; app $app)"
  elif [ "$status" -eq 0 ] && [[ "$summary" == "$clean"* ]] && [ "$app" = "$expected_app" ] &&
    [ -n "$tile_message" ]; then
    SANITIZER_VERDICT=TILE_UNSUPPORTED
    sanitizer_say "SANITIZER_$name: TILE_UNSUPPORTED (exit 0; $summary; app $app;" \
      "tool: $tile_message)"
  elif [ "$status" -eq 0 ] && [[ "$summary" == "$clean"* ]] && [ "$app" = "$expected_app" ]; then
    SANITIZER_VERDICT=ATTACHED_CLEAN
    sanitizer_say "SANITIZER_$name: ATTACHED_CLEAN (exit 0; $summary; app $app)"
  else
    SANITIZER_VERDICT=ERRORS
    if [ "$status" -eq 124 ] || [ "$status" -eq 137 ]; then
      summary="timeout after $SANITIZER_TIMEOUT_S s"
    fi
    sanitizer_say "SANITIZER_$name: ERRORS (exit $status; ${summary:-no summary line}; app $app)"
    sanitizer_say "  see: $file"
    if [ -n "$tile_message" ]; then
      sanitizer_say "  tool: $tile_message"
    fi
  fi
}

# 4. racecheck_all: racecheck of test_sb_tile of cuda-strict, one run per configuration k with
# --kernel-name kns=_kernelILi<k>EE (sb_tile_field_kernel<k> and sb_tile_step_kernel<k> only) and
# the launch count of its group (see the header). One SANITIZER line for the 11 runs, then the
# lines of every run that is not clean (or of the first TILE_UNSUPPORTED); 1 when one run is
# neither ATTACHED_CLEAN nor TILE_UNSUPPORTED.
racecheck_all() {
  local k launches clean=0 unsupported=0 bad=0 text line
  local -a held=() first_unsupported=()
  SANITIZE_SAY=0
  for k in "${!CONFIGS[@]}"; do
    launches=$RACE_LAUNCHES_F13R5
    [ "$k" -ge 3 ] || launches=$RACE_LAUNCHES_F13R1
    SANITIZE_HELD=()
    sanitize "racecheck_${CONFIGS[$k]}" 'SB_TILE_VERDICT: PASS' --tool racecheck \
      --error-exitcode 1 --kernel-name "kns=_kernelILi${k}EE" --launch-count "$launches" \
      "$TILE_STRICT"
    case $SANITIZER_VERDICT in
      ATTACHED_CLEAN) clean=$((clean + 1)) ;;
      TILE_UNSUPPORTED)
        unsupported=$((unsupported + 1))
        [ "${#first_unsupported[@]}" -gt 0 ] || first_unsupported=("${SANITIZE_HELD[@]}")
        ;;
      *)
        bad=$((bad + 1))
        held+=("${SANITIZE_HELD[@]}")
        ;;
    esac
  done
  SANITIZE_SAY=1
  text="${#CONFIGS[@]} runs, kns=_kernelILi<k>EE, launch-count $RACE_LAUNCHES_F13R1 (0-2) or"
  text="$text $RACE_LAUNCHES_F13R5 (3-10): clean $clean, Tile unsupported $unsupported,"
  text="$text other $bad"
  if [ "$bad" -gt 0 ]; then
    say "SANITIZER_racecheck_sb_tile: ERRORS ($text)"
    for line in "${held[@]}"; do say "$line"; done
    return 1
  fi
  if [ "$unsupported" -gt 0 ]; then
    say "SANITIZER_racecheck_sb_tile: TILE_UNSUPPORTED ($text)"
    say "  first: ${first_unsupported[0]}"
    return 0
  fi
  say "SANITIZER_racecheck_sb_tile: ATTACHED_CLEAN ($text)"
}

# 5. The roofs: sbmc_bench bandwidth, then compute, in micro.csv.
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
sys.path.insert(0, sys.argv[2])
from sbmc_micro import MICRO_COLUMNS
try:
    with open(sys.argv[1], newline='', encoding='utf-8') as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != MICRO_COLUMNS:
            raise ValueError('not micro schema 1')
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError('malformed row')
    print(len(rows), sum(row['check'] == 'FAIL' for row in rows))
except (OSError, ValueError, csv.Error) as exc:
    print(f'- - {exc}')
    sys.exit(1)
PY
  )
  rc=$?
  local rows fails detail
  read -r rows fails detail <<<"$counts"
  if [ "$rc" -eq 0 ] && [ "${status[0]}" -eq 0 ] && [ "${status[1]}" -eq 0 ] &&
    [ "$rows" -gt 0 ] && [ "$fails" -eq 0 ]; then
    say "ROOFS: PASS (micro.csv $rows rows, check FAIL 0; exit bandwidth 0, compute 0)"
    return 0
  fi
  say "ROOFS: FAIL (micro.csv ${rows:--} rows, check FAIL ${fails:--}${detail:+; $detail};" \
    "exit bandwidth ${status[0]}, compute ${status[1]}; see $LOGDIR/bench_*.log)"
  return 1
}

# 6. measure LABEL CSV TAG NAME R OPTIONS...: one invocation of sbmc_run of the cuda build; its
# g3 and g3c reports go to algorithms.txt after "<tag> <name> R=<R> ".
MEASURE_FAILURES=0
INVOCATIONS=0
measure() {
  local label="$1" csv="$2" tag="$3" name="$4" r="$5" log="$LOGDIR/$1.log" status line
  shift 5
  progress "measurement $label"
  INVOCATIONS=$((INVOCATIONS + 1))
  "$RUN" --algo dsb --warmup 1 --reps 3 --steps 20 --target none --notes "$NOTES" \
    --tag "$tag" --out "$csv" --name "$name" --replicas "$r" "$@" 2>&1 | tee "$log" >&2
  status=${PIPESTATUS[0]}
  while IFS= read -r line; do
    printf '%s %s R=%s %s\n' "$tag" "$name" "$r" "$line" >>"$OUT/algorithms.txt"
  done < <(grep -E '^sbmc_run: g3c? call=' "$log")
  if [ "$status" -ne 0 ]; then
    MEASURE_FAILURES=$((MEASURE_FAILURES + 1))
    say "  | $label exit $status; see $log"
  fi
}

# The options of an instance of the measurement and of the profiles.
instance_options() {
  case "$1" in
    dense_n8000_s1) echo "--dense 8000 --instance-seed 1 --dt 1.25 --c0 auto" ;;
    dense_n20000_s1) echo "--dense 20000 --instance-seed 1 --dt 1.25 --c0 auto" ;;
  esac
}

# rows_of FILE: the data rows of a results schema 2 file, -1 when it is not one.
rows_of() {
  "$PY" -I -B - "$1" "$(pwd)/python" <<'PY'
import csv
import sys
sys.path.insert(0, sys.argv[2])
from sbmc_tts import RESULTS_COLUMNS_2
try:
    with open(sys.argv[1], newline='', encoding='utf-8') as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != RESULTS_COLUMNS_2:
            raise ValueError('wrong header')
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError('malformed row')
    print(len(rows))
except (OSError, ValueError, csv.Error) as exc:
    print(f'{sys.argv[1]}: {exc}', file=sys.stderr)
    print(-1)
PY
}

measure_all() {
  local steps="$OUT/steps.csv" configs="$OUT/configs.csv" name r config series
  local -a options
  : >"$OUT/algorithms.txt"
  for name in "${INSTANCES[@]}"; do
    read -r -a options <<<"$(instance_options "$name")"
    for ((r = 1; r <= 2048; r *= 2)); do
      for series in g2 g3c g3; do
        measure "steps_${name}_${series}_R$r" "$steps" "f13r5_$series" "$name" "$r" \
          --variant "$series" "${options[@]}"
      done
    done
  done
  read -r -a options <<<"$(instance_options dense_n20000_s1)"
  for r in "${CONFIG_R[@]}"; do
    for config in "${CONFIGS[@]}"; do
      measure "configs_${config}_R$r" "$configs" "f13r5_cfg_$config" dense_n20000_s1 "$r" \
        --variant g3 --tile-config "$config" "${options[@]}"
    done
  done
  local step_rows config_rows
  step_rows=$(rows_of "$steps")
  config_rows=$(rows_of "$configs")
  local text="steps $step_rows/$STEP_ROWS, configs $config_rows/$CONFIG_ROWS;"
  text="$text invocations $INVOCATIONS, nonzero exits $MEASURE_FAILURES"
  if [ "$step_rows" -eq "$STEP_ROWS" ] && [ "$config_rows" -eq "$CONFIG_ROWS" ] &&
    [ "$MEASURE_FAILURES" -eq 0 ]; then
    say "MEASURE: PASS ($text)"
    return 0
  fi
  say "MEASURE: FAIL ($text)"
  return 1
}

# The lines of algorithms.txt: their count and the R whose recorded repetitions (the calls after
# the warm-up) chose more than one configuration. Products and forced configurations are checked
# by sbmc_g3.py.
algorithms() {
  local info status
  info=$("$PY" -I -B - "$OUT/algorithms.txt" "$REPORT_LINES" <<'PY'
import re
import sys
from collections import defaultdict
pattern = re.compile(r'(\S+) (\S+) R=(\d+) sbmc_run: (?:g3|g3c) call=(\d+) replicas=\d+ '
                     r'product=\S+ candidates=\d+ chosen=\d+ tuning_ms=\d+\.\d{3} '
                     r'algorithm=(\S+)')
try:
    with open(sys.argv[1], encoding='utf-8') as source:
        lines = source.read().splitlines()
    chosen = defaultdict(set)
    for i, line in enumerate(lines, 1):
        match = pattern.fullmatch(line)
        if match is None:
            raise ValueError(f'line {i}: malformed report')
        tag, name, r, call, algorithm = match.groups()
        if int(call) > 1:
            chosen[tag, name, int(r)].add(algorithm)
    mixed = [f'{t}/{n}/R={r}' for (t, n, r), s in sorted(chosen.items()) if len(s) > 1]
    print(f'{len(lines)}/{sys.argv[2]} lines; R with mixed choices: {" ".join(mixed) or "none"}')
    if len(lines) != int(sys.argv[2]):
        sys.exit(1)
except (OSError, ValueError) as exc:
    print(exc)
    sys.exit(1)
PY
  )
  status=$?
  if [ "$status" -eq 0 ]; then
    say "ALGORITHMS: PASS ($info)"
    return 0
  fi
  say "ALGORITHMS: FAIL ($info)"
  return 1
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

# 7. profile SERIES R: one profile of Nsight Compute of sbmc_run of the cuda build on
# dense_n20000_s1 with two steps, in two passes (see the header): SERIES g2 or g3c (automatic
# choice) or cfg_<name> (g3 --tile-config <name>). Its raw page in
# $LOGDIR/ncu_<series>_R<R>_raw.csv. Appends "raw series" to NCU_DONE, or the case to NCU_FAILED
# with a detail line.
NCU_DONE=()
NCU_FAILED=()
profile() {
  local series="$1" r="$2" label="$1_R$2" variant="$1" status reason="" ids skip count
  local report="$LOGDIR/ncu_$1_R$2" raw="$LOGDIR/ncu_$1_R$2_raw.csv" log="$LOGDIR/ncu_$1_R$2.log"
  local first="$LOGDIR/ncu_$1_R$2_ids" first_raw="$LOGDIR/ncu_$1_R$2_ids_raw.csv"
  local first_log="$LOGDIR/ncu_$1_R$2_ids.log" b1 b2
  local -a options instance command
  mapfile -t options < <(ncu_options)
  read -r -a instance <<<"$(instance_options dense_n20000_s1)"
  [[ "$series" != cfg_* ]] || variant=g3
  command=("$RUN" "${instance[@]}" --name dense_n20000_s1 --algo dsb --variant "$variant"
    --replicas "$r" --steps 2 --warmup 0 --reps 1 --target none --no-telemetry --gpu-check device)
  [[ "$series" != cfg_* ]] || command+=(--tile-config "${series#cfg_}")
  rm -f -- "$report.ncu-rep" "$raw" "$first.ncu-rep" "$first_raw"
  progress "Nsight Compute profile $label, pass 1 (the IDs of the launches)"
  timeout -k 10 "$NCU_TIMEOUT_S" "$NCU" --clock-control none --target-processes all \
    --section LaunchStats -f -o "$first" "${command[@]}" 2>&1 | tee "$first_log" >&2
  status=${PIPESTATUS[0]}
  reason=$(ncu_pass_reason "$status" "$first" "$first_log")
  if [ -z "$reason" ] && ! ncu_export "$first.ncu-rep" "$first_raw" "$first_log"; then
    reason="export of the raw page failed"
  fi
  if [ -z "$reason" ] && ! ids=$(balance_ids "$first_raw"); then
    reason=$ids
  fi
  if [ -n "$reason" ]; then
    NCU_FAILED+=("$label")
    say "  | ncu $label, pass 1: $reason; see $first_log"
    return 1
  fi
  read -r b1 b2 <<<"$ids"
  skip=$((b1 > WINDOW_BEFORE ? b1 - WINDOW_BEFORE : 0))
  count=$((b2 + WINDOW_AFTER + 1 - skip))
  progress "Nsight Compute profile $label, pass 2 (launches $skip to $((skip + count - 1)))"
  timeout -k 10 "$NCU_TIMEOUT_S" "$NCU" "${options[@]}" --launch-skip "$skip" \
    --launch-count "$count" -f -o "$report" "${command[@]}" 2>&1 | tee "$log" >&2
  status=${PIPESTATUS[0]}
  reason=$(ncu_pass_reason "$status" "$report" "$log")
  if [ -z "$reason" ] && ! ncu_export "$report.ncu-rep" "$raw" "$log"; then
    reason="export of the raw page failed"
  fi
  if [ -z "$reason" ] && ! ids=$(balance_ids "$raw"); then
    reason="window $skip+$count: $ids"
  fi
  if [ -z "$reason" ]; then
    NCU_DONE+=("$raw" "$series")
    return 0
  fi
  NCU_FAILED+=("$label")
  say "  | ncu $label, pass 2: $reason; see $log"
  return 1
}

# The raw pages of the profiles in one file, with series, instance and replicas in front: the
# union of the columns (in their first order), one row of units, one row per launch.
merge_ncu() {
  "$PY" -I -B - "$OUT/ncu_raw.csv" "${NCU_DONE[@]}" <<'PY'
import csv
import re
import sys
out, items = sys.argv[1], sys.argv[2:]
header, units, rows = ['series', 'instance', 'replicas'], {}, []
try:
    for k in range(0, len(items), 2):
        path, series = items[k:k + 2]
        replicas = re.search(r'_R(\d+)_raw\.csv$', path).group(1)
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
            row.update(series=series, instance='dense_n20000_s1', replicas=replicas)
            rows.append(row)
    with open(out, 'w', newline='', encoding='utf-8') as sink:
        writer = csv.writer(sink, lineterminator='\n', quoting=csv.QUOTE_ALL)
        writer.writerow(header)
        writer.writerow([units.get(column, '') for column in header])
        writer.writerows([row.get(column, '') for column in header] for row in rows)
    print(len(rows))
except (OSError, ValueError, IndexError, AttributeError, csv.Error) as exc:
    print(f'- {exc}')
    sys.exit(1)
PY
}

profiles() {
  local series r config launches status
  for series in g2 g3c; do
    for r in 1 64 2048; do
      profile "$series" "$r"
    done
  done
  for config in "${CONFIGS[@]}"; do
    for r in 1 2048; do
      profile "cfg_$config" "$r"
    done
  done
  local count=$((${#NCU_DONE[@]} / 2)) text
  text="$count/$PROFILES profiles (pass 2: launches b1 - $WINDOW_BEFORE to b2 + $WINDOW_AFTER);"
  text="$text ncu $NCU_VERSION; TILE_SECTION: $TILE_SECTION"
  if [ "$count" -gt 0 ]; then
    launches=$(merge_ncu)
    status=$?
    if [ "$status" -ne 0 ]; then
      say "NCU: FAIL ($text; ncu_raw.csv not written: ${launches#- })"
      return 1
    fi
    text="$text; ncu_raw.csv $launches launches"
  fi
  if [ "$count" -eq "$PROFILES" ]; then
    say "NCU: PASS ($text)"
    return 0
  fi
  say "NCU: FAIL ($text; failed: ${NCU_FAILED[*]})"
  return 1
}

# 8. The analysis; its lines go to the summary.
analysis() {
  local log="$LOGDIR/analysis.log" line
  progress "analysis"
  "$PY" -I -B python/sbmc_g3.py analyze --steps "$OUT/steps.csv" --configs "$OUT/configs.csv" \
    --micro "$OUT/micro.csv" --algorithms "$OUT/algorithms.txt" --ncu "$OUT/ncu_raw.csv" \
    --out "$OUT" --prefix f13r5 --baseline "$BASELINE" 2>&1 | tee "$log" >&2
  if [ "${PIPESTATUS[0]}" -eq 0 ] && [ -f "$OUT/analysis.txt" ]; then
    while IFS= read -r line; do say "$line"; done <"$OUT/analysis.txt"
    return 0
  fi
  say "ANALYSIS: FAIL ($(head -n 1 "$log" | cut -c1-150); see $log)"
  return 1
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

run_all() {
  local start_all i ok=1
  start_all=$(date +%s)
  checks
  mkdir -p "$LOGDIR" "$OUT" || stop "cannot create $LOGDIR or $OUT"
  find "$LOGDIR" -maxdepth 1 -type f -delete || stop "cannot clear logs"
  rm -f -- "$OUT"/power.txt "$OUT"/build_summary.txt "$OUT"/equal_*.csv \
    "$OUT"/sanitizer_*.txt "$OUT"/micro.csv "$OUT"/steps.csv "$OUT"/configs.csv \
    "$OUT"/algorithms.txt "$OUT"/ncu_raw.csv "$OUT"/g3_steps_summary.csv "$OUT"/g3_fusion.csv \
    "$OUT"/g3_configs.csv "$OUT"/g3_ncu.csv "$OUT"/g3_ncu_tile.csv "$OUT"/analysis.txt \
    "$OUT"/summary.txt "$OUT"/plots/steps_vs_r.png "$OUT"/plots/ratio_vs_r.png \
    "$OUT"/plots/fusion_vs_r.png "$OUT"/plots/roofline.png "$OUT"/plots/configs_vs_r.png \
    "$OUT"/plots/ncu_bytes.png || stop "cannot clear previous outputs"
  OUT_READY=1
  power_check
  cp -- "$LOGDIR/power.log" "$OUT/power.txt" || stop "cannot write $OUT/power.txt"
  ncu_check
  header
  say "MODES: PASS"
  say "POWER: PASS (Current Power Limit $POWER_W W, at least $MIN_POWER_W W)"

  # 2. Builds from scratch, then the smoke test of Nsight Compute.
  printf 'toolchain cmake=%s ninja=%s gcc=%s nvcc=%s toolkit_root=%s\n' \
    "$(cmake --version | sed -n 's/^cmake version //p')" "$(ninja --version)" \
    "$(g++ -dumpfullversion)" "$NVCC_BUILD" "$TOOLKIT_ROOT" >"$OUT/build_summary.txt"
  for i in "${!PRESETS[@]}"; do
    build_preset "${PRESETS[$i]}" "${EXPECTED_TESTS[$i]}"
    [ "$BUILD_VERDICT" = PASS ] || ok=0
  done
  [ "$ok" -eq 1 ] || stop "build or ctest failed; no measurements"
  { [ -x "$RUN" ] && [ -x "$BENCH" ] && [ -x "$TILE_STRICT" ]; } ||
    stop "sbmc_run or sbmc_bench of cuda, or test_sb_tile of cuda-strict, missing"
  ncu_smoke

  # 3. and 4. Equality and sanitizers.
  equal G1 data/gset/G1 200 --dt auto --dt-factor 0.5 --c0 lambda || ok=0
  equal K2000 "$K2000" 50 --dt auto --c0 lambda || ok=0
  local clean='^(ATTACHED_CLEAN|TILE_UNSUPPORTED)$' variant
  for variant in g3 g3c; do
    sanitize "memcheck_${variant}_G1" 'rep 0:' --tool memcheck --error-exitcode 1 \
      --report-api-errors no "$RUN" --algo dsb --variant "$variant" --no-telemetry --warmup 0 \
      --instance data/gset/G1 --replicas 33 --steps 50 --dt 0.5
    [[ "$SANITIZER_VERDICT" =~ $clean ]] || ok=0
    sanitize "memcheck_${variant}_dense1031" 'rep 0:' --tool memcheck --error-exitcode 1 \
      --report-api-errors no "$RUN" --algo dsb --variant "$variant" --no-telemetry --warmup 0 \
      --dense 1031 --instance-seed 1 --replicas 1031 --steps 20 --dt 1.25
    [[ "$SANITIZER_VERDICT" =~ $clean ]] || ok=0
  done
  racecheck_all || ok=0
  [ "$ok" -eq 1 ] || stop "equality or sanitizers failed; no measurements"

  # 5. to 8. Roofs, measurements, reports, profiles (after the measurement) and analysis.
  roofs || ok=0
  measure_all || ok=0
  algorithms || ok=0
  profiles || ok=0
  analysis || ok=0

  # 9. Summary.
  git_status_line
  [ "$GIT_OK" -eq 1 ] || ok=0
  local verdict=FAIL
  [ "$ok" -ne 1 ] || verdict=PASS
  say "F13R5_VERDICT: $verdict (total $(($(date +%s) - start_all)) s, estimate" \
    "$((ESTIMATE_MIN * 60)) s; full logs: $LOGDIR/)"
  emit_summary
  [ "$ok" -eq 1 ]
}

trap 'exit 130' INT TERM
if [ "$#" -ne 1 ] || [ -z "${1//[[:space:]]/}" ] || [[ "$1" == *$'\n'* || "$1" == *$'\r'* ]] ||
  [[ "$1" == *"<"* || "$1" == *">"* ]]; then
  echo 'usage: bash scripts/laptop/f13r5.sh "NOTES" (one nonempty line without < and >)' >&2
  exit 2
fi
NOTES=$1
run_all
