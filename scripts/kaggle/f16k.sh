#!/usr/bin/env bash
# Phase 16, part 3: one Kaggle session (GPU T4 x2, Internet on). Publish fase-16 first.
# Paste this notebook cell (adjust NOTES to describe the actual session):
#   %%bash
#   set -euo pipefail
#   REF=fase-16
#   cd "$(mktemp -d)"
#   git clone -q https://github.com/simonews/sb-maxcut && cd sb-maxcut
#   git checkout -q "$REF"
#   scripts/kaggle/f16k.sh --ref "$REF" --notes "Kaggle GPU T4 x2 E11"
# Download sbmc_f16k_*.tar.gz (includes the archive of kaggle_run.sh) from /kaggle/working.
# On the laptop: mkdir -p results/f16/kaggle; tar -xzf ARCHIVE -C results/f16/kaggle.
# Exit 0: PASS; 1: FAIL, STOP or PARTIAL (not all steps passed); 2: usage; 130: interrupted.
# Estimate 60-120 min including builds, checks and E11. Budget checked before each
# measurement stage and group. Smoke uses an existing laptop venv and CUDA preset.
# Raw command output goes to live logs, not the terminal, until the final secret scan.
# Kaggle exports a notebook-only backend unavailable in the project venv.
unset MPLBACKEND
set -uo pipefail

usage() {
  echo 'Usage: scripts/kaggle/f16k.sh --ref LABEL --notes "NOTES"' \
    '[--budget-min 150] [--out DIR] [--smoke]'
}
usage_error() { usage >&2; exit 2; }
ref="" notes="" out="" budget=150 smoke=0
while (($#)); do
  case "$1" in
    --ref|--notes|--out|--budget-min)
      (($# >= 2)) && [[ -n "$2" ]] || usage_error
      case "$1" in
        --ref) ref=$2;; --notes) notes=$2;; --out) out=$2;; --budget-min) budget=$2;;
      esac
      shift 2;;
    --smoke) smoke=1; shift;;
    -h|--help) usage; exit 0;;
    *) usage_error;;
  esac
done
[[ -n "$ref" && -n "${notes//[[:space:]]/}" && "$notes" != *$'\n'* && "$notes" != *$'\r'* &&
   "$notes" != *'<'* && "$notes" != *'>'* && "$budget" =~ ^[0-9]{1,6}$ ]] || usage_error
budget=$((10#$budget))
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P) || exit 1
[[ "$(pwd -P)" == "$repo" ]] || { echo 'STOP: run from the clone root' >&2; exit 1; }
# Capture the original status before creating the documented local fallback output directory.
initial_status=$(git status --porcelain 2>/dev/null) || exit 1
if [[ -z "$out" ]]; then
  if [[ -d /kaggle/working ]]; then out=/kaggle/working; else out=./kaggle-out; fi
fi
mkdir -p -- "$out" || exit 1
out=$(cd -- "$out" && pwd -P) || exit 1
label=$(printf '%s' "$ref" | tr -c 'A-Za-z0-9._-' '-')
name="sbmc_f16k_${label}_$(date -u +%Y%m%d-%H%M%S)"
run="$out/$name"
archive="$run.tar.gz"
mkdir -- "$run" && mkdir -- "$run/logs" || exit 1
summary="$run/summary.txt"
: >"$summary" || exit 1
SECONDS=0
hard=0 partial=0 active="" interrupted=0 phase="" phase_start=0
py=.venv/bin/python
monitor="" scratch="" nccl_tmp=
e11="$run/e11"
mkdir "$e11" || exit 1
export MPLCONFIGDIR="$run/.cache/mpl" XDG_CACHE_HOME="$run/.cache"
export PYTHONDONTWRITEBYTECODE=1
if ((EUID == 0)); then
  export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
fi
while IFS= read -r var; do unset "$var"; done < <(compgen -v OMP_)
stop_monitor() {
  if [[ -n "$monitor" ]]; then
    kill "$monitor" 2>/dev/null || true
    wait "$monitor" 2>/dev/null || true
    monitor=
  fi
}
threads=$(nproc) || exit 1
say() { printf '%s\n' "$*" >>"$summary"; }
fail() { hard=1; }
phase_end() {
  if [[ -n "$phase" ]]; then
    printf '%s PHASE_END %s duration_s=%s\n' "$(date -u +%FT%TZ)" "$phase" \
      "$((SECONDS-phase_start))" >>"$run/timing.log"
    phase=
  fi
}
phase_begin() {
  phase_end
  phase=$1; phase_start=$SECONDS
  printf '%s PHASE_START %s\n' "$(date -u +%FT%TZ)" "$phase" >>"$run/timing.log"
}

# A separate process group permits cancellation of the command, its tee and descendants.
# The raw logs remain available as the command runs, including logs of the nested Kaggle script.
logged() {
  local log=$1 rc start=$SECONDS
  shift
  printf '%s START %s\n' "$(date -u +%FT%TZ)" "$log" >>"$run/timing.log"
  printf 'START %s\n' "$log" >&2
  # shellcheck disable=SC2016
  setsid bash -c 'set -o pipefail; log=$1; shift; "$@" 2>&1 | tee "$log" >/dev/null' \
    bash "$run/logs/$log" "$@" </dev/null &
  active=$!
  wait "$active"; rc=$?
  active=
  printf '%s END %s exit=%s duration_s=%s\n' "$(date -u +%FT%TZ)" "$log" "$rc" \
    "$((SECONDS-start))" >>"$run/timing.log"
  return "$rc"
}

# Same fixed-string scan as kaggle_run.sh (environment variable names are never printed here).
# If a value is found, remove matching files from this run and all nested archives; do not
# publish the original summary. No command line or diagnostic contains the value itself.
scan_secrets() {
  local var value rc hits file
  scan_count=0; scan_found=0; scan_errors=0
  hits=$(mktemp "$run/.f16k-scan.XXXXXX") || { scan_errors=1; return; }
  while IFS= read -r var; do
    case "${var^^}" in *TOKEN*|*SECRET*|*KEY*|*PASSWORD*) ;; *) continue;; esac
    value=${!var-}
    ((${#value} >= 8)) || continue
    if ! printf '%s\n' "$value" | awk 'length($0)>=8 {found=1} END {exit !found}'; then
      continue
    fi
    scan_count=$((scan_count+1))
    rc=0
    grep --exclude=".f16k-scan.*" -rlZF -f <(printf '%s\n' "$value" | awk 'length($0)>=8') \
      -- "$run" >"$hits" || rc=$?
    if ((rc == 0)); then
      scan_found=$((scan_found+1))
      while IFS= read -r -d '' file; do
        rm -f -- "$file" || scan_errors=$((scan_errors+1))
      done <"$hits"
    elif ((rc != 1)); then scan_errors=$((scan_errors+1)); fi
  done < <(compgen -e)
  rm -f -- "$hits"
}
finish() {
  local verdict=PASS rc=0
  trap '' INT TERM
  if ((interrupted)); then say 'INTERRUPTED: logs retained where possible'; hard=1; fi
  phase_begin 10_finalize
  stop_monitor
  cd "$repo" || exit 1
  if [[ -n "$nccl_tmp" ]]; then rm -rf -- "$nccl_tmp"; fi
  if [[ -n "$scratch" ]]; then rm -rf -- "$scratch" || exit 1; fi
  rm -rf -- "$run/.cache" || exit 1
  if [[ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]]; then
    say 'GIT_STATUS: FAIL (tracked changes)'; hard=1
  fi
  # Scan also the summary and the uncompressed nested logs (a compressed stream alone is not
  # sufficient for a fixed-string search). The nested script has its own secret scan as well.
  scan_secrets
  if ((scan_found || scan_errors)); then
    find "$run" -type f -name '*.tar.gz' -delete
    : >"$summary"
    say "SECRETS: FAIL (matches=$scan_found scan_errors=$scan_errors; no archive)"
    hard=1
  else
    say "SECRETS: PASS ($scan_count variables searched)"
  fi
  if ((hard)); then verdict=FAIL; rc=1
  elif ((smoke && partial)); then verdict=FAIL; rc=1
  elif ((partial)); then verdict=PARTIAL; rc=1
  elif ((smoke)); then verdict=SMOKE_PASS; fi
  phase_end
  say "F16K_ELAPSED: ${SECONDS} s"
  say "F16K_VERDICT: $verdict"
  if ((scan_found == 0 && scan_errors == 0)); then
    if ! tar -czf "$archive" -C "$out" "$name"; then
      rm -f -- "$archive"
      sed -i '$d' "$summary"
      say 'ARCHIVE: FAIL'
      say 'F16K_VERDICT: FAIL'
      rc=1
    fi
  fi
  cat -- "$summary"
  if ((interrupted)); then exit 130; fi
  exit "$rc"
}
# shellcheck disable=SC2329
interrupt() {
  interrupted=1
  if [[ -n "$active" ]]; then
    kill -TERM -- "-$active" 2>/dev/null || kill -TERM "$active" 2>/dev/null || true
    wait "$active" 2>/dev/null || true
    printf '%s INTERRUPTED active command\n' "$(date -u +%FT%TZ)" >>"$run/timing.log"
    active=
  fi
  finish
}
trap interrupt INT TERM
stop() { say "STOP: $1"; fail; finish; }
budget_ok() {
  local step=$1
  if ((SECONDS >= budget*60)); then
    say "$step: SKIPPED (budget)"; partial=1; return 1
  fi
  return 0
}

# 1. Context.
phase_begin 1_context
say "# F16K estimate=60-120min smoke=$smoke ref=$label NOTES: $notes"
commit=$(git rev-parse HEAD 2>/dev/null) || stop 'cannot determine commit'
branch=$(git branch --show-current 2>/dev/null) || stop 'cannot determine branch'
{
  printf 'date_utc: %s\ncommit: %s\nbranch: %s\nnproc: %s\n' \
    "$(date -u +%FT%TZ)" "$commit" "$branch" "$threads"
  printf 'git_status_porcelain:\n%s\nCUDA_VISIBLE_DEVICES: %s\n' \
    "$initial_status" "${CUDA_VISIBLE_DEVICES-unset}"
} >"$run/context.txt"
[[ -z "$initial_status" ]] || stop 'clone is not clean'
[[ "$threads" =~ ^[1-9][0-9]*$ ]] || stop 'invalid nproc'
ctest_results() {
  awk '/^ *[0-9]+\/[0-9]+ +Test +#[0-9]+: / {
    sub(/^ *[0-9]+\/[0-9]+ +Test +#[0-9]+: +/, ""); name=$1;
    if ($0 ~ /\*\*\*Skipped/) print "skipped", name;
    else if ($0 ~ /\*\*\*/ || $0 !~ /Passed/) print "failed", name;
    else print "passed", name;
  }' "$1"
}
logged 1_gpu.log nvidia-smi -L || stop 'nvidia-smi failed'
gpus=$(grep -c '^GPU [0-9]' "$run/logs/1_gpu.log")
((gpus >= 1)) || stop 'no GPU'
((smoke || gpus >= 2)) || stop 'two GPUs required'
logged 1_mpi.log mpiexec --version || stop 'mpiexec missing'
logged 1_ompi.log bash -c 'ompi_info --parsable --all | grep mpi_built_with_cuda_support' ||
  say 'OMPI_CUDA: unknown'
grep mpi_built_with_cuda_support "$run/logs/1_ompi.log" >>"$run/context.txt" || true
say "CONTEXT: PASS (commit=$commit GPUs=$gpus threads=$threads)"
phase_begin 2_python
if ((!smoke)); then
  # Isolate all side effects of the unchanged setup, build and environment scripts, outside
  # the output folder: /kaggle/working is limited to 20 GB and is archived, while the toolkit
  # and the three build trees take several GB. Removed by finish.
  scratch=$(mktemp -d "${TMPDIR:-/tmp}/sbmc_f16k.XXXXXX") ||
    stop 'cannot create session workspace'
  export XDG_DATA_HOME="$scratch/data-home"
  logged 2_clone.log git clone -q --no-hardlinks --no-checkout "$repo" "$scratch/src" ||
    stop 'local clone failed'
  cd "$scratch/src" || stop 'cannot enter clone'
  logged 2_checkout.log git checkout -q --detach "$commit" || stop 'checkout failed'
  logged 2_python.log scripts/setup_python.sh || stop 'Python setup failed'
  if [[ ! -s data/raw/k2000/WK2000_1.rud ]]; then
    logged 2_data.log scripts/fetch_data.sh --k2000 || say 'K2000: unavailable'
  fi
fi
logged 2_import.log "$py" -I -B -c 'import numpy, matplotlib' || stop 'Python import failed'
[[ -s data/gset/G1 && -s data/gset/G22 ]] || stop 'missing G1 or G22'

# Only accept the tile skip after positively identifying all visible GPUs as non-sm_89.
no_sm89() {
  local caps="$run/logs/3_compute_cap.log"
  local -a devices=()
  if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then devices=(-i "$CUDA_VISIBLE_DEVICES"); fi
  logged 3_compute_cap.log nvidia-smi --query-gpu=compute_cap --format=csv,noheader \
    "${devices[@]}" || return 1
  awk '{gsub(/[[:space:]]/, ""); if ($0 !~ /^[0-9]+[.][0-9]+$/ || $0 == "8.9") bad=1}
       END {exit (bad || !NR)}' "$caps"
}

check_build() {
  local preset=$1 prefix=$2 expected=$3 counts="$run/logs/$1.counts"
  local total failed skipped bad warnings verdict=PASS
  ctest_results "${prefix}_ctest.log" >"$counts" || hard=1
  total=$(wc -l <"$counts")
  failed=$(awk '$1=="failed"{print $2}' "$counts" | paste -sd ',' -)
  skipped=$(awk '$1=="skipped"{print $2}' "$counts" | paste -sd ',' -)
  bad=$(grep '^skipped ' "$counts" | grep -Ev ' (test_sync_from_zip|test_k2000)$' || true)
  if grep -qx 'skipped test_sb_tile' "$counts" && no_sm89; then
    bad=$(grep -vx 'skipped test_sb_tile' <<<"$bad" || true)
    skipped=${skipped/test_sb_tile/test_sb_tile (sm_89 only)}
  fi
  warnings=$(cat "${prefix}_configure.log" "${prefix}_build.log" 2>/dev/null |
    grep -ci warning || true)
  if ((total != expected || warnings)) || [[ -n "$failed$bad" ]]; then
    verdict=FAIL; hard=1
  fi
  say "BUILD_$preset: $verdict (total=$total/$expected warnings=$warnings" \
    "failed=${failed:-none} skipped=${skipped:-none})"
}

phase_begin 3_kaggle
preset=cuda
if ((!smoke)); then
  preset=t4
  logged 3_kaggle_run.log scripts/kaggle_run.sh --ref "$ref" --out "$run" ||
    { say 'KAGGLE_RUN: FAIL (see logs/3_kaggle_run.log)'; hard=1; }
  shopt -s nullglob
  nested=("$run"/sbmc_*/)
  shopt -u nullglob
  (("${#nested[@]}" == 1)) || stop 'missing nested results'
  inner=${nested[0]%/}
  if grep -q '^secret_scan: FOUND' "$inner/summary.txt"; then
    rm -rf -- "$inner" "$run/logs/3_kaggle_run.log"
    stop 'nested secret scan failed'
  fi
  for base in t4-strict t4; do check_build "$base" "$inner/3_$base" 57; done
fi
phase_begin 4_nccl
build="build/$preset-mpi"
multi="$build/apps/sbmc_multi"
if ((!smoke)); then
  logged 4_setup.log scripts/setup_nccl_pypi.sh || stop 'NCCL setup failed'
  grep -q '^NCCL 2\.28\.9 at ' "$run/logs/4_setup.log" || stop 'expected NCCL 2.28.9'
fi
toolkit=$(python3 -I -c 'import json
print(json.load(open("CMakeUserPresets.json"))["vendor"]["sbmc"]["toolkit-root"])' \
  2>"$run/logs/4_root.log") || stop 'missing toolkit root'
phase_begin 5_build
if ((!smoke)) || [[ ! -x "$multi" ]]; then
  logged 5_configure.log cmake --preset "$preset" -B "$build" -DSBMC_ENABLE_MPI=ON \
    -DSBMC_ENABLE_NCCL=ON || stop "BUILD_$preset-mpi: FAIL"
  logged 5_build.log cmake --build "$build" ||
    stop "BUILD_$preset-mpi: FAIL"
  if ((!smoke)); then
    logged 5_ctest.log ctest --test-dir "$build" --output-on-failure || hard=1
    check_build t4-mpi "$run/logs/5" 65
  fi
fi
logged 5_version.log "$multi" --version || stop "cannot read version"
grep -q 'nccl=2\.28\.9' "$run/logs/5_version.log" || stop 'expected sbmc_multi with NCCL 2.28.9'
say "NCCL: 2.28.9"

standalone() {
  local label=$1 tag=$2 log="$run/logs/$1.log" rc=0 line
  shift 2
  logged "$label.log" "$@" || rc=$?
  line=$(grep -m1 "^${tag}_SUMMARY:" "$log")
  if ((rc == 0)) && [[ -n "$line" ]] && grep -qx "${tag}_VERDICT: PASS" "$log"; then
    say "$label: PASS ($line)"
  else
    say "$label: FAIL ($line exit=$rc, logs/$label.log)"
    hard=1
  fi
}

phase_begin 6_tests
mpi=(mpiexec -n 2 --oversubscribe)
m2="$build/tests/multi/test_m2"
if budget_ok TESTS; then
  standalone TEST_M1 M1 "${mpi[@]}" "$build/tests/multi/test_m1"
  standalone TEST_M2_MPI M2 "${mpi[@]}" "$m2" --exchange mpi
  if ((gpus < 2)); then
    say 'TEST_M2_NCCL: SKIPPED (one GPU)'
    say 'MEMCHECK: SKIPPED (one GPU)'
  elif budget_ok TEST_M2_NCCL; then
    standalone TEST_M2_NCCL M2 env NCCL_DEBUG=INFO "${mpi[@]}" "$m2" --exchange nccl
    transport=$(grep -oE 'via (P2P|SHM|NET)' "$run/logs/TEST_M2_NCCL.log" |
      sort -u | paste -sd ',' -)
    say "NCCL_TRANSPORT: ${transport:-unknown}"
    if budget_ok MEMCHECK; then
      log="$run/logs/MEMCHECK.log"
      if logged MEMCHECK.log "${mpi[@]}" "$toolkit/bin/compute-sanitizer" --tool memcheck \
        --error-exitcode 1 --report-api-errors no "$m2" --exchange nccl &&
        [[ $(grep -c 'ERROR SUMMARY: 0 errors' "$log") == 2 ]] &&
        grep -qx 'M2_VERDICT: PASS' "$log"; then
        say 'MEMCHECK: PASS (2/2)'
      else say 'MEMCHECK: FAIL (logs/MEMCHECK.log)'; hard=1; fi
    fi
  fi
fi

benchmark() {
  local tmp root shim exe peak
  nccl_tmp=$(mktemp -d) || return 1
  tmp=$nccl_tmp
  root="$toolkit/../nccl"
  shim=$(python3 -I -c 'import json
print(json.load(open("CMakeUserPresets.json"))["vendor"]["sbmc"]["lib-shim"])' \
    2>>"$run/logs/4_root.log") || return 1
  mkdir -p "$tmp/nccl/lib" || return 1
  ln -s "$root/include" "$tmp/nccl/include" || return 1
  ln -s "$root/lib/libnccl.so.2" "$tmp/nccl/lib/libnccl.so" || return 1
  logged 7_clone.log git clone --quiet --depth 1 --branch v2.22.0 \
    https://github.com/NVIDIA/nccl-tests.git "$tmp/tests" || return 1
  exe="$tmp/build/all_gather_perf"
  logged 7_make.log env LIBRARY_PATH="$shim:$toolkit/lib:$tmp/nccl/lib" \
    make -C "$tmp/tests/src" -j "$threads" MPI=0 CUDA_HOME="$toolkit" NCCL_HOME="$tmp/nccl" \
    NVCC_GENCODE="-gencode=arch=compute_75,code=sm_75" BUILDDIR="$tmp/build" "$exe" || return 1
  logged 7_perf.log env LD_LIBRARY_PATH="$root/lib:$shim:$toolkit/lib:${LD_LIBRARY_PATH:-}" \
    "$exe" -b 1M -e 1G -f 2 -g 2 -n 20 -w 5 || return 1
  peak=$(awk '$1 ~ /^[0-9]+$/ && NF>=13 && $13==0 && $12>m {m=$12}
    END {if (m>0) print m; else exit 1}' "$run/logs/7_perf.log") || return 1
  cp "$run/logs/7_perf.log" "$e11/all_gather_perf.txt" || return 1
  say "NCCL_TESTS: PASS (peak busbw=$peak GB/s)"
}
phase_begin 7_nccl_tests
if ((smoke)); then say 'NCCL_TESTS: SKIPPED (smoke)'
elif budget_ok NCCL_TESTS; then
  benchmark || say 'NCCL_TESTS: FAIL (clone, build or measurement unavailable, logs/7_*.log)'
fi

# Per-call markers associate rank reports with a configuration even after a failed run.
measure() {
  local group=$1 n=$2 r=$3 p=$4 variant=m2-nccl reps=3 warm=1 steps=20
  local label="E11_${1}_${2}_${3}_np$4" rc=0 log="$run/logs/8_${1}_${2}_${3}_np$4.log"
  local -a cmd
  if ((smoke)); then reps=1; warm=0; steps=5; fi
  if [[ "$group" == capacity && "$p" == 1 ]]; then reps=1; warm=0; fi
  if [[ "$group" == g2 ]]; then
    variant=g2
    cmd=("$build/apps/sbmc_run" --no-telemetry)
  else
    cmd=(mpiexec -n "$p" --oversubscribe "$multi")
    if [[ "$group" == m1 ]]; then
      variant=m1-g2
      cmd+=(--mode m1)
    else
      if [[ "$group" == mpi ]] || ((gpus == 1 && p == 2)); then variant="m2-mpi"; fi
      cmd+=(--mode m2 --exchange "${variant#m2-}")
    fi
  fi
  local team=$((threads/p))
  ((team > 0)) || team=1
  cmd+=(--variant g2 --dense "$n" --instance-seed 1 --algo dsb --dt 1.25 --c0 0.001
    --replicas "$r" --steps "$steps" --seed 1 --reps "$reps" --warmup "$warm" --target none
    --threads "$team" --gpu-check device --out "$e11/e11.csv"
    --replica-out "$e11/e11_replicas.csv" --tag "e11_$group" --notes "$notes")
  local say_rank="# E11 $group $variant $n $r $p"
  echo "$say_rank" >>"$e11/ranks.txt"
  # shellcheck disable=SC2016
  logged "${log##*/}" bash -c 'dest=$1; shift; exec "$@" 2>"$dest"' \
    bash "$log.err" "${cmd[@]}" || rc=$?
  sed -e '/^Error in sitecustomize/d' -e '/^ModuleNotFoundError: No module named/d' \
    "$log.err" >>"$e11/ranks.txt"
  local reason
  reason=$(grep -E '^sbmc_(multi|run): ' "$log.err" |
    grep -vE '^sbmc_multi: m[12] call=' | head -n 1 | cut -c1-220)
  if [[ "$group" == capacity && "$p" == 1 ]]; then
    if ((rc == 0)); then say 'CAPACITY_NP1: ACCEPTED'; return
    elif [[ "$reason" == *'the run needs'*'free'* ]]; then
      say "CAPACITY_NP1: REJECTED ($reason)"; return
    fi
  fi
  if ((rc)); then
    say "$label: FAIL (${reason:-exit $rc}, logs/${log##*/}.err)"
    partial=1
  else say "$label: PASS ($variant)"; fi
}

phase_begin 8_campaign
: >"$e11/ranks.txt"
if budget_ok E11; then
  query=index,timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw
  nvidia-smi --query-gpu="$query" --format=csv -lms 500 >"$e11/gpu_log.csv" \
    2>"$run/logs/8_gpu.log" &
  monitor=$!
  small=20000 weak=113137 capacity=150000
  strong_n=(20000 40000 80000); mpi_n=(20000 80000)
  rs=(64 256 1024); m1_rs=(256 1024 2048); pair_rs=(256 1024)
  if ((smoke)); then
    small=2048 weak=4096 capacity=4096
    strong_n=(2048); mpi_n=(2048); rs=(64); m1_rs=(64); pair_rs=(64)
  fi
  if budget_ok E11_g2; then
    for r in "${rs[@]}"; do measure g2 "$small" "$r" 1; done
  fi
  if budget_ok E11_strong; then
    for n in "${strong_n[@]}"; do
      for r in "${rs[@]}"; do
        for p in 1 2; do measure strong "$n" "$r" "$p"; done
      done
    done
  fi
  if budget_ok E11_m1; then
    for r in "${m1_rs[@]}"; do
      for p in 1 2; do measure m1 "$small" "$r" "$p"; done
    done
  fi
  if budget_ok E11_mpi; then
    for n in "${mpi_n[@]}"; do
      for r in "${pair_rs[@]}"; do measure mpi "$n" "$r" 2; done
    done
  fi
  if budget_ok E11_weak; then
    for r in "${pair_rs[@]}"; do measure weak "$weak" "$r" 2; done
  fi
  if budget_ok E11_capacity; then
    for r in "${pair_rs[@]}"; do measure capacity "$capacity" "$r" 2; done
    measure capacity "$capacity" "${pair_rs[0]}" 1
  fi
  stop_monitor
  if ! grep -qE '^[[:space:]]*[0-9]+,' "$e11/gpu_log.csv"; then
    say 'TELEMETRY: FAIL (see logs/8_gpu.log)'; partial=1
  fi
fi
phase_begin 9_analysis
if [[ ! -s "$e11/e11.csv" ]] && ((partial)); then
  say 'ANALYSIS: SKIPPED (no measurements)'
elif logged 9_analysis.log "$py" -I -B python/sbmc_e11.py --e11 "$e11" --out "$e11/analysis" &&
  grep -qx E11_DONE "$run/logs/9_analysis.log"; then
  say 'ANALYSIS: PASS (e11/analysis/analysis.txt)'
else say 'ANALYSIS: FAIL (logs/9_analysis.log)'; hard=1; fi
finish
