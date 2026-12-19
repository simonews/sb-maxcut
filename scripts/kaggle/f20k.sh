#!/usr/bin/env bash
# Phase 20, command F20-C6: one Kaggle session (GPU T4 x2, Internet on) for what has never run
# on sm_75 or on two GPUs: M3 on two GPUs, G3b, G4, G5, G6 (FP16), G7, G8, G9 and O1.
# No campaigns. Publish fase-20 first. Paste this notebook cell (adjust NOTES):
#   %%bash
#   set -euo pipefail
#   REF=fase-20
#   cd "$(mktemp -d)"
#   git clone -q https://github.com/simonews/sb-maxcut && cd sb-maxcut
#   git checkout -q "$REF"
#   scripts/kaggle/f20k.sh --ref "$REF" --notes "Kaggle GPU T4 x2 F20-R6 validation"
# Download sbmc_f20k_*.tar.gz (includes the archive of kaggle_run.sh) from /kaggle/working.
# On the laptop: mkdir -p results/f20/kaggle; tar -xzf ARCHIVE -C results/f20/kaggle.
# Laptop smoke test (one GPU, existing build/cuda, clean tree on the fase-20 commit; the steps
# that need two GPUs print SKIP (smoke); outputs in ~/sbmc_logs/f20k, outside the repository):
#   scripts/kaggle/f20k.sh --smoke --ref smoke --notes "F20-R6 smoke"
# Exit 0: PASS or SMOKE_PASS; 1: FAIL, STOP or PARTIAL (not all steps passed); 2: usage;
# 130: interrupted.
# Estimate 70-110 min, 86 min as the central value, from the build of the t4 preset (3.5 min on
# 2 cores of the development workspace, taken as 5 min on the 4 vCPU of Kaggle) and from the
# 102 min of f16k.sh (its E11 of 35 configurations is not repeated here):
#   context, venv, K2000                                          3
#   kaggle_run.sh: toolkit 4 + 2 x (build 5 + ctest 7) + smoke 1  29
#   GPU tests alone 6 + memcheck of G9 3                           9
#   NCCL 1 + build t4-mpi 5 + ctest of 78 tests 7                 13
#   M3: tests 2 + 30 runs of the equality 6 + memcheck 5          13 (2 backends, 2 instances)
#   EQ on T4: 8 dSB runs on K2000, 2 on G22, 2 SA runs             7
#   timing: 4 + 1 + 2 + 2 runs, 4 pair runs with dense 32000      10
#   secret scan and archive                                        2
#                                                                 86
# Budget (default 150 min) is checked before each stage and each group; the timing is INFO and
# is skipped, without making the run PARTIAL, when the budget is gone.
# Raw command output goes to live logs, not the terminal, until the final secret scan.
# Kaggle exports a notebook-only backend unavailable in the project venv.
unset MPLBACKEND
set -uo pipefail
# The quick modes belong to the sanitizer runs only.
unset SBMC_BMMA_QUICK SBMC_SA_GPU_QUICK SBMC_BSB_PROBE SBMC_STREAM_BIG

usage() {
  echo 'Usage: scripts/kaggle/f20k.sh --ref LABEL --notes "NOTES"' \
    '[--budget-min 150] [--out DIR] [--smoke]'
}
usage_error() { usage >&2; exit 2; }
ref="" notes="" out="" budget=150 smoke=0
while (($#)); do
  case "$1" in
    --ref|--notes|--out|--budget-min)
      if (($# < 2)) || [[ -z "$2" ]]; then usage_error; fi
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
  # Outside Kaggle the default is outside the clone: a folder in the tree would be an
  # untracked change for the next commit (review of cldArchitect).
  if [[ -d /kaggle/working ]]; then out=/kaggle/working; else out="$HOME/sbmc_logs/f20k"; fi
fi
mkdir -p -- "$out" || exit 1
out=$(cd -- "$out" && pwd -P) || exit 1
label=$(printf '%s' "$ref" | tr -c 'A-Za-z0-9._-' '-')
run_name="sbmc_f20k_${label}_$(date -u +%Y%m%d-%H%M%S)"
run="$out/$run_name"
archive="$run.tar.gz"
mkdir -- "$run" && mkdir -- "$run/logs" "$run/eq" "$run/m3" "$run/timing" || exit 1
summary="$run/summary.txt"
: >"$summary" || exit 1
SECONDS=0
hard=0 partial=0 active="" interrupted=0 phase="" phase_start=0
py=.venv/bin/python
scratch="" nccl_tmp=""
export MPLCONFIGDIR="$run/.cache/mpl" XDG_CACHE_HOME="$run/.cache"
export PYTHONDONTWRITEBYTECODE=1
if ((EUID == 0)); then
  export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
fi
while IFS= read -r var; do unset "$var"; done < <(compgen -v OMP_)
threads=$(nproc) || exit 1
# A solver run, a standalone test and a sanitizer run have these limits, in seconds. They run
# under timeout --foreground: without it timeout moves its command to another process group,
# which the interruption of this script (a kill of the group of logged) would not reach.
case_timeout=1800 test_timeout=1800 sanitizer_timeout=3600

# Contract of the standalone GPU tests on sm_75, from the code of the tests (F20-R6, section
# 5.2 of the report): the exact summary line. The tests that are not listed (G3b, G4, G5) have
# counts that no branch of the code ties to the architecture, so only their structure is
# checked: every part passed/total with passed == total and total > 0, except T7 (strict
# presets only), which must be 0/0. On the laptop (--smoke, sm_89) the structure is checked
# for all of them.
ballistic='SB_BALLISTIC_SUMMARY: H=9/9 T3S=40/40 T3R=40/40 TR=4/4 EVAL=12/12 DET=2/2 CHK=2/2'
declare -A expect_line=(
  [test_sb_bmma]='BMMA_SUMMARY: sass=75 configs=2 comparisons=108'
  [test_sb_graph]='SB_GRAPH_SUMMARY: H=5/5 EQ=189/189 CHK=21/21 REP=21/21'
  [test_sb_ballistic]=$ballistic
  [test_sb_stream]='SB_STREAM_SUMMARY: H=31/31 EQ=26/26 REP=2/2 CHK=2/2 G4=1/1 BIG=0/0'
  [test_sa_gpu]='SA_GPU_SUMMARY: H=27/27 EQ=31/31 REP=2/2 CHK=2/2'
)
# "test|tag|parts that must be 0/0", in the order of the report (G3b, G4, G5, G6, G7, O1, G8, G9).
gpu_tests=(
  'test_sb_wmma|SB_WMMA|T7' 'test_sb_bits|SB_BITS|T7' 'test_sb_sparse|SB_SPARSE|T7'
  'test_sb_ballistic|SB_BALLISTIC|' 'test_sb_graph|SB_GRAPH|' 'test_sb_stream|SB_STREAM|BIG'
  'test_sa_gpu|SA_GPU|' 'test_sb_bmma|BMMA|'
)
# Equalities with G2 reported as INFO only: the production presets (t4 here) do not make the
# tests of G1, of the fused G3b and of G5 compare with G2 either (the strict presets do). Remove
# a name to make its equality part of the verdict.
eq_info=(g1 g3b g5)
# "label|options" of the dSB runs of the equality on T4; the first is the reference.
k2000_cases=(
  'g2|--variant g2' 'g1|--variant g1' 'g3b|--variant g3b'
  'g4|--variant g4 --bit-encoding 1' 'g9|--variant g9 --bmma-config auto'
  'g9_k128_64x32|--variant g9 --bmma-config k128_64x32'
  'g9_k128_128x64|--variant g9 --bmma-config k128_128x64' 'g7|--variant g2 --cuda-graph'
)
g22_cases=('g2|--variant g2' 'g5|--variant g5')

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
  hits=$(mktemp "$run/.f20k-scan.XXXXXX") || { scan_errors=1; return; }
  while IFS= read -r var; do
    case "${var^^}" in *TOKEN*|*SECRET*|*KEY*|*PASSWORD*) ;; *) continue;; esac
    value=${!var-}
    ((${#value} >= 8)) || continue
    if ! printf '%s\n' "$value" | awk 'length($0)>=8 {found=1} END {exit !found}'; then
      continue
    fi
    scan_count=$((scan_count+1))
    rc=0
    grep --exclude=".f20k-scan.*" -rlZF -f <(printf '%s\n' "$value" | awk 'length($0)>=8') \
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
  say "F20K_ELAPSED: ${SECONDS} s"
  say "F20K_VERDICT: $verdict"
  if ((scan_found == 0 && scan_errors == 0)); then
    if ! tar -czf "$archive" -C "$out" "$run_name"; then
      rm -f -- "$archive"
      sed -i '$d' "$summary"
      say 'ARCHIVE: FAIL'
      say 'F20K_VERDICT: FAIL'
      rc=1
    fi
  fi
  cat -- "$summary"
  if ((interrupted)); then exit 130; fi
  exit "$rc"
}
# shellcheck disable=SC2317,SC2329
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
# The INFO measurements do not make the run PARTIAL when the budget is gone.
budget_info() {
  if ((SECONDS >= budget*60)); then say "$1: SKIPPED (budget)"; return 1; fi
  return 0
}
in_list() {
  local item=$1 x
  shift
  for x in "$@"; do [[ "$x" == "$item" ]] && return 0; done
  return 1
}

# 1. Context.
phase_begin 1_context
say "# F20K estimate=70-110min smoke=$smoke ref=$label NOTES: $notes"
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
devices=()
if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then devices=(-i "$CUDA_VISIBLE_DEVICES"); fi
logged 1_compute_cap.log nvidia-smi --query-gpu=compute_cap --format=csv,noheader \
  "${devices[@]}" || stop 'cannot read the compute capability'
caps=$(awk '{gsub(/[[:space:]]/, ""); printf "%s%s", (NR > 1 ? "," : ""), $0}' \
  "$run/logs/1_compute_cap.log")
if ((!smoke)); then
  awk '{gsub(/[[:space:]]/, ""); if ($0 != "7.5") bad=1} END {exit (bad || NR < 2)}' \
    "$run/logs/1_compute_cap.log" || stop "expected compute capability 7.5 on two GPUs, got: $caps"
fi
cpuinfo=${F20K_CPUINFO:-/proc/cpuinfo}  # F20K_CPUINFO: only for the tests of this script
vnni=0
if grep -qw avx_vnni "$cpuinfo" 2>/dev/null; then vnni=1; fi
logged 1_mpi.log mpiexec --version || stop 'mpiexec missing'
logged 1_ompi.log bash -c 'ompi_info --parsable --all | grep mpi_built_with_cuda_support' ||
  say 'OMPI_CUDA: unknown'
grep mpi_built_with_cuda_support "$run/logs/1_ompi.log" >>"$run/context.txt" || true
ompi_cuda=$(grep -m1 mpi_built_with_cuda_support "$run/logs/1_ompi.log" 2>/dev/null)
ompi_cuda=${ompi_cuda##*:}
printf 'compute_cap: %s\navx_vnni: %s\n' "$caps" "$vnni" >>"$run/context.txt"
say "CONTEXT: PASS (commit=$commit GPUs=$gpus cc=$caps threads=$threads avx_vnni=$vnni" \
  "ompi_cuda=${ompi_cuda:-unknown})"
phase_begin 2_python
if ((!smoke)); then
  # Isolate all side effects of the unchanged setup, build and environment scripts, outside
  # the output folder: /kaggle/working is limited to 20 GB and is archived, while the toolkit
  # and the three build trees take several GB. Removed by finish.
  scratch=$(mktemp -d "${TMPDIR:-/tmp}/sbmc_f20k.XXXXXX") ||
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
[[ -s data/raw/k2000/WK2000_1.rud ]] || stop 'missing K2000 (data/raw/k2000/WK2000_1.rud)'
[[ -s results/f11/e2/selected.csv && -s results/f11/e2/instances.csv ]] ||
  stop 'missing results/f11/e2 (parameters of SA)'

# Only accept the tile skip after positively identifying all visible GPUs as non-sm_89.
no_sm89() {
  awk '{gsub(/[[:space:]]/, ""); if ($0 !~ /^[0-9]+[.][0-9]+$/ || $0 == "8.9") bad=1}
       END {exit (bad || !NR)}' "$run/logs/1_compute_cap.log"
}

# The skips that a build may have: test_sync_from_zip and test_k2000 as in f16k.sh,
# test_sb_tile (CUDA Tile, sm_89 only) when no GPU is an sm_89, and test_sb_vnni when the CPU
# has no AVX-VNNI. All the skipped tests are listed in the line of the build.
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
  if grep -qx 'skipped test_sb_vnni' "$counts" && ((!vnni)); then
    bad=$(grep -vx 'skipped test_sb_vnni' <<<"$bad" || true)
    skipped=${skipped/test_sb_vnni/test_sb_vnni (no avx_vnni)}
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
  for base in t4-strict t4; do check_build "$base" "$inner/3_$base" 70; done
fi
sbin="build/$preset/apps/sbmc_run"
gpu_dir="build/$preset/tests/gpu"
[[ -x "$sbin" ]] || stop "missing $sbin (build the preset $preset first)"
toolkit=$(python3 -I -c 'import json
print(json.load(open("CMakeUserPresets.json"))["vendor"]["sbmc"]["toolkit-root"])' \
  2>"$run/logs/3_root.log") || stop 'missing toolkit root'

# 4. The new GPU tests, each alone. Exit 77 (skipped) is a failure here.
# parts_ok LINE [ZERO...]: every NAME=p/t of LINE has p == t, and t > 0 unless NAME is one of
# the ZERO parts, which must be 0/0; at least one part must be present.
parts_ok() {
  local line=$1
  shift
  awk -v zero=" $* " '{
    for (i = 1; i <= NF; i++) {
      if (split($i, kv, "=") != 2 || kv[2] !~ /^[0-9]+\/[0-9]+$/) continue
      split(kv[2], pt, "/"); n++
      isz = index(zero, " " kv[1] " ") > 0
      if (pt[1] != pt[2] || (isz ? pt[2] != 0 : pt[2] == 0)) bad = 1
    }
  } END { exit (bad || !n) }' <<<"$line"
}
# summary_line TEST TAG LOG: the summary line of a test; test_sa_gpu has one line per part and
# the line SA_GPU_SUMMARY is made from them.
summary_line() {
  case "$1" in
    test_sa_gpu)
      awk '/^SA_GPU_[A-Z]+: [0-9]+\/[0-9]+ PASS$/ {
        sub(/^SA_GPU_/, "", $1); sub(/:$/, "", $1); parts = parts " " $1 "=" $2 }
        END { if (parts != "") print "SA_GPU_SUMMARY:" parts }' "$3";;
    *) grep -m1 "^${2}_SUMMARY:" "$3";;
  esac
}
gpu_test() {
  local name=$1 tag=$2 zero=$3 log="$run/logs/GPU_$1.log" rc=0 line why=""
  local -a zeros=()
  read -ra zeros <<<"$zero"
  logged "GPU_$name.log" timeout --foreground -k 10 "$test_timeout" "$gpu_dir/$name" || rc=$?
  line=$(summary_line "$name" "$tag" "$log")
  if ((rc == 77)); then why='skipped (exit 77)'
  elif ((rc)); then why="exit $rc"
  elif ! grep -qx "${tag}_VERDICT: PASS" "$log"; then why="no ${tag}_VERDICT: PASS"
  elif [[ -z "$line" ]]; then why='no summary line'
  elif ((!smoke)) && [[ -n "${expect_line[$name]-}" ]]; then
    [[ "$line" == "${expect_line[$name]}" ]] || why="expected: ${expect_line[$name]}"
  elif [[ "$name" == test_sb_bmma ]]; then
    [[ "$line" =~ ^BMMA_SUMMARY:\ sass=[0-9]+\ configs=[1-9][0-9]*\ comparisons=[1-9][0-9]*$ ]] ||
      why='unexpected summary'
  else
    parts_ok "$line" "${zeros[@]}" || why='unexpected parts'
  fi
  if [[ -z "$why" && "$name" == test_sb_bmma ]]; then
    # Every configuration of the solver reports no local memory (SASS of the device, sm_75).
    if ((smoke)); then
      grep -q '^BMMA_RESOURCE .* local=0 ' "$log" || why='no BMMA_RESOURCE line with local=0'
    else
      [[ $(grep -c '^BMMA_RESOURCE .* local=0 sass=75 ' "$log") == 2 ]] ||
        why='expected two BMMA_RESOURCE lines with local=0 sass=75'
    fi
  fi
  if [[ -n "$why" ]]; then
    say "GPU_TEST_$name: FAIL ($why; ${line:-no summary}; logs/GPU_$name.log)"
    fail
    return 1
  fi
  say "GPU_TEST_$name: PASS ($line)"
  case "$name" in
    test_sb_wmma) say "GPU_TEST_INFO $name: $(grep -m1 '^INFO G3B_G2_COUNT:' "$log" | cut -c6-)";;
    test_sb_sparse) say "GPU_TEST_INFO $name: $(grep -m1 '^INFO G5_G2:' "$log" | cut -c6-)";;
  esac
}
# memcheck of the quick subset of G9 (one tile of every configuration).
sanitize_g9() {
  local exe="$toolkit/bin/compute-sanitizer" log="$run/logs/SANITIZER_G9.log" rc=0 reason
  if [[ ! -x "$exe" ]]; then
    say "SANITIZER_G9: SKIP (compute-sanitizer missing at $exe)"
    ((smoke)) || partial=1
    return
  fi
  logged SANITIZER_G9.log env SBMC_BMMA_QUICK=1 timeout --foreground -k 10 \
    "$sanitizer_timeout" "$exe" --tool memcheck --error-exitcode 1 "$gpu_dir/test_sb_bmma" ||
    rc=$?
  reason=$(grep -m1 -oE 'Failed to initialize WDDM debugger interface|Device not supported' \
    "$log")
  if grep -Eq 'ERROR SUMMARY: [1-9]' "$log"; then
    say 'SANITIZER_G9: FAIL (memcheck errors, logs/SANITIZER_G9.log)'; fail
  elif [[ -n "$reason" ]]; then
    say "SANITIZER_G9: SKIP ($reason, logs/SANITIZER_G9.log)"
    ((smoke)) || partial=1
  elif ((rc == 0)) && grep -qx 'BMMA_VERDICT: PASS' "$log" &&
    grep -Eq '^BMMA_SUMMARY: sass=[0-9]+ configs=[1-9][0-9]* comparisons=[1-9][0-9]*$' "$log" &&
    grep -q 'ERROR SUMMARY: 0 errors' "$log"; then
    say "SANITIZER_G9: PASS (memcheck, quick: $(grep -m1 '^BMMA_SUMMARY:' "$log"), 0 errors)"
  else
    say "SANITIZER_G9: FAIL (exit $rc, logs/SANITIZER_G9.log)"; fail
  fi
}
phase_begin 4_gpu_tests
if budget_ok GPU_TESTS; then
  passed=0
  for entry in "${gpu_tests[@]}"; do
    IFS='|' read -r t_name t_tag t_zero <<<"$entry"
    if [[ ! -x "$gpu_dir/$t_name" ]]; then
      say "GPU_TEST_$t_name: FAIL (missing $gpu_dir/$t_name)"; fail
    elif gpu_test "$t_name" "$t_tag" "$t_zero"; then passed=$((passed+1)); fi
  done
  if ((passed == ${#gpu_tests[@]})); then say "GPU_TESTS: PASS ($passed/$passed)"
  else say "GPU_TESTS: FAIL ($passed/${#gpu_tests[@]} passed)"; fail; fi
  if budget_ok SANITIZER_G9; then sanitize_g9; fi
fi

# 5. NCCL and the build with MPI and NCCL (the same as f16k.sh, with 78 tests).
phase_begin 5_nccl
build="build/$preset-mpi"
multi="$build/apps/sbmc_multi"
if ((!smoke)); then
  logged 5_setup.log scripts/setup_nccl_pypi.sh || stop 'NCCL setup failed'
  grep -q '^NCCL 2\.28\.9 at ' "$run/logs/5_setup.log" || stop 'expected NCCL 2.28.9'
fi
phase_begin 5_build
if ((!smoke)) || [[ ! -x "$multi" ]]; then
  logged 5_configure.log cmake --preset "$preset" -B "$build" -DSBMC_ENABLE_MPI=ON \
    -DSBMC_ENABLE_NCCL=ON || stop "BUILD_$preset-mpi: FAIL"
  logged 5_build.log cmake --build "$build" ||
    stop "BUILD_$preset-mpi: FAIL"
  if ((!smoke)); then
    logged 5_ctest.log ctest --test-dir "$build" --output-on-failure || hard=1
    check_build t4-mpi "$run/logs/5" 78
  fi
fi
logged 5_version.log "$multi" --version || stop "cannot read version"
grep -q 'nccl=2\.28\.9' "$run/logs/5_version.log" || stop 'expected sbmc_multi with NCCL 2.28.9'
say "NCCL: 2.28.9"

# sample LABEL DIR CMD...: one solver run for the comparisons. The log is logs/<DIR>_<LABEL>.log,
# the results and the replica file are DIR/LABEL.csv and DIR/LABEL_replicas.csv.
sample() {
  local label=$1 dir=$2
  shift 2
  rm -f -- "$dir/$label.csv" "$dir/${label}_replicas.csv"
  logged "${dir##*/}_$label.log" timeout --foreground -k 10 "$case_timeout" "$@" --target none \
    --notes "$notes" --out "$dir/$label.csv" --replica-out "$dir/${label}_replicas.csv"
}

# check_csv PREFIX VARIANT RANKS WIDTH COUNT [REFERENCE-PREFIX]: the schema of the results and
# of the replica files, the labels and the order of the rows and, with a reference, the equality
# of all the columns of the replicas but the timestamp and the variant.
check_csv() {
  "$py" -I -B - "$1" "$2" "$3" "$4" "$5" "${6:-}" "$PWD/python" <<'PY'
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

# 6. M3 on two GPUs. One process per GPU: the rank k runs on the device k, which the equality
# runs show (the lines "rank=k ... device=d" of sbmc_multi).
mpi=(mpiexec -n 2 --oversubscribe)
m2="$build/tests/multi/test_m2"
m3_summary_m2='M2_SUMMARY: H=8/8 T9=30/30 PROD=1/1 ERR=3/3 PANEL=6/6'
m3_summary_m3='M3_SUMMARY: DEVICE=40/40 HOST=40/40'
m3_two_gpus() {
  local backend ok=1 label line_m2 line_m3 log transport rc
  local -a env_args
  for backend in mpi nccl; do
    label="M3_TWO_GPUS_${backend^^}"
    env_args=()
    if [[ "$backend" == nccl ]]; then env_args=(env NCCL_DEBUG=INFO); fi
    log="$run/logs/$label.log"
    if logged "$label.log" timeout --foreground -k 10 "$test_timeout" "${env_args[@]}" \
      "${mpi[@]}" "$m2" --exchange "$backend"; then rc=0; else rc=1; fi
    line_m2=$(grep -m1 '^M2_SUMMARY:' "$log")
    line_m3=$(grep -m1 '^M3_SUMMARY:' "$log")
    if ((rc == 0)) && grep -qx 'M2_VERDICT: PASS' "$log" && grep -qx 'M3_VERDICT: PASS' "$log" &&
      [[ "$line_m2" == "$m3_summary_m2" && "$line_m3" == "$m3_summary_m3" ]]; then
      say "$label: PASS ($line_m2; $line_m3)"
    else
      say "$label: FAIL (exit=$rc; ${line_m2:-no M2 line}; ${line_m3:-no M3 line}; logs/$label.log)"
      ok=0
    fi
    if [[ "$backend" == nccl ]]; then
      transport=$(grep -oE 'via (P2P|SHM|NET)' "$log" | sed 's/^via //' | sort -u |
        paste -sd ',' -)
      say "NCCL_TRANSPORT: ${transport:-unknown}"
    fi
  done
  if ((ok)); then say 'M3_TWO_GPUS: PASS (MPI and NCCL)'
  else say 'M3_TWO_GPUS: FAIL'; fail; fi
}

# ranks_on_devices LOG: the reports of sbmc_multi show rank 0 on device 0 and rank 1 on device 1.
ranks_on_devices() {
  local pairs
  pairs=$(grep -oE ' rank=[0-9]+ size=[0-9]+ local_rank=[0-9]+ device=[0-9]+' "$1" |
    sort -u | paste -sd ',' -)
  [[ "$pairs" == ' rank=0 size=2 local_rank=0 device=0, rank=1 size=2 local_rank=1 device=1' ]]
}

# equal_case LABEL DT OPTIONS...: G2 on one GPU, and on two GPUs M2 and M3 (c1, c2, c4, with and
# without the sign bits) with MPI and with NCCL; 8 replicas, 3 repetitions, all equal to G2.
equal_case() {
  local label=$1 dt=$2 backend c suffix name base ref detail dir="$run/m3"
  shift 2
  local -a opts=(--replicas 8 --steps 50 --dt "$dt" --warmup 1 --reps 3 "$@") cmd flags
  local -a common=(--algo dsb --variant g2 --seed 7 "${opts[@]}")
  name="${label}_g2"
  if ! sample "$name" "$dir" "$sbin" --no-telemetry "${common[@]}"; then
    say "EQUAL_M3_$label: FAIL (see logs/m3_$name.log)"
    return 1
  fi
  if ! detail=$(check_csv "$dir/$name" g2 1 8 3); then
    say "EQUAL_M3_$label: FAIL ($name: $detail)"
    return 1
  fi
  for backend in mpi nccl; do
    cmd=("${mpi[@]}" "$multi" --exchange "$backend")
    base="${label}_${backend}_np2_m2"
    if ! sample "$base" "$dir" "${cmd[@]}" "${common[@]}" --mode m2; then
      say "EQUAL_M3_$label: FAIL (see logs/m3_$base.log)"
      return 1
    fi
    if ! ranks_on_devices "$run/logs/m3_$base.log"; then
      say "EQUAL_M3_$label: FAIL ($base: the ranks are not on the devices 0 and 1)"
      return 1
    fi
    if ! detail=$(check_csv "$dir/$base" "m2-$backend" 2 8 3 "$dir/${label}_g2"); then
      say "EQUAL_M3_$label: FAIL ($base: $detail)"
      return 1
    fi
    for c in 1 2 4; do
      for suffix in "" -bits; do
        name="${label}_${backend}_np2_c$c$suffix"
        flags=()
        [[ -n "$suffix" ]] && flags+=(--sign-bits)
        if ! sample "$name" "$dir" "${cmd[@]}" "${common[@]}" --mode m3 --replica-blocks "$c" \
          "${flags[@]}"; then
          say "EQUAL_M3_$label: FAIL (see logs/m3_$name.log)"
          return 1
        fi
        ref="$dir/${label}_g2"
        if [[ "$c$suffix" == 1 ]]; then
          ref="$dir/$base"  # M2 already matched G2 for this backend.
        fi
        if ! detail=$(check_csv "$dir/$name" "m3-$backend-c$c$suffix" 2 8 3 "$ref"); then
          say "EQUAL_M3_$label: FAIL ($name: $detail)"
          return 1
        fi
      done
    done
  done
  say "EQUAL_M3_$label: PASS (8 replicas x 3 reps, two GPUs: M2 x2 and M3 x12 vs G2, M3 c1 vs M2)"
}

# memcheck of M3 on two GPUs: MPI, two blocks, sign bits, a small instance.
sanitizer_m3() {
  local exe="$toolkit/bin/compute-sanitizer" log="$run/logs/SANITIZER_M3.log" rc=0 reason
  if [[ ! -x "$exe" ]]; then
    say "SANITIZER_M3: SKIP (compute-sanitizer missing at $exe)"
    partial=1
    return
  fi
  logged SANITIZER_M3.log timeout --foreground -k 10 "$sanitizer_timeout" "${mpi[@]}" "$exe" \
    --tool memcheck --error-exitcode 1 --report-api-errors no "$multi" --mode m3 --exchange mpi \
    --replica-blocks 2 --sign-bits --algo dsb --variant g2 --dense 1000 --instance-seed 1 \
    --replicas 8 --steps 5 --dt 1.25 --target none --notes "$notes" || rc=$?
  reason=$(grep -m1 -oE 'Failed to initialize WDDM debugger interface|Device not supported' \
    "$log")
  if grep -Eq 'ERROR SUMMARY: [1-9]' "$log"; then
    say 'SANITIZER_M3: FAIL (memcheck errors, logs/SANITIZER_M3.log)'; fail
  elif [[ -n "$reason" ]]; then
    say "SANITIZER_M3: SKIP ($reason, logs/SANITIZER_M3.log)"; partial=1
  elif ((rc == 0)) && grep -q '^rep 0:' "$log" &&
    [[ $(grep -c 'ERROR SUMMARY: 0 errors' "$log") == 2 ]]; then
    say 'SANITIZER_M3: PASS (MPI, two GPUs, c2, bits, 0 errors in both processes)'
  else
    say "SANITIZER_M3: FAIL (exit $rc, logs/SANITIZER_M3.log)"; fail
  fi
}

phase_begin 6_m3
if ((smoke)); then
  say 'M3_TWO_GPUS: SKIP (smoke)'
  say 'EQUAL_M3: SKIP (smoke)'
  say 'SANITIZER_M3: SKIP (smoke)'
else
  if budget_ok M3_TWO_GPUS; then m3_two_gpus; fi
  if budget_ok EQUAL_M3; then
    equal=PASS
    equal_case dense3000 1.25 --dense 3000 --instance-seed 1 || equal=FAIL
    equal_case G22 0.5 --instance data/gset/G22 || equal=FAIL
    say "EQUAL_M3: $equal"
    [[ "$equal" == PASS ]] || fail
  fi
  if budget_ok SANITIZER_M3; then sanitizer_m3; fi
fi

# 7. Equality on T4 (the build of the preset t4; the laptop build in the smoke test).
# same_replicas REF FILE: EQUAL or DIFFERENT (with the counts) on stdout and status 0 or 1, or
# status 2 and the reason when a file is unreadable or has another layout. Compares every column
# of the replica files but the timestamp and the variant.
same_replicas() {
  "$py" -I -B - "$1" "$2" <<'PY'
import csv
import sys


def rows(path):
    with open(path, newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source, strict=True)
        return reader.fieldnames, list(reader)


try:
    (head_a, a), (head_b, b) = rows(sys.argv[1]), rows(sys.argv[2])
    if head_a != head_b or not a or len(a) != len(b):
        raise ValueError("different header or number of rows")
    bad = [i for i, (x, y) in enumerate(zip(a, b))
           if any(x[k] != y[k] for k in head_a if k not in ("timestamp", "variant"))]
except (OSError, ValueError, csv.Error) as exc:
    print(f"unreadable: {exc}")
    sys.exit(2)
if bad:
    print(f"DIFFERENT rows={len(a)} differing={len(bad)} first={bad[0]}")
    sys.exit(1)
print(f"EQUAL rows={len(a)}")
PY
}
# eq_instance NAME R M CASE...: the dSB runs of one instance (the first CASE is the reference).
# The equalities that sbmc_g9.py can compare (G2, G4, G9, G7 as G2 with a graph) and that are
# not INFO go to its eq command; the others are compared by same_replicas, as INFO or as a
# part of the verdict according to eq_info.
eq_instance() {
  local name=$1 size=$2 steps=$3 entry label ref="" detail rc ok=1 status
  local dir="$run/eq" log="$run/logs/eq_${1}_compare.log"
  local -a instance tool=() others=() base opts
  shift 3
  case "$name" in
    K2000) instance=(--instance data/raw/k2000/WK2000_1.rud);;
    *) instance=(--instance "data/gset/$name");;
  esac
  base=("${instance[@]}" --name "$name" --algo dsb --replicas "$size" --steps "$steps"
    --dt auto --seed 1 --warmup 0 --reps 1)
  for entry in "$@"; do
    label=${entry%%|*}
    read -ra opts <<<"${entry#*|}"
    if ! sample "${name}_$label" "$dir" "$sbin" --no-telemetry "${base[@]}" "${opts[@]}"; then
      say "EQ_T4_$name: FAIL (run $label failed, logs/eq_${name}_$label.log)"
      return 1
    fi
    if [[ -z "$ref" ]]; then
      ref="$dir/${name}_${label}_replicas.csv"; tool+=("$ref"); continue
    fi
    if in_list "$label" "${eq_info[@]}"; then others+=("$label")
    else
      case "$label" in
        g2|g4|g7|g9|g9_*) tool+=("$dir/${name}_${label}_replicas.csv");;
        *) others+=("$label");;
      esac
    fi
  done
  if ((${#tool[@]} >= 2)); then
    if "$py" -I -B python/sbmc_g9.py eq --files "${tool[@]}" >"$log" 2>&1 &&
      grep -Fxq "EQ $name files=${#tool[@]} rows=$size mismatches=0 PASS" "$log"; then
      say "EQ_T4_$name: PASS (files=${#tool[@]} rows=$size mismatches=0 against the first file)"
    else
      say "EQ_T4_$name: FAIL ($(head -n 1 "$log"), logs/eq_${name}_compare.log)"
      ok=0
    fi
  else
    say "EQ_T4_$name: PASS (runs finished; every comparison is INFO)"
  fi
  for label in "${others[@]}"; do
    rc=0
    detail=$(same_replicas "$ref" "$dir/${name}_${label}_replicas.csv") || rc=$?
    if in_list "$label" "${eq_info[@]}"; then
      say "EQ_T4_INFO $name ${label}_vs_g2: $detail"
    elif ((rc == 0)); then
      say "EQ_T4_$name: PASS ($label equal to g2: $detail)"
    else
      say "EQ_T4_$name: FAIL ($label against g2: $detail)"
      ok=0
    fi
  done
  status=$((1 - ok))
  return "$status"
}
# SA on G22 with the parameters of F20-R1 (tuning on G23: a, b and sweeps of results/f11/e2,
# beta0 = a / h and beta1 = b / w), C2 and G8 on the same replicas.
sa_params() {
  "$py" -I -B - results/f11/e2 <<'PY'
import csv
import sys
from pathlib import Path

root = Path(sys.argv[1])


def one(name, **filters):
    with (root / name).open(encoding="utf-8", newline="") as source:
        rows = [r for r in csv.DictReader(source) if all(r[k] == v for k, v in filters.items())]
    if len(rows) != 1:
        raise ValueError(f"{name}: {len(rows)} rows for {filters}")
    return rows[0]


try:
    selected = one("selected.csv", method="sa", tuning_instance="G23", evaluation_instance="G22")
    scale = one("instances.csv", instance="G23")
    a, b = float(selected["a"]), float(selected["b"])
    h, w = float(scale["h"]), float(scale["w"])
    print(selected["steps"], repr(a / h), repr(b / w))
except (OSError, ValueError, KeyError) as exc:
    print(exc, file=sys.stderr)
    sys.exit(1)
PY
}
eq_sa() {
  local sweeps beta0 beta1 a="$run/eq/sa_c2" b="$run/eq/sa_g8" size=1024
  local log="$run/logs/eq_sa_compare.log"
  local -a common
  mkdir -p "$a" "$b"
  if ! read -r sweeps beta0 beta1 < <(sa_params 2>"$run/logs/eq_sa_params.log"); then
    say 'EQ_T4_SA: FAIL (parameters, logs/eq_sa_params.log)'
    return 1
  fi
  common=(--instance data/gset/G22 --name G22 --algo sa --replicas "$size" --sweeps "$sweeps"
    --beta0 "$beta0" --beta1 "$beta1" --seed 1 --warmup 0 --reps 1)
  if ! sample G22 "$a" "$sbin" "${common[@]}" --variant c2 --threads "$threads" ||
    ! sample G22 "$b" "$sbin" --no-telemetry "${common[@]}" --variant g8; then
    say 'EQ_T4_SA: FAIL (a run failed, logs/sa_c2_G22.log, logs/sa_g8_G22.log)'
    return 1
  fi
  if "$py" -I -B python/sbmc_g8.py eq --a "$a" --b "$b" >"$log" 2>&1 &&
    grep -Fxq "EQ G22 sa_c2 sa_g8 rows=$size mismatches=0 PASS" "$log"; then
    say "EQ_T4_SA: PASS (G22 c2 vs g8, R=$size sweeps=$sweeps beta0=$beta0 beta1=$beta1," \
      "mismatches=0)"
  else
    say "EQ_T4_SA: FAIL ($(head -n 1 "$log"), logs/eq_sa_compare.log)"
    return 1
  fi
}
eq_t4() {
  local ok=1
  eq_instance K2000 1024 200 "${k2000_cases[@]}" || ok=0
  eq_instance G22 1001 200 "${g22_cases[@]}" || ok=0
  eq_sa || ok=0
  if ((ok)); then say 'EQ_T4: PASS'; else say 'EQ_T4: FAIL'; fail; fi
}
phase_begin 7_eq
if budget_ok EQ_T4; then eq_t4; fi

# 8. Timing, INFO only: one warm-up and one measured run of every configuration.
# run_info FILE: t_run_ms, steps and t_comm_ms (or -) of the only row of a results file.
run_info() {
  "$py" -I -B - "$1" <<'PY'
import csv
import sys

with open(sys.argv[1], newline="", encoding="utf-8") as source:
    rows = list(csv.DictReader(source))
if len(rows) != 1:
    sys.exit(1)
row = rows[0]
print(row["t_run_ms"], row["steps"], row.get("t_comm_ms") or "-")
PY
}
# timed LABEL DESCRIPTION CMD...
timed() {
  local label=$1 text=$2 dir="$run/timing" info t steps comm
  shift 2
  rm -f -- "$dir/$label.csv"
  if logged "timing_$label.log" timeout --foreground -k 10 "$case_timeout" "$@" --warmup 1 \
    --reps 1 --target none --notes "$notes" --out "$dir/$label.csv" &&
    info=$(run_info "$dir/$label.csv"); then
    read -r t steps comm <<<"$info"
    say "SMOKE_TIMING: INFO $label ms_per_step=$(awk -v t="$t" -v s="$steps" \
      'BEGIN {printf "%.4f", t / s}') ($text; t_run_ms=$t steps=$steps comm_ms=$comm)"
  else
    say "SMOKE_TIMING: INFO $label unavailable ($text; logs/timing_$label.log)"
  fi
}
timing() {
  local entry label backend variant
  local -a opts dense=(--dense 10000 --instance-seed 1 --name dense10000 --algo dsb
    --replicas 1024 --steps 50 --dt 1.25)
  local -a g22=(--instance data/gset/G22 --name G22 --replicas 1024 --steps 200 --dt auto)
  local sweeps beta0 beta1
  say 'SMOKE_TIMING: INFO one run after one warm-up each, target none, no conclusions'
  if budget_info SMOKE_TIMING_DENSE; then
    for entry in 'g2|--variant g2' 'g3b|--variant g3b' 'g4|--variant g4 --bit-encoding 1' \
      'g9|--variant g9 --bmma-config auto'; do
      label=${entry%%|*}
      read -ra opts <<<"${entry#*|}"
      timed "dense10000_$label" 'dense 10000 R=1024 M=50' "$sbin" --no-telemetry "${dense[@]}" \
        "${opts[@]}"
    done
  fi
  if budget_info SMOKE_TIMING_G22; then
    timed G22_g5 'G22 R=1024 M=200' "$sbin" --no-telemetry --algo dsb "${g22[@]}" --variant g5
    for variant in g6-fp16 g6-fp32; do
      timed "G22_$variant" 'G22 bsb R=1024 M=200' "$sbin" --no-telemetry --algo bsb "${g22[@]}" \
        --variant "$variant"
    done
    if read -r sweeps beta0 beta1 < <(sa_params 2>>"$run/logs/eq_sa_params.log"); then
      for variant in c2 g8; do
        opts=()
        if [[ "$variant" == c2 ]]; then opts=(--threads "$threads"); else opts=(--no-telemetry); fi
        timed "G22_sa_$variant" "G22 sa R=1024 sweeps=$sweeps" "$sbin" "${opts[@]}" \
          --instance data/gset/G22 --name G22 --algo sa --replicas 1024 --sweeps "$sweeps" \
          --beta0 "$beta0" --beta1 "$beta1" --seed 1 --variant "$variant"
      done
    else
      say 'SMOKE_TIMING: INFO G22_sa unavailable (parameters)'
    fi
  fi
  if ((smoke)); then
    say 'SMOKE_TIMING: INFO m2 and m3-c4-bits on two GPUs SKIP (smoke)'
  elif budget_info SMOKE_TIMING_PAIR; then
    for backend in mpi nccl; do
      for variant in m2 m3; do
        opts=(--mode "$variant")
        [[ "$variant" == m3 ]] && opts+=(--replica-blocks 4 --sign-bits)
        timed "dense32000_${variant}_$backend" "-n 2 $backend dense 32000 R=2048 M=20" \
          "${mpi[@]}" "$multi" --exchange "$backend" "${opts[@]}" --dense 32000 \
          --instance-seed 1 --algo dsb --variant g2 --dt 1.25 --replicas 2048 --steps 20
      done
    done
  fi
}
phase_begin 8_timing
timing
finish
