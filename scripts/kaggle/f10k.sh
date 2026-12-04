#!/usr/bin/env bash
# Phase 10, part 3: one Kaggle session (GPU T4 x2, Internet on). Publish fase-10 first.
# Paste this notebook cell (adjust NOTES to describe the actual session):
#   %%bash
#   set -euo pipefail
#   REF=fase-10
#   mkdir -p /tmp/sbmc && cd /tmp/sbmc && rm -rf sb-maxcut
#   git clone -q https://github.com/simonews/sb-maxcut && cd sb-maxcut
#   git checkout -q "$REF"
#   scripts/kaggle/f10k.sh --ref "$REF" --notes "Kaggle GPU T4 x2; device 0 for measurements"
# Download sbmc_f10k_*.tar.gz (includes the archive of kaggle_run.sh) from /kaggle/working.
# On the laptop: mkdir -p results/f10/kaggle; tar -xzf ARCHIVE -C results/f10/kaggle.
# Exit 0: PASS; 1: FAIL, STOP or PARTIAL (not all steps passed); 2: usage; 130: interrupted.
# Budget is checked at the boundaries of steps 5, 6 and 7, not a hard timeout.
# Raw command output goes to live logs, not the terminal, until the final secret scan.
# Kaggle exports a notebook-only backend unavailable in the project venv.
unset MPLBACKEND
set -uo pipefail

usage() {
  echo 'Usage: scripts/kaggle/f10k.sh --ref LABEL --notes "NOTES" [--budget-min 110] [--out DIR]'
}
usage_error() { usage >&2; exit 2; }
ref= notes= out= budget=110
while (($#)); do
  case "$1" in
    --ref|--notes|--out|--budget-min)
      (($# >= 2)) && [[ -n "$2" ]] || usage_error
      case "$1" in
        --ref) ref=$2;; --notes) notes=$2;; --out) out=$2;; --budget-min) budget=$2;;
      esac
      shift 2;;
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
name="sbmc_f10k_${label}_$(date -u +%Y%m%d-%H%M%S)"
run="$out/$name"
archive="$run.tar.gz"
mkdir -- "$run" && mkdir -- "$run/logs" || exit 1
summary="$run/summary.txt"
: >"$summary" || exit 1
SECONDS=0
hard=0 partial=0 active= interrupted=0 phase= phase_start=0
inner=
env_before=()
py=${F10K_PY:-.venv/bin/python}
app=${F10K_RUN:-build/t4/apps/sbmc_run}
bench=${F10K_BENCH:-build/t4/apps/sbmc_bench}
# Test-only overrides are unnecessary in a real notebook.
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
  hits=$(mktemp "$out/.f10k-scan.XXXXXX") || { scan_errors=1; return; }
  while IFS= read -r var; do
    case "${var^^}" in *TOKEN*|*SECRET*|*KEY*|*PASSWORD*) ;; *) continue;; esac
    value=${!var-}
    ((${#value} >= 8)) || continue
    if ! printf '%s\n' "$value" | awk 'length($0)>=8 {found=1} END {exit !found}'; then
      continue
    fi
    scan_count=$((scan_count+1))
    rc=0
    grep -rlZF -f <(printf '%s\n' "$value" | awk 'length($0)>=8') -- "$run" >"$hits" || rc=$?
    if ((rc == 0)); then
      scan_found=$((scan_found+1))
      while IFS= read -r -d '' file; do
        rm -f -- "$file" || scan_errors=$((scan_errors+1))
      done <"$hits"
    elif ((rc != 1)); then scan_errors=$((scan_errors+1)); fi
  done < <(compgen -e)
  rm -f -- "$hits"
}
cleanup_env_report() {
  local report rel base previous
  [[ -n "$inner" && -f "$inner/5_env_report.log" ]] || return 0
  report=$(tail -n1 "$inner/5_env_report.log")
  [[ "$report" == "$repo/results/env/"env_*.txt ]] || return 0
  base=${report##*/}; rel="results/env/$base"
  [[ "$report" == "$repo/$rel" && -f "$report" && ! -L "$report" &&
     ! -L "$repo/results/env" ]] || return 0
  for previous in "${env_before[@]}"; do
    [[ "$report" != "$previous" ]] || return 0
  done
  if git ls-files --error-unmatch -- "$rel" >/dev/null 2>&1; then return 0; fi
  # kaggle_run normally already copied it into its output folder.
  if [[ ! -f "$inner/$base" ]]; then cp -- "$report" "$inner/$base" || return 1; fi
  cmp -s -- "$report" "$inner/$base" || return 1
  rm -- "$report"
}
finish() {
  local verdict=PASS rc=0
  trap '' INT TERM
  if ((interrupted)); then say 'INTERRUPTED: logs retained where possible'; hard=1; fi
  phase_begin 8_finalize
  cleanup_env_report || { say 'ENV_REPORT_CLEANUP: FAIL'; hard=1; }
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
  elif ((partial)); then verdict=PARTIAL; rc=1; fi
  phase_end
  say "F10K_ELAPSED: ${SECONDS} s"
  say "F10K_VERDICT: $verdict"
  if ((scan_found == 0 && scan_errors == 0)); then
    if ! tar -czf "$archive" -C "$out" "$name"; then
      rm -f -- "$archive"
      sed -i '$d' "$summary"
      say 'ARCHIVE: FAIL'
      say 'F10K_VERDICT: FAIL'
      rc=1
    fi
  fi
  cat -- "$summary"
  if ((interrupted)); then exit 130; fi
  exit "$rc"
}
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
say "# F10K ref=$label NOTES: $notes"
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
logged 1_gpu.log nvidia-smi --query-gpu=index,name,driver_version,memory.total,clocks.max.sm,clocks.max.memory \
  --format=csv,noheader || stop 'nvidia-smi failed'
[[ -s "$run/logs/1_gpu.log" ]] || stop 'no GPU information'
say "GPU: $(paste -sd ';' "$run/logs/1_gpu.log")"
say "CONTEXT: PASS (commit=$commit branch=$branch nproc=$threads)"

# 2. Python and data. A sitecustomize diagnostic is recorded, not treated as an import failure.
phase_begin 2_setup
logged 2_python_setup.log scripts/setup_python.sh || stop 'Python setup failed'
logged 2_fetch_data.log scripts/fetch_data.sh --k2000 || stop 'K2000 fetch failed'
probe_rc=0
"$py" -I -c 'import numpy, matplotlib' >"$run/logs/2_python_stdout.log" \
  2>"$run/logs/2_python_stderr.log" || probe_rc=$?
if [[ -s "$run/logs/2_python_stderr.log" ]]; then
  say "PYTHON_STDERR: $(head -n 1 "$run/logs/2_python_stderr.log")"
else say 'PYTHON_STDERR: CLEAN'; fi
((probe_rc == 0)) || stop 'Python import failed'

# 3. Reuse the established toolkit/build/test driver. Its exit 1 can be due to G2 support.
phase_begin 3_build
shopt -s nullglob
env_before=("$repo"/results/env/env_*.txt)
shopt -u nullglob
kaggle_rc=0
logged 3_kaggle_run.log scripts/kaggle_run.sh --ref "$ref" --out "$run" || kaggle_rc=$?
shopt -s nullglob
nested=("$run"/sbmc_*/)
shopt -u nullglob
((${#nested[@]} == 1)) || stop 'expected exactly one nested kaggle_run folder'
inner=${nested[0]%/}
# Refuse to continue if the inner driver has already found a leak.
if grep -q '^secret_scan: FOUND' "$inner/summary.txt" 2>/dev/null; then
  stop 'nested secret scan failed'
fi

ctest_results() {
  awk '/^ *[0-9]+\/[0-9]+ +Test +#[0-9]+: / {
    sub(/^ *[0-9]+\/[0-9]+ +Test +#[0-9]+: +/, ""); name=$1;
    if ($0 ~ /\*\*\*Skipped/) print "skipped", name;
    else if ($0 ~ /\*\*\*/ || $0 !~ /Passed/) print "failed", name;
    else print "passed", name;
  }' "$1"
}
declare -A build_bad test_unsupported
for preset in t4-strict t4; do
  ctest_log="$inner/3_${preset}_ctest.log"
  counts_file="$run/logs/3_${preset}_counts.txt"
  : >"$counts_file"
  if [[ -f "$ctest_log" ]]; then ctest_results "$ctest_log" >"$counts_file"; fi
  total=$(wc -l <"$counts_file")
  passed=$(grep -c '^passed ' "$counts_file" || true)
  failed=$(grep -c '^failed ' "$counts_file" || true)
  skipped=$(grep -c '^skipped ' "$counts_file" || true)
  bad_names=$(awk '$1=="failed" {print $2}' "$counts_file" | paste -sd ',' -)
  skip_names=$(awk '$1=="skipped" {print $2}' "$counts_file" | paste -sd ',' -)
  warnings=-1
  if [[ -f "$inner/3_${preset}_build.log" && -f "$inner/3_${preset}_configure.log" ]]; then
    warnings=$(cat "$inner/3_${preset}_build.log" "$inner/3_${preset}_configure.log" |
      grep -ci warning || true)
  fi
  verdict=FAIL; build_bad[$preset]=0
  if ((total == 46 && warnings == 0 && failed == 0 && passed+skipped == total)) &&
    [[ "$skipped" == 0 || ( "$skipped" == 1 && "$skip_names" == test_sync_from_zip ) ]]; then
    verdict=PASS
  else
    build_bad[$preset]=1
  fi
  say "BUILD_$preset: $verdict (total=$total passed=$passed failed=$failed skipped=$skipped warnings=$warnings; failed_names=${bad_names:-none}; skipped_names=${skip_names:-none})"
done

# 4. Independent GPU tests and diagnostic classification. Only failures confined to the G2
# product, with the corresponding T3 evidence, can explain a nonzero nested ctest result.
phase_begin 4_gpu_tests
for preset in t4-strict t4; do
  binary="build/$preset/tests/gpu/test_sb_gpu"
  if [[ "$preset" == t4-strict ]]; then binary=${F10K_TEST_STRICT:-$binary};
  else binary=${F10K_TEST:-$binary}; fi
  log="4_${preset}_gpu.log"; status=0
  logged "$log" "$binary" || status=$?
  test_unsupported[$preset]=0
  line=$(grep -m1 '^SB_GPU_SUMMARY:' "$run/logs/$log" || true)
  # The parser checks the counts, the verdict and the individual T3/candidate lines. It also
  # separates G1/H failures from a T3 G2 failure and its subsequent G2-only consequences.
  result=$("$py" -I - "$run/logs/$log" "$preset" "$status" \
    2>"$run/logs/4_${preset}_parse.log" <<'PY'
import re
import sys
from pathlib import Path
lines = Path(sys.argv[1]).read_text(errors='replace').splitlines()
strict = sys.argv[2] == 't4-strict'
status = int(sys.argv[3])
summary = [s for s in lines if s.startswith('SB_GPU_SUMMARY: ')]
parts = ('H', 'T3', 'T7', 'INV')
keys = (*parts, *(f'{v}_{p}' for v in ('G1', 'G2') for p in parts))
counts = {k: (int(a), int(b)) for k, a, b in re.findall(r'(\w+)=(\d+)/(\d+)',
                                                       summary[0] if summary else '')}
t3 = [s for s in lines if s.startswith('T3 G2 ')]
bad_t3 = [s for s in t3 if ': FAIL' in s]
info = [s for s in lines if re.fullmatch(r'INFO G2 .+ R=\d+ candidates=[1-8]', s)]
eq = [s for s in lines if re.fullmatch(r'INFO G1_G2_.+: (EQUAL|DIFFERENT)', s)]
valid = len(summary) == 1 and set(counts) == set(keys)
if valid:
    valid = all(a <= b for a, b in counts.values()) and all(
        counts[p] == tuple(sum(counts[f'{v}_{p}'][i] for v in ('G1', 'G2')) for i in (0, 1))
        for p in parts)
def passed(k):
    a, b = counts.get(k, (0, 0))
    if k.endswith('T7') and not strict:
        return a == b == 0
    return a == b and b > 0
base_ok = valid and all(passed('G1_' + p) for p in parts) and passed('G2_H')
t3_ok = (passed('G2_T3') and len(info) == 12 and len(t3) == counts.get('G2_T3', (0, 0))[1]
         and all(': PASS' in s for s in t3))
# A missing or malformed test report is not evidence that G2 is unsupported.
unsupported = base_ok and bool(bad_t3) and counts.get('G2_T3', (0, 0))[0] < counts.get('G2_T3', (0, 0))[1]
all_ok = (base_ok and t3_ok and all(passed(k) for k in keys) and status == 0
          and 'SB_GPU_VERDICT: PASS' in lines and (strict or len(eq) == 12))
# Any G2 failures outside T3 must be attributable to the unsupported product, not to an
# independent assertion. The actual solver errors retain the cuBLASLt status string.
other_bad = [s for s in lines if re.match(r'(T7|INV) G2 ', s) and ': FAIL' in s]
related = all('CUBLAS_STATUS_NOT_SUPPORTED' in s for s in other_bad)
partial = unsupported and related and status == 1 and 'SB_GPU_VERDICT: FAIL' in lines
print('PASS' if all_ok else 'UNSUPPORTED' if partial else 'FAIL')
print('SUPPORTED' if t3_ok else 'UNSUPPORTED' if bad_t3 else 'UNKNOWN')
print(f'candidate_shapes={len(info)}/12 candidates={",".join(s.rsplit("=", 1)[1] for s in info) or "none"}; '
      f'G1_G2_EQUAL={sum(s.endswith(": EQUAL") for s in eq)}/{len(eq)}')
print(bad_t3[0] if bad_t3 else '')
PY
  ) || result=$'FAIL\nUNKNOWN\nparser failed\n'
  mapfile -t details <<<"$result"
  verdict=${details[0]:-FAIL}; support=${details[1]:-UNKNOWN}
  say "TEST_SB_GPU_$preset: $verdict (exit=$status ${line#SB_GPU_SUMMARY: }; ${details[2]:-no info})"
  [[ "$verdict" != UNSUPPORTED ]] || test_unsupported[$preset]=1
  if [[ "$support" == UNSUPPORTED ]]; then
    if [[ ${g2_missing:-0} == 0 ]]; then g2_reason=${details[3]:-T3 G2 failed}; fi
    g2_missing=1
  elif [[ "$support" != SUPPORTED ]]; then g2_unknown=1; fi
  if [[ "$verdict" == FAIL ]]; then fail; fi
done
if [[ ${g2_missing:-0} == 1 ]]; then
  say "G2_T4: UNSUPPORTED ($g2_reason)"; partial=1; g2=0
elif [[ ${g2_unknown:-0} == 1 ]]; then
  say 'G2_T4: UNKNOWN (incomplete T3 evidence)'; fail; g2=0
else say 'G2_T4: SUPPORTED'; g2=1; fi

# Evaluate nested build failures after the independent GPU tests. A ctest failure is still
# printed as FAIL above. Only the two known G2-dependent tests can be explained by NOT_SUPPORTED.
for preset in t4-strict t4; do
  if ((build_bad[$preset])); then
    counts_file="$run/logs/3_${preset}_counts.txt"
    if [[ ${test_unsupported[$preset]} == 1 && $(wc -l <"$counts_file") == 46 ]] &&
      [[ -f "$inner/3_${preset}_build.log" && -f "$inner/3_${preset}_configure.log" ]] &&
      ! grep -qi warning "$inner/3_${preset}_build.log" "$inner/3_${preset}_configure.log"; then
      # Each failed test needs its own diagnostic (CTest outputOnFailure is enabled).
      if ! "$py" -I - "$counts_file" "$inner/3_${preset}_ctest.log" \
        >"$run/logs/4_${preset}_ctest_reason.log" 2>&1 <<'PY'
import re
import sys
from pathlib import Path
rows = [s.split() for s in Path(sys.argv[1]).read_text().splitlines()]
text = Path(sys.argv[2]).read_text(errors='replace')
failed = [n for s, n in rows if s == 'failed']
skip = [n for s, n in rows if s == 'skipped']
if not failed or skip not in ([], ['test_sync_from_zip']):
    sys.exit(1)
for name in failed:
    if name not in ('test_sb_gpu', 'test_sbmc_run_gpu'):
        sys.exit(1)
    match = re.search(r'^\s*\d+/\d+\s+Test\s+#\d+:\s+' + re.escape(name)
                      + r'\s+.*?\n(.*?)(?=^\s*(?:Start\s+\d+:|\d+/\d+\s+Test)|\Z)',
                      text, re.M | re.S)
    if not match:
        sys.exit(1)
    diagnostic = match.group(1)
    if name == 'test_sb_gpu':
        if not re.search(r'^T3 G2 .+: FAIL', diagnostic, re.M) and (
                'CUBLAS_STATUS_NOT_SUPPORTED' not in diagnostic):
            sys.exit(1)
    elif 'CUBLAS_STATUS_NOT_SUPPORTED' not in diagnostic:
        sys.exit(1)
PY
      then fail; fi
    else fail; fi
  fi
done
if [[ ! -s "$inner.tar.gz" ]]; then
  say 'KAGGLE_RUN_ARCHIVE: FAIL (nested archive missing)'; fail
fi
if ((kaggle_rc != 0)); then
  # Do not mask failures of setup, configure/build, smoke, env_report or secret scan.
  reason=$(sed -n 's/^failed: //p' "$inner/summary.txt" 2>/dev/null || true)
  if ((kaggle_rc != 1 || g2 != 0)) ||
    [[ "$reason" != 't4-strict ctest' && "$reason" != 't4 ctest' &&
       "$reason" != 't4-strict ctest, t4 ctest' ]]; then fail; fi
fi
[[ -x "$app" && -x "$bench" ]] || stop 'T4 executables missing'

# 5. The three measurement campaigns, exactly as F10-R2 apart from the CPU thread count.
phase_begin 5_measure
measure_failures=0
measure() {
  local tag=$1 instance=$2 r=$3 variant=$4 k=$5 file=$6 log rc=0
  shift 6
  local extra=()
  [[ "$variant" != c1 ]] || extra=(--threads "$threads")
  if [[ "$variant" != c1 ]]; then extra+=(--device 0); fi
  if [[ "$variant" == g2 ]]; then extra+=(--lt-candidates "$k"); fi
  log="5_${tag}_${instance}_${variant}_R${r}.log"
  logged "$log" "$app" --algo dsb --variant "$variant" --warmup 1 --target none \
    --notes "$notes" --tag "$tag" --out "$run/$file" --name "$instance" --replicas "$r" \
    "${extra[@]}" "$@" || rc=$?
  if [[ "$variant" == g2 ]]; then
    while IFS= read -r line; do
      printf '%s %s R=%s K=%s %s\n' "$tag" "$instance" "$r" "$k" "$line" \
        >>"$run/algorithms.txt"
    done < <(grep '^sbmc_run: g2 call=' "$run/logs/$log")
  fi
  if ((rc)); then measure_failures=$((measure_failures+1)); fi
}
measure_state=SKIPPED
if budget_ok MEASURE; then
  : >"$run/algorithms.txt"
  variants=(g1 c1); gpu_variants=(g1)
  if ((g2)); then variants=(g2 g1 c1); gpu_variants=(g2 g1); fi
  for instance in G1 K2000; do
    if [[ "$instance" == G1 ]]; then
      args=(--instance data/gset/G1 --steps 2000 --dt auto --dt-factor 0.5 --c0 lambda)
    else
      args=(--instance data/raw/k2000/WK2000_1.rud --steps 200 --dt auto --c0 lambda)
    fi
    for variant in "${variants[@]}"; do
      measure f10k_i "$instance" 1024 "$variant" 8 runs.csv --reps 5 "${args[@]}"
    done
  done
  for ((r=1;r<=2048;r*=2)); do
    for variant in "${gpu_variants[@]}"; do
      measure f10k_ii dense_n20000_s1 "$r" "$variant" 8 steps.csv --reps 3 --steps 20 \
        --dense 20000 --instance-seed 1 --dt 1.25 --c0 auto
    done
    for variant in "${gpu_variants[@]}"; do
      measure f10k_ii G81 "$r" "$variant" 8 steps.csv --reps 3 --steps 20 \
        --instance data/gset/G81 --dt 0.5 --c0 auto
    done
  done
  if ((g2)); then
    for ((r=1;r<=2048;r*=2)); do
      measure f10k_iii dense_n20000_s1 "$r" g2 1 lt1.csv --reps 3 --steps 20 \
        --dense 20000 --instance-seed 1 --dt 1.25 --c0 auto
    done
  fi
  counts=$("$py" -I - "$run" "$g2" 2>"$run/logs/5_counts_parse.log" <<'PY'
import csv
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path('python').resolve()))
from sbmc_tts import RESULTS_COLUMNS_2
root = Path(sys.argv[1])
g2 = sys.argv[2] == '1'
expected = {
    'runs.csv': Counter({(n, v, 1024, m): 5 for n, m in [('G1', 2000), ('K2000', 200)]
                         for v in (['g2', 'g1', 'c1'] if g2 else ['g1', 'c1'])}),
    'steps.csv': Counter({(n, v, 2**i, 20): 3 for n in ('dense_n20000_s1', 'G81')
                          for v in (['g2', 'g1'] if g2 else ['g1']) for i in range(12)}),
    'lt1.csv': Counter({('dense_n20000_s1', 'g2', 2**i, 20): 3 for i in range(12)})
    if g2 else Counter(),
}
valid = True
result = []
for file, groups in expected.items():
    actual = Counter()
    try:
        if groups or (root / file).exists():
            with (root / file).open(newline='', encoding='utf-8') as stream:
                rows = csv.DictReader(stream)
                if rows.fieldnames != RESULTS_COLUMNS_2:
                    raise ValueError('incorrect header')
                for row in rows:
                    if None in row or None in row.values():
                        raise ValueError('malformed row')
                    actual[row['instance'], row['variant'], int(row['replicas']), int(row['steps'])] += 1
    except (OSError, ValueError, csv.Error):
        valid = False
    valid &= actual == groups
    result.append(f'{file}={sum(actual.values())}/{sum(groups.values())}')
print(' '.join(result))
sys.exit(0 if valid else 1)
PY
  ); rc=$?
  if ((rc || measure_failures)); then measure_state=FAIL; fail
  elif ((g2)); then measure_state=PASS
  else measure_state=PARTIAL; partial=1; fi
  say "MEASURE: $measure_state ($counts; nonzero exits=$measure_failures)"
  if ((g2)); then
    info=$("$py" -I - "$run/algorithms.txt" 2>"$run/logs/5_algorithms_parse.log" <<'PY'
import re
import sys
from collections import defaultdict
from pathlib import Path
pattern = re.compile(r'(\S+) (\S+) R=(\d+) K=(\d+) sbmc_run: g2 call=(\d+) '
                     r'replicas=(\d+) candidates=(\d+) chosen=(\d+) tuning_ms=(\d+\.\d{3}) '
                     r'algorithm=(.+)')
expected = {('f10k_i', n, 1024, 8): 6 for n in ('G1', 'K2000')}
for i in range(12):
    r = 2**i
    for n in ('dense_n20000_s1', 'G81'):
        expected['f10k_ii', n, r, 8] = 4
    expected['f10k_iii', 'dense_n20000_s1', r, 1] = 4
try:
    groups = defaultdict(list)
    for number, line in enumerate(Path(sys.argv[1]).read_text().splitlines(), 1):
        match = pattern.fullmatch(line)
        if not match:
            raise ValueError(f'line {number}: malformed report')
        tag, name = match.groups()[:2]
        r, k, call, replicas, count, chosen = map(int, match.groups()[2:8])
        key = tag, name, r, k
        if (key not in expected or r != replicas or not 1 <= count <= k
                or not 0 <= chosen < count or call != len(groups[key]) + 1):
            raise ValueError(f'line {number}: invalid report')
        groups[key].append(match.group(10))
    if {key: len(rows) for key, rows in groups.items()} != expected:
        raise ValueError('incomplete algorithm reports')
    mixed = [f'{tag}/{n}/R={r}/K={k}' for (tag, n, r, k), rows in groups.items()
             if len(set(rows[1:])) > 1]
    print(f'{sum(map(len, groups.values()))} lines; varied algorithms: {", ".join(mixed) or "none"}')
except (OSError, ValueError) as exc:
    print(exc)
    sys.exit(1)
PY
    ); rc=$?
    if ((rc)); then say "ALGORITHMS: FAIL ($info)"; fail
    else say "ALGORITHMS: PASS ($info)"; fi
  else say 'ALGORITHMS: SKIPPED (G2 unavailable; 0 lines)'; fi
else say 'ALGORITHMS: SKIPPED (budget)'; fi

# 6. One full round of the phase-08 micro and layout benchmarks on device 0.
phase_begin 6_micro
micro_state=SKIPPED
if budget_ok MICRO; then
  micro_rc=0; layout_rc=0; analysis_rc=0
  logged 6_micro.log "$bench" all --device 0 --round 1 --notes "$notes" \
    --out "$run/micro.csv" || micro_rc=$?
  logged 6_layout.log "$bench" layout --device 0 --round 1 --warmup-ms 200 --min-time-ms 300 \
    --notes "$notes" --gset data/gset --out "$run/layout.csv" || layout_rc=$?
  # The raw layout verdicts survive even if the Python analysis rejects a failed row.
  layout_info=$("$py" -I - "$run/layout.csv" 2>"$run/logs/6_layout_parse.log" <<'PY'
import csv
import sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path('python').resolve()))
from sbmc_micro import LAYOUT_COLUMNS
try:
    points = defaultdict(dict)
    with open(sys.argv[1], newline='', encoding='utf-8') as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != LAYOUT_COLUMNS:
            raise ValueError('incorrect layout header')
        for row in rows:
            if row['kernel'] == 'lt_int8' and row['layout'] == 'col':
                key = (row['instance'], int(row['n']))
                r = int(row['replicas'])
                if r in points[key] or row['check'] not in ('PASS', 'FAIL', 'UNSUPPORTED'):
                    raise ValueError('invalid lt_int8 point')
                points[key][r] = row['check']
    if not points:
        raise ValueError('no lt_int8 col points')
    for (name, n), values in sorted(points.items()):
        print(f'LAYOUT_LT_INT8 {name or "dense"} n={n}: '
              + ' '.join(f'R{r}={v}' for r, v in sorted(values.items())))
    sys.exit(int(any(v == 'FAIL' for values in points.values() for v in values.values())))
except (OSError, ValueError, csv.Error) as exc:
    print(f'LAYOUT_LT_INT8: FAIL ({exc})')
    sys.exit(1)
PY
  ); layout_info_rc=$?
  logged 6_micro_analysis.log "$py" -I python/sbmc_micro.py analyze --micro "$run/micro.csv" \
    --layout "$run/layout.csv" --out "$run/micro" || analysis_rc=$?
  roof_count=0
  for roof in dram_read ffma imma dp4a; do
    line=$(grep -m1 "^ROOF $roof " "$run/logs/6_micro_analysis.log" || true)
    if [[ -n "$line" ]]; then say "$line"; roof_count=$((roof_count+1))
    else say "ROOF $roof: MISSING"; fi
  done
  say "$layout_info"
  if ((micro_rc || layout_rc || analysis_rc || layout_info_rc || roof_count != 4)) ||
    [[ ! -s "$run/micro/roofs.csv" || ! -s "$run/micro/layout_steps.csv" ]]; then
    micro_state=FAIL; fail
  else micro_state=PASS; fi
  say "MICRO: $micro_state (bench=$micro_rc layout=$layout_rc analysis=$analysis_rc)"
fi

# 7. The G2 analysis must use the roofs and layout steps measured in this session.
phase_begin 7_analysis
if budget_ok ANALYSIS; then
  if [[ "$measure_state" == PARTIAL ]]; then
    say 'ANALYSIS: SKIPPED (G2 unsupported)'
  elif [[ "$measure_state" == SKIPPED || "$micro_state" == SKIPPED ]]; then
    say 'ANALYSIS: SKIPPED (budget; input unavailable)'; partial=1
  elif [[ "$measure_state" != PASS || "$micro_state" != PASS ]]; then
    say 'ANALYSIS: FAIL (required input unavailable)'; fail
  elif logged 7_g2_analysis.log "$py" -I python/sbmc_g2.py analyze --runs "$run/runs.csv" \
    --steps "$run/steps.csv" --lt1 "$run/lt1.csv" --layout "$run/micro/layout_steps.csv" \
    --roofs "$run/micro/roofs.csv" --out "$run/g2" && [[ -s "$run/g2/analysis.txt" ]]; then
    cat "$run/g2/analysis.txt" >>"$summary"
    say 'ANALYSIS: PASS'
  else say 'ANALYSIS: FAIL (see logs/7_g2_analysis.log)'; fail; fi
fi

# 8. Secret scan, final verdict, archive (also on an interrupt, if safe).
finish
