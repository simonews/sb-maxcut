#!/usr/bin/env bash
# Phase 21, command F21-C4: the last Kaggle session (GPU T4 x2, Internet on). E11 again with the
# groups of phase 16 and a replica file per configuration, M3 (72 configurations), long (about
# 5 s per repetition), P2P (INFO), the equalities M3 = M2 = G2, the E11 analysis against phase
# 16 and, last, E4 on the T4 (the plan t4 of python/sbmc_e4.py). The solver code is the frozen
# code of the tag fase-20 (D1). Publish fase-21 first and paste this notebook cell (the full SHA
# of fase-21 in COMMIT, NOTES as needed):
#   %%bash
#   set -euo pipefail
#   REF=fase-21
#   COMMIT=<sha completo>
#   cd "$(mktemp -d)"
#   git clone -q https://github.com/simonews/sb-maxcut && cd sb-maxcut
#   git checkout -q "$REF"
#   test "$(git rev-parse HEAD)" = "$COMMIT"
#   scripts/kaggle/f21k.sh --ref "$REF" --commit "$COMMIT" --notes "Kaggle GPU T4 x2 F21 E11" ||
#     echo "f21k.sh exit $?"
# (the || keeps the cell successful, so that Save & Run All also completes after a FAIL or a
# PARTIAL; the verdict is the last lines of summary.txt).
# Then a second (Python) cell with the link of the newest archive:
#   from pathlib import Path
#   from IPython.display import FileLink
#   FileLink(str(max(Path("/kaggle/working").glob("sbmc_f21k_*.tar.gz"),
#                    key=lambda p: p.stat().st_mtime).relative_to(Path.cwd())))
# Download sbmc_f21k_*.tar.gz at once: Kaggle deletes /kaggle/working at the end of an
# interactive session unless a version is saved. On the laptop:
#   mkdir -p results/f21/kaggle; tar -xzf ARCHIVE -C results/f21/kaggle
# and commit the whole folder but e11/raw/ (the replica files, ignored by .gitignore).
# Laptop smoke test (one GPU: MPI with two processes on the same GPU, small sizes, M3 with MPI
# only, E4 on 12 points; clean tree; outputs in ~/sbmc_logs/f21k unless --out):
#   scripts/kaggle/f21k.sh --smoke --ref smoke --notes "F21-R4 smoke"
# Exit 0: PASS or SMOKE_PASS; 1: FAIL, STOP or PARTIAL; 2: usage; 130: interrupted.
#
# Estimate about 320 min (5 h 20 min). The minutes of cldArchitect (about 2.7 h) are kept where
# no measurement exists; E11, M3, P2P and E4-T4 are recomputed from the timestamps of the rows of
# results/f16/kaggle/.../e11/e11.csv (time from the end of a configuration to the end of the
# next one: n 20000 12-18 s, n 40000 39-58 s, n 80000 R 64 150-185 s, R 256 190 s, R 1024
# 225 s, so R 2048 about 272 s; the host check of the cuts takes 33 s of every call at 80000):
#   context, venv, K2000                                         3
#   toolkit, NCCL, build t4 with MPI and NCCL, ctest (81)        19
#   roofs round 1                                                 2
#   nccl-tests (clone, build, all_gather_perf)                    3
#   E11, 35 configurations + CAPACITY_NP1 (phase 16: 70 min)     71
#   M3, 72 configurations: 36 at 20000 (12 x (13+15+20) s)       10
#                          36 at 80000 (12 x (190+225+272) s)   137
#   long, 6 configurations of 4 calls of about 9 s                4
#   P2P: all_gather_perf 1 + two runs at 80000 R 1024           8.5
#   E4-T4: 72 points at 8000 (6 calls of 2.5 s) + 72 at 20000
#          (6 calls of 4.8 s) + 12 probes                        56
#   roofs round 2, analyses, secret scan, archive                 5
#                                                              ~318
# Budget (default 360 min, the estimate with a margin: decision of cldArchitect in the review of
# F21-R4) checked before each phase and each group (E11 group, M3 block of one n and one R,
# long); a group skipped for the budget makes the run PARTIAL. P2P and E4-T4 are INFO for the
# budget: E4-T4 starts only with 56 min left and stops, INFO, when the budget is gone. With 240
# minutes M3 at 80000 R 2048 would end around minute 245 and long would be skipped.
# A session of this length runs best without the browser: in the notebook, Save Version, then
# Save & Run All (Commit), with the accelerator GPU T4 x2 and Internet on in the settings; the
# files of /kaggle/working are kept as the output of the version.
# Raw command output goes to live logs, not the terminal, until the final secret scan.
# Kaggle exports a notebook-only backend unavailable in the project venv.
unset MPLBACKEND
set -uo pipefail
unset SBMC_BMMA_QUICK SBMC_SA_GPU_QUICK SBMC_BSB_PROBE SBMC_STREAM_BIG

usage() {
  echo 'Usage: scripts/kaggle/f21k.sh --ref LABEL --commit SHA --notes "NOTES"' \
    '[--budget-min 360] [--out DIR] [--smoke]  (--commit optional with --smoke)'
}
usage_error() { usage >&2; exit 2; }
ref="" expected_commit="" notes="" out="" budget=360 smoke=0
while (($#)); do
  case "$1" in
    --ref|--commit|--notes|--out|--budget-min)
      if (($# < 2)) || [[ -z "$2" ]]; then usage_error; fi
      case "$1" in
        --ref) ref=$2;; --commit) expected_commit=$2;; --notes) notes=$2;; --out) out=$2;;
        --budget-min) budget=$2;;
      esac
      shift 2;;
    --smoke) smoke=1; shift;;
    -h|--help) usage; exit 0;;
    *) usage_error;;
  esac
done
[[ -n "$ref" && -n "${notes//[[:space:]]/}" && "$notes" != *$'\n'* && "$notes" != *$'\r'* &&
   "$notes" != *'<'* && "$notes" != *'>'* && "$budget" =~ ^[0-9]{1,6}$ ]] || usage_error
if [[ -n "$expected_commit" ]]; then
  [[ "$expected_commit" =~ ^[0-9a-f]{40}$ ]] || usage_error
elif ((!smoke)); then
  usage_error
fi
budget=$((10#$budget))
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P) || exit 1
[[ "$(pwd -P)" == "$repo" ]] || { echo 'STOP: run from the clone root' >&2; exit 1; }
# Capture the original status before creating the documented local fallback output directory.
initial_status=$(git status --porcelain 2>/dev/null) || exit 1
if [[ -z "$out" ]]; then
  if [[ -d /kaggle/working ]]; then out=/kaggle/working; else out="$HOME/sbmc_logs/f21k"; fi
fi
mkdir -p -- "$out" || exit 1
out=$(cd -- "$out" && pwd -P) || exit 1
label=$(printf '%s' "$ref" | tr -c 'A-Za-z0-9._-' '-')
run_name="sbmc_f21k_${label}_$(date -u +%Y%m%d-%H%M%S)"
run="$out/$run_name"
archive="$run.tar.gz"
e11="$run/e11"
e4t4="$run/e4t4"
mkdir -- "$run" && mkdir -p -- "$run/logs" "$e11/raw/replicas" "$e4t4" || exit 1
summary="$run/summary.txt"
: >"$summary" || exit 1
SECONDS=0
hard=0 partial=0 active="" interrupted=0 phase="" phase_start=0
py=.venv/bin/python
monitor="" scratch="" nccl_tmp="" perf_exe="" reason=""
perf_env=()
export MPLCONFIGDIR="$run/.cache/mpl" XDG_CACHE_HOME="$run/.cache"
export PYTHONDONTWRITEBYTECODE=1
if ((EUID == 0)); then
  export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
fi
while IFS= read -r var; do unset "$var"; done < <(compgen -v OMP_)
threads=$(nproc) || exit 1
# Limits in seconds of a solver run, a run of sbmc_bench and the builds of nccl-tests; under
# timeout --foreground, so that the interruption (a kill of the group of logged) reaches them.
case_timeout=3600
# E4-T4 starts only when this many minutes of the budget are left (the estimate above).
e4t4_minutes=56
((smoke)) && e4t4_minutes=0

stop_monitor() {
  if [[ -n "$monitor" ]]; then
    kill "$monitor" 2>/dev/null || true
    wait "$monitor" 2>/dev/null || true
    monitor=
  fi
}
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

# The two diagnostic lines of the sitecustomize of the Kaggle image, wherever stderr is read.
sitecustomize() {
  sed -e '/^Error in sitecustomize/d' -e '/^ModuleNotFoundError: No module named/d'
}

# Same fixed-string scan as f20k.sh (environment variable names are never printed here). If a
# value is found, remove the matching files of this run; do not publish the original summary.
scan_secrets() {
  local var value rc hits file
  scan_count=0; scan_found=0; scan_errors=0
  hits=$(mktemp "$run/.f21k-scan.XXXXXX") || { scan_errors=1; return; }
  while IFS= read -r var; do
    case "${var^^}" in *TOKEN*|*SECRET*|*KEY*|*PASSWORD*) ;; *) continue;; esac
    value=${!var-}
    ((${#value} >= 8)) || continue
    if ! printf '%s\n' "$value" | awk 'length($0)>=8 {found=1} END {exit !found}'; then
      continue
    fi
    scan_count=$((scan_count+1))
    rc=0
    grep --exclude=".f21k-scan.*" -rlZF -f <(printf '%s\n' "$value" | awk 'length($0)>=8') \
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
  phase_begin 12_finalize
  stop_monitor
  cd "$repo" || exit 1
  if [[ -n "$nccl_tmp" ]]; then rm -rf -- "$nccl_tmp"; fi
  if [[ -n "$scratch" ]]; then rm -rf -- "$scratch" || exit 1; fi
  rm -rf -- "$run/.cache" || exit 1
  if [[ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]]; then
    say 'GIT_STATUS: FAIL (tracked changes)'; hard=1
  fi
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
  say "F21K_ELAPSED: ${SECONDS} s"
  say "F21K_VERDICT: $verdict"
  if ((scan_found == 0 && scan_errors == 0)); then
    say "ARCHIVE: $archive"
    say "DOWNLOAD NOW: $archive (Kaggle deletes /kaggle/working at the end of an interactive" \
      "session unless a version is saved)"
    if ! tar -czf "$archive" -C "$out" "$run_name"; then
      rm -f -- "$archive"
      sed -i '$d' "$summary"; sed -i '$d' "$summary"; sed -i '$d' "$summary"
      say 'ARCHIVE: FAIL'
      say 'F21K_VERDICT: FAIL'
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
  if ((SECONDS >= budget*60)); then
    say "$1: SKIPPED (budget)"; partial=1; return 1
  fi
  return 0
}
# The INFO measurements do not make the run PARTIAL when the budget is gone.
budget_info() {
  if ((SECONDS >= budget*60)); then say "$1: INFO skipped (budget)"; return 1; fi
  return 0
}

# 1. Context: the commit, the frozen code, the GPUs, MPI.
phase_begin 1_context
say "# F21K estimate=320min budget=${budget}min smoke=$smoke ref=$label NOTES: $notes"
commit=$(git rev-parse HEAD 2>/dev/null) || stop 'cannot determine commit'
branch=$(git branch --show-current 2>/dev/null) || stop 'cannot determine branch'
{
  printf 'date_utc: %s\ncommit: %s\nexpected_commit: %s\nbranch: %s\nnproc: %s\n' \
    "$(date -u +%FT%TZ)" "$commit" "${expected_commit:--}" "$branch" "$threads"
  printf 'git_status_porcelain:\n%s\nCUDA_VISIBLE_DEVICES: %s\n' \
    "$initial_status" "${CUDA_VISIBLE_DEVICES-unset}"
} >"$run/context.txt"
if [[ -n "$expected_commit" && "$commit" != "$expected_commit" ]]; then
  stop "HEAD $commit is not --commit $expected_commit"
fi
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
cpuinfo=${F21K_CPUINFO:-/proc/cpuinfo}  # F21K_CPUINFO: only for the tests of this script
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
# D1: the solver code of HEAD is the frozen code of fase-20 (the clone has the tags).
# shellcheck source=scripts/laptop/f21common.sh
. scripts/laptop/f21common.sh || stop 'cannot read scripts/laptop/f21common.sh'
frozen=$(f21_frozen_check)
frozen_rc=$?
say "$frozen"
((frozen_rc == 0)) || stop 'the solver code is not the frozen code of fase-20 (D1)'

# The venv and K2000, as f20k.sh: outside the output folder (/kaggle/working is limited to 20 GB
# and archived, the toolkit and the build take several GB). Removed by finish.
phase_begin 1_python
if ((!smoke)); then
  scratch=$(mktemp -d "${TMPDIR:-/tmp}/sbmc_f21k.XXXXXX") ||
    stop 'cannot create session workspace'
  export XDG_DATA_HOME="$scratch/data-home"
  logged 1_clone.log git clone -q --no-hardlinks --no-checkout "$repo" "$scratch/src" ||
    stop 'local clone failed'
  cd "$scratch/src" || stop 'cannot enter clone'
  logged 1_checkout.log git checkout -q --detach "$commit" || stop 'checkout failed'
  logged 1_venv.log scripts/setup_python.sh || stop 'Python setup failed'
  if [[ ! -s data/raw/k2000/WK2000_1.rud ]]; then
    logged 1_data.log scripts/fetch_data.sh --k2000 || say 'K2000: unavailable'
  fi
fi
logged 1_import.log "$py" -I -B -c 'import numpy, matplotlib' || stop 'Python import failed'
[[ -s data/raw/k2000/WK2000_1.rud ]] || say 'K2000: missing (test_k2000 skips)'

# 2. Build: one tree, the preset t4 with MPI and NCCL (cuda in the smoke test).
no_sm89() {
  awk '{gsub(/[[:space:]]/, ""); if ($0 !~ /^[0-9]+[.][0-9]+$/ || $0 == "8.9") bad=1}
       END {exit (bad || !NR)}' "$run/logs/1_compute_cap.log"
}
# The skips that the build may have, as f20k.sh: test_sync_from_zip and test_k2000,
# test_sb_tile when no GPU is an sm_89, test_sb_vnni when the CPU has no AVX-VNNI.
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
phase_begin 2_build
preset=cuda
((smoke)) || preset=t4
build="build/$preset-mpi"
multi="$build/apps/sbmc_multi"
run_bin="$build/apps/sbmc_run"
bench="$build/apps/sbmc_bench"
if ((!smoke)); then
  logged 2_toolkit.log scripts/setup_cuda_pypi.sh --presets t4 || stop 'toolkit setup failed'
  logged 2_nccl.log scripts/setup_nccl_pypi.sh || stop 'NCCL setup failed'
  grep -q '^NCCL 2\.28\.9 at ' "$run/logs/2_nccl.log" || stop 'expected NCCL 2.28.9'
fi
if ((!smoke)) || [[ ! -x "$multi" || ! -x "$run_bin" || ! -x "$bench" ]]; then
  logged 2_configure.log cmake --preset "$preset" -B "$build" -DSBMC_ENABLE_MPI=ON \
    -DSBMC_ENABLE_NCCL=ON || stop "BUILD_$preset-mpi: FAIL (configure)"
  logged 2_build.log cmake --build "$build" || stop "BUILD_$preset-mpi: FAIL (build)"
fi
if ((smoke)); then
  say "BUILD_$preset-mpi: SMOKE (no ctest)"
else
  logged 2_ctest.log ctest --test-dir "$build" --output-on-failure || hard=1
  check_build t4-mpi "$run/logs/2" 81
fi
for exe in "$multi" "$run_bin" "$bench"; do [[ -x "$exe" ]] || stop "missing $exe"; done
logged 2_version.log "$multi" --version || stop 'cannot read the version of sbmc_multi'
grep -q 'nccl=2\.28\.9' "$run/logs/2_version.log" || stop 'expected sbmc_multi with NCCL 2.28.9'
say "NCCL: 2.28.9"
toolkit=$(python3 -I -c 'import json
print(json.load(open("CMakeUserPresets.json"))["vendor"]["sbmc"]["toolkit-root"])' \
  2>"$run/logs/2_root.log") || toolkit=""

# 3. Roofs of round 1 on device 0, and the telemetry of all the measurements (one sample per
# second and GPU: about 2 MB for the session, under the 5 MB of a file in git).
# micro_complete FILE ROUND: micro schema 1, no FAIL row, every row of the round, PASS rows of
# the DRAM read (1024 MiB), the L2 read (8 MiB), ffma, imma, hmma, popc and bmma; bmma256 SKIP
# on sm_75 (PASS or SKIP in the smoke test). Prints the reason.
micro_complete() {
  "$py" -I -B - "$1" "$2" "$smoke" <<'PY'
import csv
import sys

sys.path.insert(0, "python")
from sbmc_micro import MICRO_COLUMNS  # noqa: E402

path, round_, smoke = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
try:
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        header = reader.fieldnames
except OSError as error:
    print(f"cannot read {path}: {error.strerror}")
    sys.exit(1)
if header != MICRO_COLUMNS:
    print("not micro schema 1")
    sys.exit(1)
if any(r["check"] == "FAIL" for r in rows) or any(r["round"] != round_ for r in rows):
    print(f"a FAIL row or a row of another round than {round_}")
    sys.exit(1)
needed = [("bandwidth", "read", str(1024 << 20)), ("bandwidth", "read", str(8 << 20))]
needed += [("compute", k, "") for k in ("ffma", "imma", "hmma", "popc", "bmma")]
missing = [f"{b} {k} {s}".strip() for b, k, s in needed
           if not any(r["bench"] == b and r["kernel"] == k and r["size_bytes"] == s
                      and r["check"] == "PASS" for r in rows)]
wide = [r["check"] for r in rows if r["bench"] == "compute" and r["kernel"] == "bmma256"]
allowed = ("PASS", "SKIP") if smoke else ("SKIP",)
if len(wide) != 1 or wide[0] not in allowed:
    missing.append("bmma256 " + " or ".join(allowed))
if missing:
    print("missing: " + ", ".join(missing))
    sys.exit(1)
rates = {r["kernel"]: float(r["gops"]) for r in rows if r["bench"] == "compute" and r["gops"]}
print(f"7 roofs PASS, bmma256 {wide[0]}, imma={rates['imma']:.0f} GOPS")
PY
}
roofs() {
  local file=$1 round=$2 kind
  rm -f -- "$file"
  for kind in bandwidth compute; do
    logged "bench_${kind}_$round.log" timeout --foreground -k 10 "$case_timeout" "$bench" \
      "$kind" --device 0 --round "$round" --notes "$notes" --out "$file" || return 1
  done
}
phase_begin 3_roofs_start
query=index,timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw
nvidia-smi --query-gpu="$query" --format=csv -lms 1000 >"$e11/gpu_log.csv" \
  2>"$run/logs/3_gpu.log" &
monitor=$!
roofs_ok=0 roofs_budget=1
reason=""
if budget_ok ROOFS_START; then
  roofs_budget=0
  if roofs "$e4t4/micro_start.csv" 1 && reason=$(micro_complete "$e4t4/micro_start.csv" 1); then
    say "ROOFS_START: PASS (e4t4/micro_start.csv: $reason)"
    roofs_ok=1
  else
    say "ROOFS_START: FAIL (${reason:-sbmc_bench failed}, logs/bench_*_1.log)"
    hard=1
  fi
fi

# 4. nccl-tests, as f16k.sh, with the transport of NCCL_DEBUG=INFO.
benchmark() {
  local tmp root shim peak transport
  nccl_tmp=$(mktemp -d) || return 1
  tmp=$nccl_tmp
  [[ -n "$toolkit" ]] || return 1
  root="$toolkit/../nccl"
  shim=$(python3 -I -c 'import json
print(json.load(open("CMakeUserPresets.json"))["vendor"]["sbmc"]["lib-shim"])' \
    2>>"$run/logs/4_root.log") || return 1
  mkdir -p "$tmp/nccl/lib" || return 1
  ln -s "$root/include" "$tmp/nccl/include" || return 1
  ln -s "$root/lib/libnccl.so.2" "$tmp/nccl/lib/libnccl.so" || return 1
  logged 4_clone.log git clone --quiet --depth 1 --branch v2.22.0 \
    https://github.com/NVIDIA/nccl-tests.git "$tmp/tests" || return 1
  perf_exe="$tmp/build/all_gather_perf"
  logged 4_make.log env LIBRARY_PATH="$shim:$toolkit/lib:$tmp/nccl/lib" \
    make -C "$tmp/tests/src" -j "$threads" MPI=0 CUDA_HOME="$toolkit" NCCL_HOME="$tmp/nccl" \
    NVCC_GENCODE="-gencode=arch=compute_75,code=sm_75" BUILDDIR="$tmp/build" "$perf_exe" ||
    { perf_exe=""; return 1; }
  perf_env=(env LD_LIBRARY_PATH="$root/lib:$shim:$toolkit/lib:${LD_LIBRARY_PATH:-}")
  logged 4_perf.log "${perf_env[@]}" NCCL_DEBUG=INFO timeout --foreground -k 10 \
    "$case_timeout" "$perf_exe" -b 1M -e 1G -f 2 -g 2 -n 20 -w 5 || return 1
  peak=$(awk '$1 ~ /^[0-9]+$/ && NF>=13 && $13==0 && $12>m {m=$12}
    END {if (m>0) print m; else exit 1}' "$run/logs/4_perf.log") || return 1
  cp "$run/logs/4_perf.log" "$e11/all_gather_perf.txt" || return 1
  transport=$(transport_of "$run/logs/4_perf.log")
  printf 'nccl_tests %s\n' "$transport" >>"$e11/transport.txt"
  say "NCCL_TESTS: PASS (peak busbw=$peak GB/s, transport=$transport)"
}
transport_of() {
  local found
  found=$(cat -- "$@" 2>/dev/null | grep -oE 'via (P2P|SHM|NET)[^ ]*' | sed 's/^via //' |
    sort -u | paste -sd ',' -)
  echo "${found:-unknown}"
}
phase_begin 4_nccl_tests
if ((smoke)); then say 'NCCL_TESTS: SKIPPED (smoke)'
elif budget_ok NCCL_TESTS; then
  benchmark || say 'NCCL_TESTS: FAIL (clone, build or measurement unavailable, logs/4_*.log)'
fi

# One configuration of E11, M3, long or P2P. Rows to e11/e11.csv (tag e11_GROUP), the rank lines
# after the marker "# E11 GROUP VARIANT N R P" to e11/ranks.txt and, with a replica file,
# e11/raw/replicas/LABEL.csv. The label is the one of replica_label of python/sbmc_e11.py.
# run_config LABEL GROUP VARIANT N R P STEPS REPLICAS(0|1) COMMAND...
config_reason=""
run_config() {
  local label=$1 group=$2 variant=$3 n=$4 r=$5 p=$6 steps=$7 keep=$8 reps=3 warm=1 rc=0
  local log="$run/logs/$1.log" team
  shift 8
  team=$((threads/p))
  local -a cmd=("$@")
  ((team > 0)) || team=1
  if ((smoke)); then reps=1; warm=0; fi
  if [[ "$group" == capacity && "$p" == 1 ]]; then reps=1; warm=0; fi
  cmd+=(--variant g2 --dense "$n" --instance-seed 1 --algo dsb --dt 1.25 --c0 0.001
    --replicas "$r" --steps "$steps" --seed 1 --reps "$reps" --warmup "$warm" --target none
    --threads "$team" --gpu-check device --out "$e11/e11.csv" --tag "e11_$group"
    --notes "$notes")
  if ((keep)); then cmd+=(--replica-out "$e11/raw/replicas/$label.csv"); fi
  echo "# E11 $group $variant $n $r $p" >>"$e11/ranks.txt"
  # shellcheck disable=SC2016
  logged "${log##*/}" bash -c 'dest=$1; shift; exec "$@" 2>"$dest"' \
    bash "$log.err" timeout --foreground -k 10 "$case_timeout" "${cmd[@]}" || rc=$?
  sitecustomize <"$log.err" >>"$e11/ranks.txt"
  config_reason=$(sitecustomize <"$log.err" | grep -E '^sbmc_(multi|run): ' |
    grep -vE '^sbmc_(multi: m[123]|run: [a-z0-9-]+) call=' | head -n 1 | cut -c1-220)
  return "$rc"
}
# measure GROUP N R P: one configuration of the groups of phase 16 (f16k.sh) with its replicas.
measure() {
  local group=$1 n=$2 r=$3 p=$4 variant=m2-nccl steps=20 rc=0
  local label="E11_${1}_${2}_${3}_np$4"
  local -a cmd
  ((smoke)) && steps=5
  if [[ "$group" == g2 ]]; then
    variant=g2
    cmd=("$run_bin" --no-telemetry)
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
  run_config "$label" "$group" "$variant" "$n" "$r" "$p" "$steps" 1 "${cmd[@]}" || rc=$?
  if [[ "$group" == capacity && "$p" == 1 ]]; then
    if ((rc == 0)); then say 'CAPACITY_NP1: ACCEPTED'; return
    elif [[ "$config_reason" == *'the run needs'*'free'* ]]; then
      say "CAPACITY_NP1: REJECTED ($config_reason)"; return
    fi
  fi
  if ((rc)); then
    say "$label: FAIL (${config_reason:-exit $rc}, logs/$label.log.err)"
    partial=1
  else say "$label: PASS ($variant)"; fi
}

# 5. E11 again: the groups, sizes and options of f16k.sh, 35 configurations and CAPACITY_NP1.
phase_begin 5_e11
: >"$e11/ranks.txt"
small=20000 weak=113137 capacity=150000
strong_n=(20000 40000 80000); mpi_n=(20000 80000)
rs=(64 256 1024); m1_rs=(256 1024 2048); pair_rs=(256 1024)
if ((smoke)); then
  small=2048 weak=4096 capacity=4096
  strong_n=(2048); mpi_n=(2048); rs=(64); m1_rs=(64); pair_rs=(64)
fi
if budget_ok E11; then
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
fi

# 6. M3: 2 processes, n 20000 and 80000, R 256, 1024, 2048, C 1, 2, 4, bits or not, NCCL and
# MPI (72 configurations; smoke: 2048, R 64, MPI only). C = 1 without bits is the M2 path.
phase_begin 6_m3
m3_n=(20000 80000); m3_rs=(256 1024 2048); m3_exchanges=(nccl mpi); m3_steps=20
if ((smoke)); then m3_n=(2048); m3_rs=(64); m3_exchanges=(mpi); m3_steps=5; fi
if budget_ok M3; then
  for n in "${m3_n[@]}"; do
    for r in "${m3_rs[@]}"; do
      budget_ok "M3_${n}_$r" || continue
      for exchange in "${m3_exchanges[@]}"; do
        for c in 1 2 4; do
          for bits in 0 1; do
            variant="m3-$exchange-c$c"
            label="E11_m3_${n}_${r}_${exchange}_c$c"
            extra=()
            if ((bits)); then variant+=-bits; label+=_bits; extra=(--sign-bits); fi
            if run_config "$label" m3 "$variant" "$n" "$r" 2 "$m3_steps" 1 mpiexec -n 2 \
              --oversubscribe "$multi" --mode m3 --exchange "$exchange" --replica-blocks "$c" \
              "${extra[@]}"; then
              say "$label: PASS ($variant)"
            else
              say "$label: FAIL (${config_reason:-failed}, logs/$label.log.err)"
              partial=1
            fi
          done
        done
      done
    done
  done
fi

# 7. long: the six strong configurations at 20000 with M = clamp(ceil(5000 / t), 20, 20000), t
# the median ms per step of the configuration in step 5 (smoke: 200 ms, at most 2000 steps).
long_steps() {
  "$py" -I -B - "$e11/e11.csv" "$@" <<'PY'
import csv
import math
import statistics
import sys

path, n, r, p, target, cap = sys.argv[1:]
try:
    with open(path, newline="", encoding="utf-8") as handle:
        t = [float(x["t_run_ms"]) / float(x["steps"]) for x in csv.DictReader(handle)
             if (x["run_tag"], x["n"], x["replicas"], x["ranks"]) == ("e11_strong", n, r, p)]
except (OSError, KeyError, ValueError, ZeroDivisionError):
    sys.exit(1)
if not t or min(t) <= 0:
    sys.exit(1)
print(min(max(math.ceil(float(target) / statistics.median(t)), 20), int(cap)))
PY
}
phase_begin 7_long
long_target=5000 long_cap=20000
((smoke)) && { long_target=200; long_cap=2000; }
if budget_ok LONG; then
  long_done=0 long_total=0 long_text="" long_fail=""
  for r in "${rs[@]}"; do
    for p in 1 2; do
      long_total=$((long_total+1))
      variant=m2-nccl
      ((gpus == 1 && p == 2)) && variant=m2-mpi
      label="E11_long_${small}_${r}_np$p"
      if ! m=$(long_steps "$small" "$r" "$p" "$long_target" "$long_cap"); then
        long_fail+=" $label (no measurement of step 5)"
        continue
      fi
      if run_config "$label" long "$variant" "$small" "$r" "$p" "$m" 0 mpiexec -n "$p" \
        --oversubscribe "$multi" --mode m2 --exchange "${variant#m2-}"; then
        long_done=$((long_done+1)); long_text+=" R${r}np$p=$m"
      else
        long_fail+=" $label (${config_reason:-failed})"
      fi
    done
  done
  if ((long_done == long_total)); then
    say "LONG: PASS ($long_done/$long_total, M:$long_text)"
  else
    say "LONG: FAIL ($long_done/$long_total, failed:$long_fail)"
    partial=1
  fi
fi

# 8. P2P (INFO): NCCL_P2P_LEVEL=SYS with NCCL_DEBUG=INFO, all_gather_perf and two runs at
# 80000 R 1024; the transport from the logs.
phase_begin 8_p2p
if ((smoke)); then say 'P2P: SKIPPED (smoke)'
elif budget_info P2P; then
  p2p_env=(env NCCL_P2P_LEVEL=SYS NCCL_DEBUG=INFO)
  p2p_text=""
  if [[ -n "$perf_exe" ]] && logged 8_perf_p2p.log "${perf_env[@]}" "${p2p_env[@]:1}" \
    timeout --foreground -k 10 "$case_timeout" "$perf_exe" -b 1M -e 1G -f 2 -g 2 -n 20 -w 5; then
    cp "$run/logs/8_perf_p2p.log" "$e11/all_gather_perf_p2p.txt"
    transport=$(transport_of "$run/logs/8_perf_p2p.log")
    printf 'p2p_nccl_tests %s\n' "$transport" >>"$e11/transport.txt"
    peak=$(awk '$1 ~ /^[0-9]+$/ && NF>=13 && $13==0 && $12>m {m=$12} END {print m+0}' \
      "$run/logs/8_perf_p2p.log")
    p2p_text="all_gather_perf transport=$transport peak=$peak GB/s"
  else
    p2p_text="all_gather_perf unavailable"
  fi
  for variant in m2-nccl m3-nccl-c4-bits; do
    label="E11_p2p_80000_1024_${variant//-/_}"
    extra=(--mode m2 --exchange nccl)
    if [[ "$variant" == m3-* ]]; then
      extra=(--mode m3 --exchange nccl --replica-blocks 4 --sign-bits)
    fi
    if run_config "$label" p2p "$variant" 80000 1024 2 20 0 "${p2p_env[@]}" mpiexec -n 2 \
      --oversubscribe "$multi" "${extra[@]}"; then
      transport=$(transport_of "$run/logs/$label.log" "$run/logs/$label.log.err")
      printf 'p2p_%s %s\n' "$variant" "$transport" >>"$e11/transport.txt"
      p2p_text+="; $variant transport=$transport"
    else
      p2p_text+="; $variant FAIL (${config_reason:-failed})"
    fi
  done
  say "P2P: INFO ($p2p_text)"
fi

# 9. The E11 analysis: phase 16 as --previous, the roofs of round 1 as --micro.
phase_begin 9_analysis
previous=results/f16/kaggle/sbmc_f16k_fase-16_20261213-160024/e11/analysis/e11_summary.csv
analysis=("$py" -I -B python/sbmc_e11.py --e11 "$e11" --out "$e11/analysis")
[[ -f "$previous" ]] && analysis+=(--previous "$previous")
((roofs_ok)) && analysis+=(--micro "$e4t4/micro_start.csv")
analysis_ok=0
if [[ ! -s "$e11/e11.csv" ]] && ((partial)); then
  say 'EQUAL: SKIPPED (no measurements)'
  say 'ANALYSIS_E11: SKIPPED (no measurements)'
elif logged 9_analysis.log "${analysis[@]}" && grep -qx E11_DONE "$run/logs/9_analysis.log"
then
  analysis_ok=1
  equal=$(grep -m1 '^E11_EQUAL compared=' "$run/logs/9_analysis.log")
  compared=$(sed -n 's/^E11_EQUAL compared=\([0-9]*\) .*/\1/p' <<<"$equal")
  same=$(sed -n 's/.* equal=\([0-9]*\)$/\1/p' <<<"$equal")
  missing=$(grep -c '^E11_EQUAL_MISSING ' "$run/logs/9_analysis.log")
  if [[ -n "$compared" ]] && ((compared > 0 && same == compared && missing == 0)); then
    say "EQUAL: PASS (compared=$compared equal=$same, e11/analysis/e11_equal.csv)"
  else
    say "EQUAL: FAIL (compared=${compared:-0} equal=${same:-0} missing=$missing," \
      "e11/analysis/e11_equal.csv)"
    hard=1
  fi
  say 'ANALYSIS_E11: PASS (e11/analysis/analysis.txt)'
else
  say 'EQUAL: FAIL (no analysis)'
  say 'ANALYSIS_E11: FAIL (logs/9_analysis.log)'
  hard=1
fi

# 10. E4 on the T4 (plan t4 of python/sbmc_e4.py, device 0), INFO for the budget; then the
# roofs of round 2. run_checked and run_series are those of scripts/laptop/f21e4.sh.
plan() {
  "$py" -I -B -c 'import sys; sys.path.insert(0, "python"); import sbmc_e4
sys.exit(sbmc_e4.plan_main(sys.argv[1:]))' --plan t4 --dir "$e4t4" "$@" 2>>"$run/logs/10_plan.err"
}
# One run of sbmc_run into CSV (and its .log), tried twice; success when the plan says complete.
run_checked() {
  local csv=$1 check=$2 try rc state
  shift 2
  for try in 1 2; do
    rm -f -- "$csv" "${csv%.csv}.log"
    printf '%s START %s try %s\n' "$(date -u +%FT%TZ)" "${csv#"$run"/}" "$try" \
      >>"$run/timing.log"
    timeout --foreground -k 10 "$case_timeout" "$run_bin" "$@" --device 0 --notes "$notes" \
      --out "$csv" >>"$run/logs/10_e4t4_run.log" 2>"${csv%.csv}.log" </dev/null &
    active=$!
    wait "$active"; rc=$?
    active=
    # shellcheck disable=SC2086  # the check is a command of the plan with its arguments
    state=$(plan $check)
    if ((rc == 0)) && [[ "$state" == 1 || "$state" == *" 1" ]]; then return 0; fi
    printf '%s FAILED %s exit=%s plan=%s try %s\n' "$(date -u +%FT%TZ)" "${csv#"$run"/}" \
      "$rc" "$state" "$try" >>"$run/timing.log"
  done
  return 1
}
# One series: the probe, then its points in increasing R; a point that fails twice stops it.
run_series() {
  local instance=$1 series=$2 grid=$3 r state steps complete dir
  local -a args
  read -r -a args <<<"$4"
  dir="$e4t4/runs/$instance"
  mkdir -p "$dir" || stop "cannot create $dir"
  if [[ "$(plan probe "$instance" "$series")" != 1 ]]; then
    if ! run_checked "$dir/${series}_probe.csv" "probe $instance $series" "${args[@]}" \
      --replicas 1 --steps 20 --warmup 0 --reps 1 --tag "f21k_e4t4_${series}_probe"; then
      e4t4_failed+=("$instance $series probe (e4t4/runs/$instance/${series}_probe.log)")
      return
    fi
  fi
  for r in ${grid//,/ }; do
    state=$(plan steps "$instance" "$series" "$r")
    if [[ "$state" == none || -z "$state" ]]; then
      e4t4_failed+=("$instance $series R=$r (the points before it are missing)")
      return
    fi
    read -r steps complete <<<"$state"
    [[ "$complete" == 1 ]] && continue
    if ! run_checked "$dir/${series}_R$r.csv" "steps $instance $series $r" "${args[@]}" \
      --replicas "$r" --steps "$steps" --warmup 1 --reps 5 --tag "f21k_e4t4_$series"; then
      e4t4_failed+=("$instance $series R=$r (e4t4/runs/$instance/${series}_R$r.log)")
      return
    fi
  done
}
phase_begin 10_e4t4
e4t4_failed=()
e4t4_state=skipped
left=$((budget - SECONDS/60))
if ((roofs_budget)); then
  say 'E4T4: INFO skipped (budget: no roofs of round 1)'
elif ((!roofs_ok)); then
  say 'E4T4: FAIL (no roofs of round 1)'
  partial=1
elif ((left < e4t4_minutes)); then
  say "E4T4: INFO skipped (budget: $left min left, $e4t4_minutes needed)"
elif ! listing=$(plan series); then
  say 'E4T4: FAIL (python/sbmc_e4.py cannot list the plan t4, logs/10_plan.err)'
  partial=1
else
  e4t4_state=run
  while IFS='|' read -r instance series grid options; do
    if ((smoke)); then
      [[ "$instance" == dense_n8000_s1 ]] || continue
      grid=1,2
    fi
    if ((SECONDS >= budget*60)); then e4t4_state=budget; break; fi
    run_series "$instance" "$series" "$grid" "$options"
  done <<<"$listing"
  counts=$(plan counts) || counts=""
  declare -A count=()
  for item in $counts; do count[${item%%=*}]=${item#*=}; done
  text="points=${count[points]:-0}/144 probes=${count[probes]:-0}/12"
  text+=" reports=${count[reports]:-0}/${count[reports_expected]:-0}"
  text+=" telemetry=${count[telemetry]:-0}/${count[gpu_rows]:-0}"
  if ((${#e4t4_failed[@]})); then
    say "E4T4: FAIL ($text; failed twice: ${e4t4_failed[0]}; ${#e4t4_failed[@]} series stopped)"
    partial=1
  elif [[ "$e4t4_state" == budget ]]; then
    say "E4T4: INFO stopped (budget; $text)"
  elif ((smoke)); then
    say "E4T4: SMOKE ($text, dense_n8000_s1 R 1 and 2)"
  elif [[ "${count[points]:-0}" == 144 && "${count[probes]:-0}" == 12 &&
          "${count[reports]:-0}" == "${count[reports_expected]:-x}" &&
          "${count[telemetry]:-0}" == "${count[gpu_rows]:-x}" ]]; then
    say "E4T4: PASS ($text)"
  else
    say "E4T4: FAIL ($text)"
    partial=1
  fi
fi
# The roofs of round 2, at the end of E4-T4 or here when it was skipped (always measured).
reason=""
if roofs "$e4t4/micro_end.csv" 2 && reason=$(micro_complete "$e4t4/micro_end.csv" 2); then
  say "ROOFS_END: PASS (e4t4/micro_end.csv: $reason)"
else
  [[ -f "$e4t4/micro_end.csv" ]] && mv -- "$e4t4/micro_end.csv" "$e4t4/micro_end_incomplete.csv"
  say "ROOFS_END: FAIL (${reason:-sbmc_bench failed}; INFO, the analysis of E4-T4 uses the" \
    "roofs of round 1)"
fi

# 11. The analysis of E4-T4 and the telemetry.
phase_begin 11_analysis_e4t4
if [[ "$e4t4_state" == skipped ]]; then
  say 'ANALYSIS_E4T4: SKIPPED (E4-T4 not run)'
elif logged 11_analysis_e4t4.log "$py" -I -B python/sbmc_e4.py analyze --root . --plan t4 \
  --dir "$e4t4" && grep -qx E4T4_DONE "$run/logs/11_analysis_e4t4.log"; then
  say 'ANALYSIS_E4T4: PASS (e4t4/analysis.txt)'
else
  say 'ANALYSIS_E4T4: FAIL (logs/11_analysis_e4t4.log)'
  partial=1
fi
stop_monitor
samples=$(grep -cE '^[[:space:]]*[0-9]+,' "$e11/gpu_log.csv" 2>/dev/null || true)
seen=$(awk -F, '$1 ~ /^[[:space:]]*[0-9]+$/ {gsub(/[[:space:]]/, "", $1); print $1}' \
  "$e11/gpu_log.csv" 2>/dev/null | sort -un | paste -sd ',' -)
if ((${samples:-0} > 0)) && { ((smoke)) || [[ ",$seen," == *,0,* && ",$seen," == *,1,* ]]; }
then
  say "TELEMETRY: PASS (e11/gpu_log.csv, $samples samples, GPUs $seen)"
else
  say "TELEMETRY: FAIL (e11/gpu_log.csv, ${samples:-0} samples, logs/3_gpu.log)"
  partial=1
fi
# The key lines of the analyses.
if ((analysis_ok)); then
  grep -E '^E11_(M3|EQUAL|EQUAL_DIFF|EQUAL_MISSING|LONG|P2P|PREVIOUS|ROOF) ' \
    "$run/logs/9_analysis.log" >>"$summary" || true
fi
if [[ -f "$run/logs/11_analysis_e4t4.log" ]]; then
  grep -E '^ROOF ' "$run/logs/11_analysis_e4t4.log" >>"$summary" || true
fi
finish
