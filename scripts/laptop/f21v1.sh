#!/usr/bin/env bash
# F21-R3: V1 of phase 21 (reference document, sections 11 and 17.1, point 4): the trajectories of
# the bifurcation and the cut-time curves ready for the presentation, on the CPU (sbmc_trajectory,
# C1) with the parameters of E3 and of E8, after scripts/laptop/f21e3.sh (the chain of
# scripts/laptop/f21all.sh runs it last). In WSL from the branch fase-21, after the commit of
# F21-R3:
#   bash scripts/laptop/f21v1.sh "NOTES"
# NOTES: one line, without < or >, for the summary.
#
# Steps (a STOP ends the run):
#  1. Checks: branch fase-21; tree clean outside results/f21/; no tracked non-.sh file with mode
#     100755; FROZEN; CMakeUserPresets.json with nvcc V13.4.92 (for the build); .venv with NumPy
#     and matplotlib; E3 complete (results/f21/r2/summary.txt with "F21E3_VERDICT: PASS"); G22
#     (data/gset/SHA256SUMS) and K2000 (data/README.md) with their SHA-256; the row of bSB of
#     results/f18/e8/fp32/G22. No driver or power check: V1 runs on the CPU only.
#  2. Build of the cuda preset and ctest 76/76 with the common marker (f21_build_cuda, with
#     build/cuda/apps/sbmc_trajectory).
#  3. Three cases, all with --variant c1 --threads 16 --replicas 8 --seed 1 --spins 16
#     --traj-replicas 4 --every max(1, ceil(M / 1000)) --hist-bins 40:
#       dsb_G22    data/gset/G22                         dsb  f21_e3.toml, method dsb_g2
#       bsb_G22    data/gset/G22                         bsb  f18_e8_fp32.toml, method bsb
#       dsb_K2000  data/raw/k2000/WK2000_1.rud (K2000)   dsb  f21_e3.toml, method dsb_c4
#     For each: python/sbmc_v1.py params (ARGS and ROW), sbmc_trajectory with those ARGS,
#     check=PASS, PARAMS (dt and c0 of its line equal as float32 to those of ROW), gzip -n -9 of
#     the three CSV files (<case>_traj.csv.gz, _cut, _hist), one row of results/f21/v1/params.csv.
#  4. python/sbmc_v1.py analyze: the plots in results/f21/v1/plots and v1_figures.csv.
#  5. The summary on stdout and in results/f21/r4/summary.txt: header, MODES, FROZEN, BUILD, DATA,
#     E3, CASE x 3 (best_cut, target, check, params), ANALYSIS, the lines V1 and V1_QT, GIT_STATUS,
#     F21V1_VERDICT.
# PASS when every step passes, no file of results/f21/v1 and results/f21/r4 exceeds 5 MB and git
# status has changes only under results/f21/. Exit 0 PASS, 1 FAIL or STOP, 2 usage, 130 interrupt.
#
# Estimated duration: a few minutes (the three runs take seconds to a minute with 16 threads; the
# cut of every step of K2000 is sequential), plus the build when the code changed.
# Full logs: ~/sbmc_logs/f21v1/<date and time>/. What goes to git afterwards: all of results/f21/v1
# (params.csv, the gzip CSV files, v1_figures.csv, plots/) and results/f21/r4/.
# F21V1_PY and F21V1_TRAJ are for tests in a sandbox only.
set -uo pipefail
export LC_ALL=C

OUT=results/f21/r4
V1=results/f21/v1
PY="${F21V1_PY:-.venv/bin/python}"
TRAJ="${F21V1_TRAJ:-build/cuda/apps/sbmc_trajectory}"
F21_BUILD_APPS="sbmc_trajectory"
E3_SUMMARY=results/f21/r2/summary.txt
F18_ROW=results/f18/e8/fp32/G22/bsb/bsb_f0.5_clambda_M250.csv
MAX_BYTES=$((5 * 1024 * 1024))
CASES=(
  "dsb_G22|G22|dsb|bench/configs/f21_e3.toml|dsb_g2|--instance data/gset/G22|"
  "bsb_G22|G22|bsb|bench/configs/f18_e8_fp32.toml|bsb|--instance data/gset/G22|data/gset/G22"
  "dsb_K2000|K2000|dsb|bench/configs/f21_e3.toml|dsb_c4|--instance data/raw/k2000/WK2000_1.rud $(
  )--name K2000|"
)

SUMMARY=()
OUT_READY=0
LOGDIR=""
START=$SECONDS
H_BRANCH=unknown
H_COMMIT=unknown
NOTES=""
DATA_LINE=""
E3_LINE=""

say() {
  SUMMARY+=("$*")
}

progress() {
  printf '... %s\n' "$*" >&2
}

# The header first, then the ": FAIL" lines, the STOP and detail lines, the rest in order and
# the verdict line last.
emit_summary() {
  local line failures=() details=() rest=() last=() header
  header=$(printf 'F21V1 %s branch=%s commit=%s NOTES=%s' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    "$H_BRANCH" "$H_COMMIT" "$NOTES")
  for line in "${SUMMARY[@]}"; do
    if [[ "$line" == F21V1_VERDICT:* ]]; then
      last+=("$line")
    elif [[ "$line" == "  "* || "$line" == STOP:* ]]; then
      details+=("$line")
    elif [[ "$line" == *": FAIL"* ]]; then
      failures+=("$line")
    else
      rest+=("$line")
    fi
  done
  local ordered=("$header" "${failures[@]}" "${details[@]}" "${rest[@]}" "${last[@]}")
  if [ "$OUT_READY" -eq 1 ]; then
    printf '%s\n' "${ordered[@]}" >"$OUT/summary.txt" || return 1
  fi
  printf '%s\n' "${ordered[@]}"
}

finish() {
  local verdict="$1" elapsed=$((SECONDS - START))
  say "F21V1_VERDICT: $verdict (total $elapsed s; full logs: ${LOGDIR:-not started})"
  emit_summary || exit 1
  if [ "$verdict" = PASS ]; then exit 0; fi
  exit 1
}

log_tail() {
  local line
  say "  see: $1"
  while IFS= read -r line; do
    say "  | $line"
  done < <(tail -n 5 "$1" | cut -c1-150)
}

stop() {
  say "STOP: $1"
  finish FAIL
}

# 1. Check the repository, the frozen code, the toolkit, E3 and the data.
checks() {
  local frozen verdict
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f python/sbmc_v1.py ] &&
    [ -f scripts/laptop/f21common.sh ]; } ||
    stop "not in the root of the repository (F21-R3 applied?)"
  # shellcheck source=scripts/laptop/f21common.sh
  . scripts/laptop/f21common.sh
  H_BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null) || stop "cannot read the Git branch"
  [ "$H_BRANCH" = fase-21 ] || stop "branch $H_BRANCH: the procedure runs on fase-21"
  H_COMMIT=$(git rev-parse --short HEAD) || stop "cannot read the Git commit"
  f21_tree_check "commit F21-R3 first (only results/f21/ may have changes)"
  mkdir -p "$OUT" "$V1" "$HOME/sbmc_logs/f21v1" ||
    stop "cannot create the results or logs directory"
  OUT_READY=1
  LOGDIR=$(mktemp -d "$HOME/sbmc_logs/f21v1/$(date +%Y-%m-%d_%H%M%S).XXXXXX") ||
    stop "cannot create a log folder"

  f21_modes_check
  if frozen=$(f21_frozen_check); then
    say "$frozen"
  else
    say "$frozen"
    stop "the solver code is not the frozen code of $FROZEN_TAG (D1): nothing was run"
  fi
  f21_toolkit_check
  f21_python_check
  [ -f "$E3_SUMMARY" ] ||
    stop "E3 missing: $E3_SUMMARY not found; run first: bash scripts/laptop/f21e3.sh \"NOTES\""
  verdict=$(grep -m 1 '^F21E3_VERDICT: ' "$E3_SUMMARY" | cut -d ' ' -f 2)
  [ "$verdict" = PASS ] ||
    stop "E3 not complete: $E3_SUMMARY has F21E3_VERDICT ${verdict:-missing}, not PASS; run$(
      ) first: bash scripts/laptop/f21e3.sh \"NOTES\""
  E3_LINE="E3: PASS ($E3_SUMMARY F21E3_VERDICT: PASS)"
  f21_gset_check G22
  f21_k2000_check
  [ "$(grep -c . "$F18_ROW" 2>/dev/null)" -ge 2 ] ||
    stop "$F18_ROW missing or without rows: the parameters of bSB on G22 (E8, phase 18)"
  DATA_LINE="DATA: PASS (G22 with the SHA-256 of data/gset/SHA256SUMS, K2000 with the SHA-256$(
    ) of data/README.md, the row of bSB of $F18_ROW)"
}

# dt and c0 of the line of sbmc_trajectory equal, as float32, to those of the row.
float32_equal() {
  "$PY" -I -c 'import sys, numpy as np
sys.exit(0 if all(np.float32(a) == np.float32(b) for a, b in zip(sys.argv[1::2], sys.argv[2::2]))
         else 1)' "$@"
}

# The target of an instance in data/best_known.csv (column best_cut).
target_of() {
  "$PY" -I -B -c 'import sys; from pathlib import Path; sys.path.insert(0, "python")
import sbmc_campaign as sc; print(sc.best_known_table(Path("."))[sys.argv[1]])' "$1"
}

# 3. One case; prints its CASE line; returns 1 when it does not pass.
run_case() {
  local case=$1 instance=$2 algo=$3 campaign=$4 method=$5 inst_args=$6 inst_file=$7
  local log="$LOGDIR/$case" lines args row dt c0 steps every line best target check equal=0 kind
  local -a params_cmd inst options
  params_cmd=("$PY" -I python/sbmc_v1.py params --campaign "$campaign" --instance "$instance"
    --method "$method")
  [ -n "$inst_file" ] && params_cmd+=(--instance-file "$inst_file")
  if ! lines=$("${params_cmd[@]}" 2>"$log.params.err"); then
    say "CASE $case: FAIL (sbmc_v1.py params failed)"
    log_tail "$log.params.err"
    return 1
  fi
  args=$(sed -n 's/^ARGS //p' <<<"$lines")
  row=$(sed -n 's/^ROW //p' <<<"$lines")
  dt=$(sed -n 's/^.*dt=\([^ ]*\).*$/\1/p' <<<"$row")
  c0=$(sed -n 's/^.*c0=\([^ ]*\).*$/\1/p' <<<"$row")
  steps=$(sed -n 's/^.*--steps \([0-9]*\).*$/\1/p' <<<"$args")
  if [ -z "$args" ] || [ -z "$dt" ] || [ -z "$c0" ] || [ -z "$steps" ]; then
    say "CASE $case: FAIL (no ARGS or ROW from sbmc_v1.py params: $lines)"
    return 1
  fi
  every=$(((steps + 999) / 1000))
  [ "$every" -ge 1 ] || every=1
  read -r -a inst <<<"$inst_args"
  read -r -a options <<<"$args"
  progress "$case: sbmc_trajectory $inst_args --algo $algo $args"
  if ! line=$("$TRAJ" "${inst[@]}" --algo "$algo" "${options[@]}" --variant c1 --threads 16 \
    --replicas 8 --seed 1 --spins 16 --traj-replicas 4 --every "$every" --hist-bins 40 \
    --out "$V1/$case" 2>"$log.traj.err"); then
    say "CASE $case: FAIL (sbmc_trajectory failed)"
    log_tail "$log.traj.err"
    return 1
  fi
  printf '%s\n' "$line" >"$log.traj.out"
  check=$(sed -n 's/^.* check=\([A-Z]*\).*$/\1/p' <<<"$line")
  best=$(sed -n 's/^.* best_cut=\([-0-9]*\).*$/\1/p' <<<"$line")
  if float32_equal "$(sed -n 's/^.* dt=\([^ ]*\).*$/\1/p' <<<"$line")" "$dt" \
    "$(sed -n 's/^.* c0=\([^ ]*\).*$/\1/p' <<<"$line")" "$c0"; then
    equal=1
  fi
  target=$(target_of "$instance" 2>>"$log.params.err") || target=""
  for kind in traj cut hist; do
    gzip -n -9 -f "$V1/${case}_$kind.csv" || { say "CASE $case: FAIL (gzip of $kind)"; return 1; }
  done
  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' "$case" "$instance" "$algo" "$campaign" \
    "$method" "$args" "$dt" "$c0" "$steps" "$every" "$best" "$target" "${check:-none}" "$equal" \
    >>"$V1/params.csv"
  if [ "$check" = PASS ] && [ "$equal" -eq 1 ] && [ -n "$target" ]; then
    say "CASE $case best_cut=$best target=$target check=PASS params=equal"
    return 0
  fi
  say "CASE $case best_cut=$best target=${target:-none} check=${check:-none}$(
    ) params=$([ "$equal" -eq 1 ] && echo equal || echo differ): FAIL"
  return 1
}

# 4. The analysis and its lines.
analyze_v1() {
  local log="$LOGDIR/analysis.log" rc line
  progress "python/sbmc_v1.py analyze"
  "$PY" -I python/sbmc_v1.py analyze >"$log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ] || ! grep -qx V1_DONE "$log"; then
    say "ANALYSIS: FAIL (exit $rc)"
    log_tail "$log"
    return 1
  fi
  say "ANALYSIS: PASS (exit 0, $(grep -c '^V1 ' "$log") cases, $(grep -c '^V1_QT ' "$log")$(
    ) quality-time plots)"
  while IFS= read -r line; do
    say "$line"
  done < <(grep -E '^V1 |^V1_QT ' "$log")
}

# No file above 5 MB in the outputs of V1 (the limit of the repository).
check_sizes() {
  local big
  big=$(find "$V1" "$OUT" -type f -size +"${MAX_BYTES}"c 2>/dev/null | head -n 3 | paste -sd ' ' -)
  if [ -n "$big" ]; then
    say "SIZES: FAIL (files above 5 MB: $big)"
    return 1
  fi
  return 0
}

trap 'exit 130' INT TERM
if [ "$#" -ne 1 ] || [ -z "${1//[[:space:]]/}" ] ||
  [[ "$1" == *$'\n'* || "$1" == *$'\r'* || "$1" == *"<"* || "$1" == *">"* ]]; then
  echo 'usage: bash scripts/laptop/f21v1.sh "NOTES"' >&2
  exit 2
fi
NOTES=$1

checks
f21_build_cuda
say "$DATA_LINE"
say "$E3_LINE"
[ -x "$TRAJ" ] || stop "$TRAJ missing"
verdict=PASS
rm -f -- "$V1"/*.csv "$V1"/*.csv.gz
printf '%s\n' "case,instance,algo,campaign,method,args,dt,c0,steps,every,best_cut,target,check,$(
  )params_equal" >"$V1/params.csv"
for entry in "${CASES[@]}"; do
  IFS='|' read -r c_case c_instance c_algo c_campaign c_method c_args c_file <<<"$entry"
  run_case "$c_case" "$c_instance" "$c_algo" "$c_campaign" "$c_method" "$c_args" "$c_file" ||
    verdict=FAIL
done
analyze_v1 || verdict=FAIL
check_sizes || verdict=FAIL
f21_check_git_status || verdict=FAIL
finish "$verdict"
