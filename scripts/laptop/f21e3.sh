#!/usr/bin/env bash
# F21-R2: E3 of phase 21 on the frozen code of the tag fase-20 (campaign f21_e3): dSB against SA
# with every variant, on G1, G11, G14, G22, G43, G48, G55, G63, G70, G81 and K2000.
# Run it after scripts/laptop/f21e2.sh (D12), in the same session or later, without committing the
# results of f21e2.sh first if you prefer (changes under results/f21/ are allowed). In WSL from the
# branch fase-21, after the commit of F21-R2, with driver 621.47, the charger plugged in and the
# Performance profile of Windows (the power limit must be 55 W or more):
#   bash scripts/laptop/f21e3.sh "NOTES"
# NOTES: one line, without < or >, for the campaign log and the summary.
#
# Steps (a STOP ends the run, nothing is built or measured after it):
#  1. Checks: branch fase-21; tree clean outside results/f21/; no tracked non-.sh file with mode
#     100755; FROZEN (f21_frozen_check of scripts/laptop/f21common.sh); CMakeUserPresets.json with
#     nvcc V13.4.92; driver 621.47; power limit 55 W or more; .venv with NumPy and matplotlib;
#     G1, G11, G14, G22, G43, G48, G55, G63, G70, G81 in data/gset with the SHA-256 of
#     data/gset/SHA256SUMS; data/raw/k2000/WK2000_1.rud with the SHA-256 of data/README.md (else:
#     bash scripts/fetch_data.sh --k2000); results/f07/e2/selected.csv; D12 complete:
#     results/f21/r1/summary.txt with "F21E2_VERDICT: PASS" and results/f21/e2/selected.csv with
#     the rows of dsb and sa for G22, G43, G48, G55, G63, G70, G81 (else: bash
#     scripts/laptop/f21e2.sh "NOTES" first).
#  2. Build of the cuda preset and ctest 76/76 (f21_build_cuda of f21common.sh): reused when
#     results/f21/build_summary.txt has the fingerprint of the code (git ls-tree -r HEAD without
#     results/), so a commit of results alone does not build again.
#  3. Dry run of bench/configs/f21_e3.toml: 395 configurations minus those of the methods that
#     E2 left without a selection (the "skip:" lines, listed in the summary), or a STOP; the
#     status estimate goes to the log.
#  4. The campaign (python/sbmc_campaign.py run), resumable: after Ctrl+C (exit 130) or a
#     failure, the same command continues with the missing configurations.
#  5. python/sbmc_e3.py analyze bench/configs/f21_e3.toml.
#  6. The summary on stdout and in results/f21/r2/summary.txt: header, MODES, FROZEN, BUILD,
#     DATA, D12, DRY_RUN, CAMPAIGN, ANALYSIS, EQUAL (the E3_EQUAL lines with equal=1 over all of
#     them), the E3 lines of the common level (one per instance), GIT_STATUS and F21E3_VERDICT.
# PASS: the checks, the build, the complete campaign, the analysis with exit 0, every E3_EQUAL
# with equal=1 and no change in git outside results/f21/.
# Exit 0 PASS, 1 FAIL or STOP, 2 usage, 130 interrupt.
#
# Estimated duration: about 5.4 h of solver time for the campaign with the gains of G8 over C2
# per replica measured in F20-R2 at R 4096 (see bench/configs/f21_e3.toml), plus the start of
# 395 processes, the build when the code changed and a few minutes for the analysis.
# Full logs: ~/sbmc_logs/f21e3/<date and time>/, one folder per launch. Campaign: results/f21/e3.
# What goes to git afterwards (on fase-21, one commit, with the results of f21e2.sh if they are
# not committed yet): results/f21/build_summary.txt, results/f21/r2/ and, of results/f21/e3/,
#   e3_summary.csv e3_tts.csv e3_ratios.csv e3_variants.csv e3_tts_r.csv quality_equal_time.csv
#   instances.csv campaign.log raw_manifest.sha256 and plots/
# for example: git add results/f21/build_summary.txt results/f21/r2 && (cd results/f21/e3 && \
#   git add ./*.csv campaign.log raw_manifest.sha256 plots). raw/ (the replica files) is ignored
#   by .gitignore and stays out.
# F21E3_PY and F21E3_POWER_SMI are for tests in a sandbox only.
set -uo pipefail
export LC_ALL=C

OUT=results/f21/r2
CAMPAIGN_OUT=results/f21/e3
CONFIG=bench/configs/f21_e3.toml
PY="${F21E3_PY:-.venv/bin/python}"
POWER_SMI="${F21E3_POWER_SMI:-/mnt/c/Windows/system32/nvidia-smi.exe}"
FULL_CONFIGS=395
EXPECTED_CONFIGS=$FULL_CONFIGS
GSET_FILES=(G1 G11 G14 G22 G43 G48 G55 G63 G70 G81)
K2000=data/raw/k2000/WK2000_1.rud
F07_SELECTED=results/f07/e2/selected.csv
D12_SUMMARY=results/f21/r1/summary.txt
D12_SELECTED=results/f21/e2/selected.csv
D12_INSTANCES=(G22 G43 G48 G55 G63 G70 G81)
D12_COMMAND='bash scripts/laptop/f21e2.sh "NOTES"'

SUMMARY=()
OUT_READY=0
LOGDIR=""
START=$SECONDS
H_BRANCH=unknown
H_COMMIT=unknown
H_GPU=unknown
H_DRIVER=unknown
H_POWER=unknown
H_DATE=$(date -u +%Y-%m-%dT%H:%M:%SZ)
NOTES=""
DATA_LINE=""
D12_LINE=""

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
  header=$(printf 'F21E3 %s branch=%s commit=%s gpu="%s" driver=%s power_limit=%s NOTES=%s' \
    "$H_DATE" "$H_BRANCH" "$H_COMMIT" "$H_GPU" "$H_DRIVER" "$H_POWER" "$NOTES")
  for line in "${SUMMARY[@]}"; do
    if [[ "$line" == F21E3_VERDICT:* ]]; then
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
  say "F21E3_VERDICT: $verdict (total $elapsed s; full logs: ${LOGDIR:-not started})"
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

# The SHA-256 of K2000 in the table of data/README.md (the first SHA-256 row after "## K2000").
k2000_expected() {
  awk '/^## K2000/ { k = 1; next } /^## / { k = 0 }
       k && /^\| SHA-256/ { gsub(/[`| ]/, "", $0); sub(/^SHA-256/, "", $0); print; exit }' \
    data/README.md
}

# D12 complete: the verdict of f21e2.sh and the rows of results/f21/e2/selected.csv. Sets D12_LINE
# or stops with the command to run first.
d12_check() {
  local verdict name method missing=() rows
  [ -f "$D12_SUMMARY" ] ||
    stop "D12 missing: $D12_SUMMARY not found; run first: $D12_COMMAND"
  verdict=$(grep -m 1 '^F21E2_VERDICT: ' "$D12_SUMMARY" | cut -d ' ' -f 2)
  [ "$verdict" = PASS ] ||
    stop "D12 not complete: $D12_SUMMARY has F21E2_VERDICT ${verdict:-missing}, not PASS;$(
      ) run first: $D12_COMMAND"
  [ -s "$D12_SELECTED" ] ||
    stop "D12 missing: $D12_SELECTED not found; run first: $D12_COMMAND"
  for name in "${D12_INSTANCES[@]}"; do
    for method in dsb sa; do
      awk -F , -v i="$name" -v m="$method" \
        'NR > 1 && $2 == i && $3 == m { found = 1 } END { exit !found }' "$D12_SELECTED" ||
        missing+=("$name/$method")
    done
  done
  if [ "${#missing[@]}" -gt 0 ]; then
    stop "D12 not complete: $D12_SELECTED has no row for ${missing[*]}; run first: $D12_COMMAND"
  fi
  rows=$(awk 'NR > 1 && $0 != ""' "$D12_SELECTED" | grep -c .)
  D12_LINE="D12: PASS ($D12_SUMMARY F21E2_VERDICT: PASS, $rows rows in $D12_SELECTED with dsb$(
    ) and sa for ${#D12_INSTANCES[@]} instances)"
}

# 1. Check the repository, the frozen code, the toolkit, the driver, the power, the data and D12.
checks() {
  local name expected actual frozen
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f "$CONFIG" ] &&
    [ -f scripts/laptop/f21common.sh ]; } ||
    stop "not in the root of the repository (F21-R2 applied?)"
  # shellcheck source=scripts/laptop/f21common.sh
  . scripts/laptop/f21common.sh
  H_BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null) || stop "cannot read the Git branch"
  [ "$H_BRANCH" = fase-21 ] || stop "branch $H_BRANCH: the procedure runs on fase-21"
  H_COMMIT=$(git rev-parse --short HEAD) || stop "cannot read the Git commit"
  f21_tree_check "commit F21-R2 first (only results/f21/ may have changes)"
  mkdir -p "$OUT" "$HOME/sbmc_logs/f21e3" || stop "cannot create the results or logs directory"
  OUT_READY=1
  LOGDIR=$(mktemp -d "$HOME/sbmc_logs/f21e3/$(date +%Y-%m-%d_%H%M%S).XXXXXX") ||
    stop "cannot create a log folder"

  f21_modes_check
  if frozen=$(f21_frozen_check); then
    say "$frozen"
  else
    say "$frozen"
    stop "the solver code is not the frozen code of $FROZEN_TAG (D1): nothing was run"
  fi
  f21_toolkit_check
  f21_driver_check
  f21_power_check
  env | grep '^OMP_' >"$LOGDIR/env.log" || true

  "$PY" -I -c 'import numpy, matplotlib' >"$LOGDIR/python.log" 2>&1 ||
    stop "NumPy or matplotlib missing in .venv: run scripts/setup_python.sh"
  [ -f data/gset/SHA256SUMS ] || stop "data/gset/SHA256SUMS missing"
  for name in "${GSET_FILES[@]}"; do
    [ -f "data/gset/$name" ] || stop "data/gset/$name missing (it is in git: check the checkout)"
    expected=$(awk -v n="$name" '$2 == n { print $1 }' data/gset/SHA256SUMS)
    [ -n "$expected" ] || stop "data/gset/SHA256SUMS has no line for $name"
    actual=$(sha256sum -- "data/gset/$name" | cut -d ' ' -f 1)
    [ "$actual" = "$expected" ] ||
      stop "data/gset/$name has SHA-256 ${actual:0:12}, expected ${expected:0:12}"
  done
  expected=$(k2000_expected)
  [[ "$expected" =~ ^[0-9a-f]{64}$ ]] || stop "no SHA-256 of K2000 in data/README.md"
  [ -f "$K2000" ] || stop "$K2000 missing: run bash scripts/fetch_data.sh --k2000"
  actual=$(sha256sum -- "$K2000" | cut -d ' ' -f 1)
  [ "$actual" = "$expected" ] ||
    stop "$K2000 has SHA-256 ${actual:0:12}, expected ${expected:0:12}: run bash$(
      ) scripts/fetch_data.sh --k2000"
  [ -s "$F07_SELECTED" ] || stop "$F07_SELECTED missing: the selections of G1, G11, G14, K2000"
  DATA_LINE="DATA: PASS (${#GSET_FILES[@]} G-set files of data/gset with the SHA-256 of$(
    ) data/gset/SHA256SUMS, K2000 with the SHA-256 of data/README.md)"
  d12_check
}

# The configurations that the skipped methods would have had: one per step of a table (or one
# for "selected") times the values of replicas. Prints "<total> <instance>/<method>/<n> ...".
# Only the lines "skip: instance <i>, method <m>: no selection in <file>" are read: a dry run
# after an interruption also prints "skip: <command>" for every complete configuration.
skipped_configs() {
  "$PY" -I -B - "$CONFIG" "$1" <<'PY'
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path("python").resolve()))
import sbmc_campaign as sc

try:
    campaign = sc.load_campaign(Path.cwd() / sys.argv[1])
    methods = {m.id: m for m in campaign.methods}
    total, items = 0, []
    pattern = re.compile(r"^skip: instance (\S+), method (\S+): no selection in ")
    for line in Path(sys.argv[2]).read_text(encoding="utf-8").splitlines():
        if not line.startswith("skip: instance "):
            continue
        match = pattern.match(line)
        if match is None or match.group(2) not in methods:
            raise ValueError(f"unexpected line: {line}")
        instance, method = match.group(1), methods[match.group(2)]
        steps = method.steps_of(instance)
        count = (1 if method.steps is None else len(steps or ())) * max(1, len(method.replicas))
        total += count
        items.append(f"{instance}/{method.id}/{count}")
    print(total, *items)
except (sc.UsageError, sc.DataError, OSError, ValueError) as error:
    print(error, file=sys.stderr)
    sys.exit(1)
PY
}

# 3. The dry run lists the configurations: 395 minus those of the methods without a selection.
# A configuration is a line "run: <command>" or, when it is already complete (a resumed
# campaign), "skip: <command>"; the lines "skip: instance ..." are the methods without a
# selection.
dry_run() {
  local log="$LOGDIR/dry_run.log" runs skips dropped estimate items listing
  progress "dry run of $CONFIG"
  if ! "$PY" -I python/sbmc_campaign.py run "$CONFIG" --notes "$NOTES" --dry-run \
    >"$log" 2>"$LOGDIR/dry_run.err"; then
    say "DRY_RUN: FAIL (the dry run of $CONFIG failed)"
    log_tail "$LOGDIR/dry_run.err"
    stop "the dry run failed"
  fi
  skips=$(grep -c '^skip: instance ' "$log")
  runs=$(($(grep -cE '^(run|skip): ' "$log") - skips))
  if ! items=$(skipped_configs "$log" 2>"$LOGDIR/skipped.err"); then
    say "DRY_RUN: FAIL (cannot count the configurations of the skipped methods)"
    log_tail "$LOGDIR/skipped.err"
    stop "the dry run has skip lines that cannot be counted (see $log)"
  fi
  read -r dropped listing <<<"$items"
  EXPECTED_CONFIGS=$((FULL_CONFIGS - dropped))
  if [ "$runs" -ne "$EXPECTED_CONFIGS" ]; then
    say "DRY_RUN: FAIL ($runs configurations, expected $FULL_CONFIGS - $dropped =" \
      "$EXPECTED_CONFIGS)"
    stop "the dry run does not list $EXPECTED_CONFIGS configurations (see $log)"
  fi
  if [ "$skips" -eq 0 ]; then
    say "DRY_RUN: PASS ($runs configurations)"
  else
    say "DRY_RUN: PASS ($runs configurations = $FULL_CONFIGS - $dropped of $skips methods" \
      "without a selection: ${listing:-})"
  fi
  if "$PY" -I python/sbmc_campaign.py status "$CONFIG" >"$LOGDIR/status_before.log" 2>&1; then
    estimate=$(sed -n 's/^STATUS_TOTAL .*estimated_remaining_s=\([0-9.]*\).*/\1/p' \
      "$LOGDIR/status_before.log")
    progress "status estimate of the remaining time: ${estimate:-unknown} s (see status_before.log)"
  fi
}

# 5. The analysis and its lines for the summary: EQUAL and the E3 lines of the common level.
analyze_e3() {
  local log="$LOGDIR/analysis.log" rc line e3_lines comparisons equal instance ok=1
  local -a instances=() common=()
  progress "analyze $CONFIG"
  "$PY" -I python/sbmc_e3.py analyze "$CONFIG" 2>&1 | tee "$log" >&2
  rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then
    say "ANALYSIS: FAIL (exit $rc)"
    log_tail "$log"
    return 1
  fi
  e3_lines=$(grep -c '^E3 ' "$log")
  comparisons=$(grep -c '^E3_EQUAL ' "$log")
  equal=$(grep -cE '^E3_EQUAL .* equal=1$' "$log")
  if [ "$e3_lines" -eq 0 ] || ! grep -qx E3_DONE "$log"; then
    say "ANALYSIS: FAIL (exit 0, $e3_lines E3 lines, E3_DONE $(grep -cx E3_DONE "$log"), see $log)"
    ok=0
  else
    say "ANALYSIS: PASS (exit 0, $e3_lines E3 lines, $comparisons E3_EQUAL lines)"
  fi
  if [ "$comparisons" -gt 0 ] && [ "$equal" -eq "$comparisons" ]; then
    say "EQUAL $equal/$comparisons"
  else
    say "EQUAL $equal/$comparisons: FAIL (every comparison of replicas must give equal=1; see" \
      "$CAMPAIGN_OUT/e3_variants.csv)"
    while IFS= read -r line; do
      say "  | $line"
    done < <(grep -E '^E3_EQUAL .* equal=0$' "$log" | head -n 10)
    ok=0
  fi
  while IFS= read -r line; do
    instance=$(cut -d ' ' -f 2 <<<"$line")
    [[ " ${instances[*]} " == *" $instance "* ]] || instances+=("$instance")
    if [[ "$line" == *" common=1" ]]; then
      common+=("$instance")
      say "$line"
    fi
  done < <(grep '^E3 ' "$log")
  for instance in "${instances[@]}"; do
    [[ " ${common[*]} " == *" $instance "* ]] ||
      say "E3 $instance common level: none (sa_best and dsb_best never both defined)"
  done
  [ "$ok" -eq 1 ]
}

trap 'exit 130' INT TERM
if [ "$#" -ne 1 ] || [ -z "${1//[[:space:]]/}" ] ||
  [[ "$1" == *$'\n'* || "$1" == *$'\r'* || "$1" == *"<"* || "$1" == *">"* ]]; then
  echo 'usage: bash scripts/laptop/f21e3.sh "NOTES"' >&2
  exit 2
fi
NOTES=$1

# 2 and 4 are f21_build_cuda and f21_run_campaign of scripts/laptop/f21common.sh.
checks
f21_build_cuda
say "$DATA_LINE"
say "$D12_LINE"
dry_run
verdict=PASS
if ! f21_run_campaign; then
  f21_campaign_status || true
  finish FAIL
fi
if f21_campaign_status; then
  analyze_e3 || verdict=FAIL
else
  verdict=FAIL
fi
f21_check_git_status || verdict=FAIL
finish "$verdict"
