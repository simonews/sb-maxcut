#!/usr/bin/env bash
# F21-R3: every campaign of phase 21, one after the other, with the same NOTES: f21e2.sh (D12, E2),
# f21e3.sh (E3), f21e4.sh (E4) and f21v1.sh (V1). Kaggle is separate.
# Run it in WSL from the branch fase-21, after the commit of F21-R3, with driver 621.47, the
# charger plugged in and the Performance profile of Windows, and keep its output:
#   bash scripts/laptop/f21all.sh "NOTES" 2>&1 | tee ~/f21all_$(date +%Y%m%d_%H%M).log
#   bash scripts/laptop/f21all.sh "NOTES" --force     (runs every stage again)
# NOTES: one line, without < or >, passed to every stage.
#
# 1. Pre-flight, once (functions of scripts/laptop/f21common.sh): branch fase-21, tree clean outside
#    results/f21/, FROZEN, toolkit (nvcc V13.4.92), driver 621.47, power limit 55 W or more. Each
#    stage repeats its own checks.
# 2. Keep Windows awake for the whole run: a child powershell.exe calls
#    SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) and waits; it is stopped at the
#    exit. Without powershell.exe a line KEEP_AWAKE: INFO says so and the run goes on. It does
#    not prevent the sleep when the lid is closed: keep the lid open (or set the lid action of
#    Windows to "Do nothing" on AC power).
# 3. The stages in order: f21e2 (results/f21/r1/summary.txt), f21e3 (r2), f21e4 (r3), f21v1 (r4).
#    A stage is skipped (SKIP) when its summary has the verdict PASS and the commit of its header
#    (short or long) is HEAD; --force runs every stage (each one resumes by itself). The run
#    stops at the first stage that exits with a status other than 0: exit 1, or 130 when the
#    stage was interrupted (Ctrl+C, which reaches the stage and this script; the summary is
#    written after the stage has exited, also when Ctrl+C comes between two stages).
# 4. results/f21/all_summary.txt, also on stdout: the header (date, commit, NOTES), KEEP_AWAKE,
#    one line "STAGE <name> PASS|SKIP|FAIL|INTERRUPTED <seconds> <summary>" per stage run or
#    skipped ("INTERRUPTED: outside a stage" for a Ctrl+C before or between the stages),
#    F21ALL_VERDICT (PASS, FAIL or INTERRUPTED) with the total time.
# Exit 0 PASS, 1 FAIL or STOP, 2 usage, 130 interrupt.
#
# Estimated duration of the chain, about 12.5 to 13 h: E2 4.6 h, E3 5.4 h, E4 2.3 to 2.6 h, V1 0.1
# h, plus one build of the cuda preset with ctest (10 to 25 min) at the first stage; the stages
# that are already PASS on HEAD are skipped. Logs of every stage in ~/sbmc_logs/<stage>/, of the
# pre-flight in ~/sbmc_logs/f21all/.
# F21ALL_POWER_SMI and F21ALL_POWERSHELL are for tests in a sandbox only.
set -uo pipefail
export LC_ALL=C

OUT=results/f21
POWER_SMI="${F21ALL_POWER_SMI:-/mnt/c/Windows/system32/nvidia-smi.exe}"
POWERSHELL="${F21ALL_POWERSHELL:-}"
STAGES=("f21e2 r1" "f21e3 r2" "f21e4 r3" "f21v1 r4")

SUMMARY=()
OUT_READY=0
LOGDIR=""
START=$SECONDS
H_DATE=$(date -u +%Y-%m-%dT%H:%M:%SZ)
H_COMMIT=unknown
NOTES=""
FORCE=0
AWAKE_PID=""
IN_STAGE=0
INTERRUPTED=0

say() {
  SUMMARY+=("$*")
}

progress() {
  printf '... %s\n' "$*" >&2
}

emit_summary() {
  local header
  header=$(printf 'F21ALL %s commit=%s NOTES=%s' "$H_DATE" "$H_COMMIT" "$NOTES")
  if [ "$OUT_READY" -eq 1 ]; then
    printf '%s\n' "$header" "${SUMMARY[@]}" >"$OUT/all_summary.txt" || return 1
  fi
  printf '%s\n' "$header" "${SUMMARY[@]}"
}

stop_awake() {
  if [ -n "$AWAKE_PID" ]; then
    kill "$AWAKE_PID" 2>/dev/null
    wait "$AWAKE_PID" 2>/dev/null
    AWAKE_PID=""
  fi
}

finish() {
  local verdict="$1" status="$2"
  stop_awake
  say "F21ALL_VERDICT: $verdict (total $((SECONDS - START)) s)"
  emit_summary || exit 1
  exit "$status"
}

stop() {
  say "STOP: $1"
  finish FAIL 1
}

# Ctrl+C or TERM. During a stage bash runs the trap only after the stage has exited (with 130, its
# own trap), and stage() writes the INTERRUPTED line; outside a stage the run ends here.
# shellcheck disable=SC2317  # run by the trap of INT and TERM
on_interrupt() {
  INTERRUPTED=1
  if [ "$IN_STAGE" -eq 0 ]; then
    say "INTERRUPTED: outside a stage"
    finish INTERRUPTED 130
  fi
}

# 1. The checks shared with the stages, once.
preflight() {
  local frozen branch
  { [ -f CMakePresets.json ] && [ -e .git ] && [ -f scripts/laptop/f21common.sh ]; } ||
    stop "not in the root of the repository (F21-R3 applied?)"
  # shellcheck source=scripts/laptop/f21common.sh
  . scripts/laptop/f21common.sh
  branch=$(git rev-parse --abbrev-ref HEAD 2>/dev/null) || stop "cannot read the Git branch"
  [ "$branch" = fase-21 ] || stop "branch $branch: the procedure runs on fase-21"
  H_COMMIT=$(git rev-parse --short HEAD) || stop "cannot read the Git commit"
  f21_tree_check "commit F21-R3 first (only results/f21/ may have changes)"
  mkdir -p "$OUT" "$HOME/sbmc_logs/f21all" || stop "cannot create the results or logs directory"
  OUT_READY=1
  LOGDIR=$(mktemp -d "$HOME/sbmc_logs/f21all/$(date +%Y-%m-%d_%H%M%S).XXXXXX") ||
    stop "cannot create a log folder"
  frozen=$(f21_frozen_check) || stop "the solver code is not the frozen code ($frozen)"
  f21_toolkit_check
  f21_driver_check
  f21_power_check
  say "PREFLIGHT: PASS (branch fase-21, frozen ${frozen#FROZEN: PASS }, nvcc $NVCC_BUILD," \
    "driver $H_DRIVER, power limit $H_POWER)"
}

# 2. Keep Windows awake: SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) =
# SetThreadExecutionState(0x80000001) in a child powershell.exe (the command encoded in UTF-16LE
# and base64 for -EncodedCommand, so that no quoting crosses the Windows command line).
keep_awake() {
  local shell=$POWERSHELL script encoded
  if [ -z "$shell" ]; then
    shell=$(command -v powershell.exe 2>/dev/null) ||
      shell=/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe
  fi
  if [ ! -x "$shell" ]; then
    say "KEEP_AWAKE: INFO (powershell.exe not found: Windows may sleep during the run)"
    return
  fi
  script=$(cat <<'PS'
$m = '[DllImport("kernel32.dll")] public static extern uint ' +
  'SetThreadExecutionState(uint esFlags);'
$t = Add-Type -PassThru -Name Awake -Namespace F21 -MemberDefinition $m
[void]$t::SetThreadExecutionState([uint32]2147483649)
while ($true) { Start-Sleep -Seconds 60 }
PS
)
  if ! encoded=$(printf '%s' "$script" | iconv -f UTF-8 -t UTF-16LE | base64 -w 0); then
    say "KEEP_AWAKE: INFO (cannot encode the command for powershell.exe: Windows may sleep)"
    return
  fi
  "$shell" -NoProfile -NonInteractive -EncodedCommand "$encoded" >"$LOGDIR/keep_awake.log" 2>&1 &
  AWAKE_PID=$!
  sleep 1
  if kill -0 "$AWAKE_PID" 2>/dev/null; then
    say "KEEP_AWAKE: PASS (powershell.exe pid $AWAKE_PID, ES_CONTINUOUS | ES_SYSTEM_REQUIRED;" \
      "the lid must stay open)"
  else
    AWAKE_PID=""
    say "KEEP_AWAKE: INFO (powershell.exe exited at once, see $LOGDIR/keep_awake.log: Windows" \
      "may sleep during the run)"
  fi
}

# 3. One stage: SKIP when its summary is PASS on HEAD (unless --force), else run it.
stage() {
  local name=$1 folder=$2 summary verdict commit head start rc
  summary="$OUT/$folder/summary.txt"
  head=$(git rev-parse HEAD) || stop "cannot read HEAD"
  read -r verdict commit <<<"$(f21_summary_verdict "$summary")"
  if [ "$FORCE" -eq 0 ] && [ "$verdict" = PASS ] && [ "$commit" != - ] &&
    [ "${head#"$commit"}" != "$head" ]; then
    say "STAGE $name SKIP 0 $summary"
    return 0
  fi
  progress "stage $name: bash scripts/laptop/$name.sh"
  start=$SECONDS
  IN_STAGE=1
  bash "scripts/laptop/$name.sh" "$NOTES"
  rc=$?
  IN_STAGE=0
  if [ "$rc" -eq 130 ] || [ "$INTERRUPTED" -eq 1 ]; then
    say "STAGE $name INTERRUPTED $((SECONDS - start)) $summary (exit $rc)"
    finish INTERRUPTED 130
  fi
  if [ "$rc" -eq 0 ]; then
    say "STAGE $name PASS $((SECONDS - start)) $summary"
    return 0
  fi
  say "STAGE $name FAIL $((SECONDS - start)) $summary (exit $rc)"
  finish FAIL 1
}

trap on_interrupt INT TERM
trap 'stop_awake' EXIT
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ] || { [ "$#" -eq 2 ] && [ "$2" != --force ]; } ||
  [ -z "${1//[[:space:]]/}" ] ||
  [[ "$1" == *$'\n'* || "$1" == *$'\r'* || "$1" == *"<"* || "$1" == *">"* ]]; then
  echo 'usage: bash scripts/laptop/f21all.sh "NOTES" [--force]' >&2
  exit 2
fi
NOTES=$1
[ "$#" -eq 2 ] && FORCE=1

preflight
keep_awake
for entry in "${STAGES[@]}"; do
  read -r stage_name stage_folder <<<"$entry"
  stage "$stage_name" "$stage_folder"
done
finish PASS 0
