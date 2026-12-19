# shellcheck shell=bash
# Shared by the scripts of phase 21 (D1: the solver code is the tag fase-20, frozen). Sourced,
# not run: . scripts/laptop/f21common.sh, from the root of the repository.
#
# f21_frozen_check prints one line on stdout and returns 0 or 1:
#   FROZEN: PASS base=<short sha of the frozen commit> head=<short sha of HEAD> added=<files or ->
#   FROZEN: FAIL <reason>
# It checks that
#   1. the tag fase-20 exists and resolves to the frozen commit;
#   2. HEAD is that commit or descends from it;
#   3. between the frozen commit and HEAD, src include cmake third_party CMakeLists.txt
#      CMakePresets.json and apps contain only added files under apps/ (A) and a modified
#      apps/CMakeLists.txt (M): nothing else is added, modified, deleted or renamed there;
#   4. the working tree has no change, staged, unstaged or untracked, on those paths.
# For the tests in a sandbox repository F21_FROZEN_COMMIT replaces the frozen commit (the tag
# fase-20 of that repository must point to it).

FROZEN_TAG=fase-20
FROZEN_COMMIT=c390d4a27c9517b68abcda0850ae982540bd0d62
FROZEN_PATHS=(src include cmake third_party CMakeLists.txt CMakePresets.json apps)

f21_frozen_check() {
  local commit=${F21_FROZEN_COMMIT:-$FROZEN_COMMIT} tagged head base short
  local status path line bad=() added=() entries
  base=${commit:0:7}
  if ! tagged=$(git rev-parse -q --verify "refs/tags/$FROZEN_TAG^{commit}" 2>/dev/null) ||
    [ -z "$tagged" ]; then
    echo "FROZEN: FAIL tag $FROZEN_TAG not found"
    return 1
  fi
  if [ "$tagged" != "$commit" ]; then
    echo "FROZEN: FAIL tag $FROZEN_TAG points to ${tagged:0:7}, expected $base"
    return 1
  fi
  if ! head=$(git rev-parse HEAD 2>/dev/null); then
    echo "FROZEN: FAIL cannot read HEAD"
    return 1
  fi
  short=${head:0:7}
  if ! git merge-base --is-ancestor "$commit" HEAD 2>/dev/null; then
    echo "FROZEN: FAIL HEAD $short does not descend from $base ($FROZEN_TAG)"
    return 1
  fi
  if ! entries=$(git -c core.quotepath=off diff --name-status --no-renames "$commit..HEAD" \
    -- "${FROZEN_PATHS[@]}" 2>/dev/null); then
    echo "FROZEN: FAIL git diff $base..HEAD failed"
    return 1
  fi
  while IFS=$'\t' read -r status path; do
    [ -n "$status" ] || continue
    if [ "$status" = A ] && [[ "$path" == apps/* ]]; then
      added+=("$path")
    elif [ "$status" = M ] && [ "$path" = apps/CMakeLists.txt ]; then
      :
    else
      bad+=("$status $path")
    fi
  done <<<"$entries"
  if [ "${#bad[@]}" -gt 0 ]; then
    line=$(printf '%s\n' "${bad[@]:0:3}" | paste -sd ',' -)
    echo "FROZEN: FAIL $base..$short changes the frozen code (${#bad[@]}): ${line//,/, }"
    return 1
  fi
  if ! entries=$(git status --porcelain --no-renames --untracked-files=all \
    -- "${FROZEN_PATHS[@]}" 2>/dev/null); then
    echo "FROZEN: FAIL git status failed"
    return 1
  fi
  if [ -n "$entries" ]; then
    line=$(printf '%s\n' "$entries" | head -n 3 | cut -c1-100 | paste -sd ',' -)
    echo "FROZEN: FAIL uncommitted changes in the frozen paths: ${line//,/, }"
    return 1
  fi
  line=-
  if [ "${#added[@]}" -gt 0 ]; then
    line=$(printf '%s\n' "${added[@]}" | paste -sd ',' -)
  fi
  echo "FROZEN: PASS base=$base head=$short added=$line"
}
