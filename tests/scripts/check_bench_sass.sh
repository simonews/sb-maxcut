#!/usr/bin/env bash
# Checks that the compute kernels of sbmc_bench execute the instructions they measure.
#
# Usage: tests/scripts/check_bench_sass.sh <cuobjdump> <sbmc_bench> <architecture>...
#
# For every architecture of the build (75, 89; a suffix such as -real is ignored), the SASS of
# sbmc_bench printed by cuobjdump -sass must hold, in the kernel named in the first column, at
# least one instruction with the opcode of the second column:
#   ffma_kernel  FFMA      dp4a_kernel  IDP.4A    popc_kernel  POPC
#   imma_kernel  IMMA      hmma_kernel  HMMA
# (an opcode matches with or without modifiers: IMMA.16816.S8.S8 is IMMA). Prints one line per
# architecture and kernel, "SASS sm_<arch> <kernel> <opcode>: PASS|FAIL (<count>)", then
# "SASS_VERDICT: PASS|FAIL". Exit codes: 0 passed; 1 a FAIL, a missing executable or a failure of
# cuobjdump; 77 cuobjdump is not executable (registered in CTest as SKIP_RETURN_CODE).
set -euo pipefail

if (($# < 3)); then
  echo "Usage: tests/scripts/check_bench_sass.sh <cuobjdump> <sbmc_bench> <architecture>..." >&2
  exit 1
fi
cuobjdump="$1"
executable="$2"
shift 2

if [[ ! -x "${cuobjdump}" ]]; then
  echo "SKIP: cuobjdump not found or not executable: ${cuobjdump}"
  exit 77
fi
if [[ ! -f "${executable}" ]]; then
  echo "FAIL: ${executable} not found"
  echo "SASS_VERDICT: FAIL"
  exit 1
fi
if ! sass="$("${cuobjdump}" -sass "${executable}" 2>&1)"; then
  echo "FAIL: cuobjdump -sass ${executable} failed: ${sass%%$'\n'*}"
  echo "SASS_VERDICT: FAIL"
  exit 1
fi

# count ARCH KERNEL OPCODE: the instructions with OPCODE in the functions whose name contains
# KERNEL, in the code for sm_ARCH.
count() {
  awk -v arch="sm_$1" -v kernel="$2" -v opcode="$3" '
    BEGIN {
      pattern = opcode
      gsub(/\./, "\\.", pattern)
      pattern = "[[:space:]]" pattern "([.[:space:]]|;)"
      n = 0
    }
    /code for sm_[0-9]+/ {
      match($0, /sm_[0-9]+/)
      current_arch = substr($0, RSTART, RLENGTH)
      function_name = ""
      next
    }
    /Function :/ { function_name = $NF; next }
    current_arch == arch && index(function_name, kernel) > 0 && $0 ~ pattern { n++ }
    END { print n }' <<<"${sass}"
}

status=0
for raw_arch in "$@"; do
  arch="${raw_arch%%-*}"
  for pair in ffma_kernel:FFMA dp4a_kernel:IDP.4A popc_kernel:POPC imma_kernel:IMMA \
    hmma_kernel:HMMA; do
    kernel="${pair%%:*}"
    opcode="${pair#*:}"
    found="$(count "${arch}" "${kernel}" "${opcode}")"
    if ((found > 0)); then
      echo "SASS sm_${arch} ${kernel} ${opcode}: PASS (${found})"
    else
      echo "SASS sm_${arch} ${kernel} ${opcode}: FAIL (${found})"
      status=1
    fi
  done
done
if ((status == 0)); then
  echo "SASS_VERDICT: PASS"
else
  echo "SASS_VERDICT: FAIL"
fi
exit "${status}"
