#!/usr/bin/env bash
# Install the requested NCCL wheel in the existing CUDA toolkit venv and verify its layout.
# Run from the repository root after setup_cuda_pypi.sh. Repeated installs reuse the wheel.
set -euo pipefail

die() {
  printf 'setup_nccl_pypi.sh: %s\n' "$*" >&2
  exit 1
}

version=2.28.9
case $# in
  0) ;;
  1)
    [[ $1 == --help ]] || die "expected --help or --version X.Y.Z"
    echo "usage: scripts/setup_nccl_pypi.sh [--version X.Y.Z] (default $version)"
    exit 0 ;;
  2)
    [[ $1 == --version && $2 =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "expected --version X.Y.Z"
    version=$2 ;;
  *) die "expected --help or --version X.Y.Z" ;;
esac

paths=$(python3 -I - <<'PY'
import json
from pathlib import Path
try:
    vendor = json.loads(Path("CMakeUserPresets.json").read_text(encoding="utf-8"))["vendor"]["sbmc"]
    for key in ("venv", "toolkit-root"):
        path = vendor[key]
        if not isinstance(path, str) or not path or "\n" in path:
            raise ValueError(f"invalid {key}")
        print(path)
except (OSError, KeyError, TypeError, ValueError) as error:
    raise SystemExit(f"cannot read vendor.sbmc: {error}")
PY
) || die "run scripts/setup_cuda_pypi.sh first"
python=${paths%%$'\n'*}/bin/python
toolkit=${paths#*$'\n'}
[[ -x $python && -d $toolkit ]] || die "missing toolkit or venv: run scripts/setup_cuda_pypi.sh"
root=$(cd "$toolkit/.." && pwd)/nccl || die "cannot resolve NCCL location"
"$python" -m pip install --no-input --disable-pip-version-check "nvidia-nccl-cu13==$version" ||
  die "pip could not install NCCL $version"
[[ -f $root/include/nccl.h && -f $root/lib/libnccl.so.2 ]] || die "incomplete NCCL in $root"
actual=$(awk '$1 == "#define" { d[$2]=$3 }
  END { print d["NCCL_MAJOR"] "." d["NCCL_MINOR"] "." d["NCCL_PATCH"] }' "$root/include/nccl.h") ||
  die "cannot read nccl.h"
[[ $actual == "$version" ]] || die "nccl.h reports $actual, expected $version"
echo "NCCL $actual at $root"
