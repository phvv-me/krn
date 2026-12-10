#!/usr/bin/env bash
# Build one upstream revision against this allocation's PyTorch and run its pytest cells.
set -euo pipefail
family=${1:?pass flash_attn2 or flash_attn3}
shift
repo=https://github.com/Dao-AILab/flash-attention.git
case "$family" in
  flash_attn2) source="git+$repo@49774b31c8d1172a5b28f72e9aed0f322bf4ccba" ;;
  flash_attn3) source="git+$repo@a135446e42dc6af8c8e9047d55ec7632dc09dfe9#subdirectory=hopper" ;;
  *) echo "Unknown FlashAttention version $family" >&2; exit 2 ;;
esac
bench=krn/krn.py/tests/bench/flash_attention
results="krn/krn.py/evidence/bench/leaderboard/attention-$family"
mkdir -p "$results"
exec > >(tee "$results/build.log") 2>&1
echo "Installing $source"
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.get_device_capability())'
prefix=$(mktemp -d "${TMPDIR:-/tmp}/krn-attention.XXXXXXXX")
trap 'rm -rf "$prefix"' EXIT
torch_cuda=$(python -c 'import torch; print(torch.version.cuda)')
if nvcc=$(env -u LD_LIBRARY_PATH -u LD_PRELOAD bash -lc \
  'type module >/dev/null 2>&1 && module load "cuda/$1" >/dev/null 2>&1 && command -v nvcc' bash "$torch_cuda"); then
  export CUDA_HOME
  CUDA_HOME=$(dirname "$(dirname "$nvcc")")
  export PATH="$CUDA_HOME/bin:$PATH"
fi
nvcc --version
export MAX_JOBS=${MAX_JOBS:-4}
export PYTHONPATH="$prefix${PYTHONPATH:+:$PYTHONPATH}"
if command -v uv >/dev/null; then
  installer=(uv pip install --python "$(command -v python)")
else
  installer=(python -m pip install)
fi
"${installer[@]}" --target "$prefix" setuptools wheel ninja packaging psutil
mkdir -p "$prefix/bin"
if [[ $(command -v git) == /usr/bin/git ]]; then
  # System Git and its HTTPS helper must load the system's LDAP and OpenSSL together.
  printf '%s\n' '#!/bin/sh' 'unset LD_LIBRARY_PATH LD_PRELOAD' 'exec /usr/bin/git "$@"' > "$prefix/bin/git"
  chmod +x "$prefix/bin/git"
fi
if python -c 'import re, sys, torch; m = re.search(r"C\+\+ Version: (\d+)", torch.__config__.show()); sys.exit(not (m and int(m[1]) >= 202002))'; then
  # These upstream revisions pass C++17 explicitly, while the installed PyTorch headers use C++20.
  cxx=$(command -v "${CXX:-c++}")
  printf '#!/usr/bin/env bash\nexec %q "${@/-std=c++17/-std=c++20}"\n' "$cxx" > "$prefix/bin/torch-cxx"
  chmod +x "$prefix/bin/torch-cxx"
  export CXX="$prefix/bin/torch-cxx"
  export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:+$NVCC_APPEND_FLAGS }-std=c++20"
fi
if [[ $family == flash_attn2 ]]; then
  FLASH_ATTN_CUDA_ARCHS=$(python -c 'import torch; print("%d%d" % torch.cuda.get_device_capability())')
  export FLASH_ATTN_CUDA_ARCHS
fi
export PATH="$prefix/bin:$PATH"
"${installer[@]}" --no-deps --no-build-isolation --target "$prefix" "$source"
python -m pytest "$bench/_$family.py" --bench-languages="$family" -m 'float16 or bfloat16' \
  --bench-json="$results/" --bench-session="leaderboard:$family:1:0" "$@"
