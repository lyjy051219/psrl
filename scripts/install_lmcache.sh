#!/bin/bash
set -e
set -o pipefail
trap 'echo "[ERROR] Failed at line $LINENO: $BASH_COMMAND" >&2; exit 1' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PSRL_PATH="$(dirname "$SCRIPT_DIR")"
LMCACHE_PATH="${LMCACHE_PATH:-$PSRL_PATH/third_party/LMCache}"
LMCACHE_PATCH="$PSRL_PATH/patch/lm_cache/05a013b2.patch"
LMCACHE_REF=v0.5.5

LMCACHE_CUDA_MAJOR="$(python -c 'import torch; print(torch.version.cuda.split(".")[0])')"
export LMCACHE_CUDA_MAJOR

echo "1. Install LMCache"
if [[ ! -e "$LMCACHE_PATH/.git" ]]; then
    git clone --branch "$LMCACHE_REF" https://github.com/LMCache/LMCache.git "$LMCACHE_PATH"
fi
pushd "$LMCACHE_PATH"
git checkout "$LMCACHE_REF"
for scope in 'lmcache/*' 'requirements/*'; do
    if ! git apply --include="$scope" --reverse --check "$LMCACHE_PATCH" 2>/dev/null; then
        git apply --include="$scope" "$LMCACHE_PATCH"
    fi
done
rm -rf ./*.so ./build
python -m pip uninstall lmcache -y
python -m uv pip install --no-cache-dir -e . --no-build-isolation -v \
    "nixl==0.10.1" "nixl-cu12==0.10.1"
popd

echo "Check if LMCache is installed correctly"
python -c "import torch; import lmcache.c_ops as lmc_ops; print('OK')"

python -m uv pip install "nvidia-nccl-cu12==2.29.7"
python "${SCRIPT_DIR}/check_environment.py"
echo "Successfully installed LMCache"
