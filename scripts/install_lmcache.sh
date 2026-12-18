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
apply_lmcache_patch() {
    if ! git apply --reverse --check "$@" "$LMCACHE_PATCH" 2>/dev/null; then
        git apply "$@" "$LMCACHE_PATCH"
    fi
}

mp_paths=(lmcache/integration/vllm/lmcache_mp_{connector,metadata}.py)
apply_lmcache_mp_patch() (
    local selection=("${mp_paths[@]/#/--include=}")
    if git apply --reverse --check "${selection[@]}" "$LMCACHE_PATCH" 2>/dev/null; then
        return
    fi
    if git apply --check "${selection[@]}" "$LMCACHE_PATCH" 2>/dev/null; then
        git apply "${selection[@]}" "$LMCACHE_PATCH"
        return
    fi

    # Merge overlapping connector changes in a private index so a conflict
    # leaves both the checkout and the caller's staging area untouched.
    local tmp
    tmp=$(mktemp -d)
    trap 'rm -f "$tmp/index" "$tmp/index.lock"; rmdir "$tmp"' EXIT
    export GIT_INDEX_FILE="$tmp/index"
    git read-tree HEAD
    git add -- "${mp_paths[@]}"
    git apply --cached --3way "${selection[@]}" "$LMCACHE_PATCH" || exit 1
    git checkout-index --force -- "${mp_paths[@]}"
)

apply_lmcache_mp_patch
mq_path=lmcache/v1/multiprocess/mq.py
apply_lmcache_patch "${mp_paths[@]/#/--exclude=}" --exclude="$mq_path" --include='lmcache/*'
apply_lmcache_patch --include="$mq_path"
apply_lmcache_patch --include='requirements/*'
rm -rf ./*.so ./build
python -m pip uninstall lmcache -y
python -m uv pip install --no-cache-dir -e . --no-build-isolation -v \
    "nixl==0.10.1" "nixl-cu12==0.10.1"
popd

echo "Check if LMCache is installed correctly"
python -c "import torch, lmcache.cuda_ops, lmcache.lmcache_native, lmcache.v1.multiprocess.mq"

python -m uv pip install "nvidia-nccl-cu12==2.29.7"
python "${SCRIPT_DIR}/check_environment.py"
echo "Successfully installed LMCache"
