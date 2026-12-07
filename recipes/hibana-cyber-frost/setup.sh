#!/usr/bin/env bash
# One-click setup for Hibana on NVIDIA DGX Spark (GB10, SM 12.1) with Cyber-Frost-35B-NVFP4 + Cyber-Frost-35B-DFlash2.
#
# Reuses existing local weights if MODEL_DIR / DFLASH_DIR are set (zero 47 GB re-download!).
# Usage:
#   ./setup.sh
#   MODEL_DIR=/path/to/Cyber-Frost-35B-NVFP4 DFLASH_DIR=/path/to/Cyber-Frost-35B-DFlash2 ./setup.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${WORK_DIR:-$HOME/hibana-spark}"
HIBANA_DIR="$WORK_DIR/hibana"
HFCACHE_DIR="$WORK_DIR/hfcache/hub"

MODEL_REPO="${MODEL_REPO:-Blackfrost-AI/Cyber-Frost-35B-NVFP4}"
DFLASH_REPO="${DFLASH_REPO:-Blackfrost-AI/Cyber-Frost-35B-DFlash2}"
MODEL_DIR="${MODEL_DIR:-$WORK_DIR/models/Cyber-Frost-35B-NVFP4}"
DFLASH_DIR="${DFLASH_DIR:-$WORK_DIR/models/Cyber-Frost-35B-DFlash2}"

# Pinned cache slots Hibana looks up for its `qwen4` target
PIN_W="models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/7d83fac3c8f038eebf69d6373e332853fb5001a7"
PIN_D="models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"

mkdir -p "$WORK_DIR/models"

# 1. Ensure uv is available
export PATH="$HOME/.local/bin:$HOME/.uv-venv/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    echo "[hibana-kit] Installing uv into $HOME/.uv-venv..."
    python3 -m venv "$HOME/.uv-venv"
    "$HOME/.uv-venv/bin/pip" install -q uv
    export PATH="$HOME/.uv-venv/bin:$PATH"
fi

# 2. Clone Hibana & apply unaligned safetensors offset fix (needed for Cyber-Frost NVFP4 FP8+FP32 shards)
if [ ! -d "$HIBANA_DIR/.git" ]; then
    echo "[hibana-kit] Cloning sharar-project/hibana..."
    git clone --depth 1 https://github.com/sharar-project/hibana.git "$HIBANA_DIR"
fi

python3 - "$HIBANA_DIR/hibana/weights/files.py" <<'PY'
import sys
p = sys.argv[1]
txt = open(p).read()
if "storage_offset() % dtype.itemsize" not in txt:
    old = "    return raw[start:end].view(dtype).reshape(shape)"
    new = (
        "    sub = raw[start:end]\n"
        "    if sub.storage_offset() % dtype.itemsize != 0:\n"
        "        sub = sub.clone()\n"
        "    return sub.view(dtype).reshape(shape)"
    )
    assert old in txt, f"Expected line not found in {p}"
    open(p, "w").write(txt.replace(old, new, 1))
    print("[hibana-kit] Applied unaligned safetensors offset fix to hibana/weights/files.py")
else:
    print("[hibana-kit] Unaligned safetensors fix already present")
PY

# 3. Sync Python 3.12 + CUDA 13 + FlashInfer + xgrammar environment
echo "[hibana-kit] Syncing Hibana virtual environment..."
(cd "$HIBANA_DIR" && uv sync --frozen)

# 4. Download weights only if not already present locally
PY="$HIBANA_DIR/.venv/bin/python"
if [ ! -f "$MODEL_DIR/model.safetensors.index.json" ]; then
    echo "[hibana-kit] Downloading $MODEL_REPO (~47 GB) to $MODEL_DIR..."
    "$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL_REPO', local_dir='$MODEL_DIR', max_workers=4)"
else
    echo "[hibana-kit] Reusing existing local weights at $MODEL_DIR"
fi

if [ ! -f "$DFLASH_DIR/model.safetensors" ]; then
    echo "[hibana-kit] Downloading $DFLASH_REPO (~0.75 GB) to $DFLASH_DIR..."
    "$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$DFLASH_REPO', local_dir='$DFLASH_DIR', max_workers=4)"
else
    echo "[hibana-kit] Reusing existing local DFlash2 drafter at $DFLASH_DIR"
fi

# 5. Ensure tokenizer-compat/ exists (Hibana reads Jinja template + BPE vocab from tokenizer-compat/)
if [ ! -f "$MODEL_DIR/tokenizer-compat/tokenizer.json" ]; then
    echo "[hibana-kit] Fetching tokenizer-compat/ from Qwen/Qwen4-35B-A3B-FP8..."
    "$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen4-35B-A3B-FP8', allow_patterns=['tokenizer-compat/*'], local_dir='$MODEL_DIR')"
fi

# 6. Symlink local checkpoints into Hibana's pinned HF cache slots
echo "[hibana-kit] Wiring Hibana pinned cache symlinks..."
rm -rf "$HFCACHE_DIR"
mkdir -p "$HFCACHE_DIR/$PIN_W" "$HFCACHE_DIR/$PIN_D" \
         "$HFCACHE_DIR/models--RadixArk--Qwen4-35B-A3B-NVFP4/refs" \
         "$HFCACHE_DIR/models--RadixArk--Qwen4-35B-A3B-Dflash2/refs"

ln -s "$MODEL_DIR"/* "$HFCACHE_DIR/$PIN_W/"
ln -s "$DFLASH_DIR"/* "$HFCACHE_DIR/$PIN_D/"
echo "7d83fac3c8f038eebf69d6373e332853fb5001a7" > "$HFCACHE_DIR/models--RadixArk--Qwen4-35B-A3B-NVFP4/refs/main"
echo "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7" > "$HFCACHE_DIR/models--RadixArk--Qwen4-35B-A3B-Dflash2/refs/main"

echo "[hibana-kit] Done! Start serving with:"
echo "  $HERE/serve.sh"
