#!/usr/bin/env bash
# Production TensorFold FP8 launcher for NVIDIA DGX Spark (GB10, 128 GB unified memory).
#
# Bakes in all 3 real-world coding-agent fixes:
#   1. Prefix cache ON (--prompt-cache-gib 24, up to 99.3% multi-turn cache hits, -40W power)
#   2. libtfgrammar.so (xgrammar v0.2.8) for 6/6 tool_choice="required" & JSON schemas
#   3. Native MTP + TF_FLASHNEXT_DECODE_GRAPH=1 by default (faster than base DFlash2 on abliterated FP8
#      and keeps CUDA decode graphs ON for 4x/8x swarms). Set DFLASH_DIR=/path/to/dflash2 for official base FP8.
#
# Usage:
#   MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8 ./serve.sh
#   MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8 PROMPT_CACHE_GIB=36 PARALLEL=8 ./serve.sh
set -euo pipefail

IMAGE="${IMAGE:-tensorfold:source}"
CONTAINER_NAME="${CONTAINER_NAME:-spark-qwen}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8 (must contain config.json)}"
DFLASH_DIR="${DFLASH_DIR:-}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"

SERVED_NAME="${SERVED_NAME:-qwen4-35b-a3b}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8001}"
CONTEXT="${CONTEXT:-524288}"
PARALLEL="${PARALLEL:-12}"
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-24}"
MEM_LIMIT="${MEM_LIMIT:-104g}"
MEMORY_RESERVE_GIB="${MEMORY_RESERVE_GIB:-8}"
VISION="${VISION:-1}"
VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-50}"

[ -f "$MODEL_DIR/config.json" ] || { echo "ERROR: $MODEL_DIR/config.json not found" >&2; exit 1; }

# Ensure tokenizer.json + chat_template.jinja are accessible at checkpoint root if shipped under tokenizer-compat/
EXTRA_MOUNTS=()
if [ ! -f "$MODEL_DIR/tokenizer.json" ] && [ -f "$MODEL_DIR/tokenizer-compat/tokenizer.json" ]; then
    EXTRA_MOUNTS+=(-v "$MODEL_DIR/tokenizer-compat/tokenizer.json:/model/tokenizer.json:ro")
fi
if [ ! -f "$MODEL_DIR/chat_template.jinja" ] && [ -f "$MODEL_DIR/tokenizer-compat/chat_template.jinja" ]; then
    EXTRA_MOUNTS+=(-v "$MODEL_DIR/tokenizer-compat/chat_template.jinja:/model/chat_template.jinja:ro")
fi

# DFlash2 requires TF_FLASHNEXT_DECODE_GRAPH=0; Native MTP keeps CUDA decode graphs ON (recommended for abliterated FP8 & swarms)
DECODE_GRAPH=1
SERVE_EXTRA=()
if [ -n "$DFLASH_DIR" ]; then
    [ -f "$DFLASH_DIR/config.json" ] || { echo "ERROR: $DFLASH_DIR/config.json not found" >&2; exit 1; }
    DECODE_GRAPH=0
    EXTRA_MOUNTS+=(-v "$DFLASH_DIR:/dflash2:ro" -e "TF_FLASHNEXT_TAP=${DFLASH_TAP:-6}")
    SERVE_EXTRA+=(--drafter /dflash2)
fi
if [ "$VISION" = "1" ]; then
    SERVE_EXTRA+=(--vision --vision-max-images "$VISION_MAX_IMAGES")
fi

docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

docker run -d \
    --name "$CONTAINER_NAME" \
    --gpus all \
    --ipc=host \
    --network host \
    --memory "$MEM_LIMIT" \
    --memory-swap "$MEM_LIMIT" \
    --oom-score-adj 1000 \
    --restart unless-stopped \
    --entrypoint tensorfold-native \
    -v "$HF_CACHE:/huggingface:ro" \
    -v "$MODEL_DIR:/model:ro" \
    "${EXTRA_MOUNTS[@]}" \
    -e HF_HOME=/huggingface \
    -e "TENSORFOLD_MEMORY_RESERVE_GIB=$MEMORY_RESERVE_GIB" \
    -e TF_FLASHNEXT_KV_PAGES=256 \
    -e TF_FLASHNEXT_KV_PAGES_ALL=0 \
    -e TF_FLASHNEXT_CONFIDENCE=-0.35 \
    -e TF_FLASHNEXT_DRAFTS=6 \
    -e TF_FLASHNEXT_DRAFTS_GREEDY=8 \
    -e TF_FLASHNEXT_GRAPH_TAIL=1 \
    -e "TF_FLASHNEXT_DECODE_GRAPH=$DECODE_GRAPH" \
    -e TF_FLASHNEXT_WINDOW_GRAPH_PARITY=1 \
    -e TF_FLASHNEXT_GATHER_EARLY=1 \
    -e TF_FLASHNEXT_PREFILL_MTP_LEAN=1 \
    -e TF_FLASHNEXT_GDN_CHAIN_TPR=0 \
    -e TF_FLASHNEXT_WARM_AHEAD=1 \
    -e TF_FLASHNEXT_FUSED_SPLIT=1 \
    -e TF_FLASHNEXT_ATTN_LANES=1 \
    -e TF_FLASHNEXT_DENSE_FP8=1 \
    -e TF_FLASHNEXT_HC_FP8=1 \
    -e TF_FLASHNEXT_HEAD_FP8=1 \
    -e TF_FLASHNEXT_POOLED_FP8=1 \
    -e TF_FLASHNEXT_MOE_DECODE_FP8=1 \
    -e TF_QMMF_HALF_BN=1 \
    -e TF_FLASHNEXT_CHUNK=4352 \
    -e TENSORFOLD_PREFILL_SHARE=0.68 \
    "$IMAGE" \
    serve /model \
        --name "$SERVED_NAME" \
        --host "$HOST" \
        --port "$PORT" \
        --context "$CONTEXT" \
        --kv-cache fp8 \
        --parallel "$PARALLEL" \
        --prompt-cache-gib "$PROMPT_CACHE_GIB" \
        --max-tokens 8192 \
        --temperature 0.6 \
        --top-p 0.95 \
        --top-k 20 \
        --backend cuda \
        --thinking \
        "${SERVE_EXTRA[@]}"

echo "[tensorfold-kit] Waiting for http://127.0.0.1:${PORT}/v1/models..."
for i in $(seq 1 90); do
    if curl -sf --max-time 2 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
        echo "[tensorfold-kit] READY in $((i * 2))s! Serving $SERVED_NAME on :$PORT"
        exit 0
    fi
    sleep 2
done
echo "[tensorfold-kit] Timed out waiting for startup — check: docker logs $CONTAINER_NAME" >&2
exit 1
