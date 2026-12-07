#!/usr/bin/env bash
# Serve Cyber-Frost-35B-NVFP4 + Cyber-Frost-35B-DFlash2 on DGX Spark via Hibana.
#
# Usage:
#   ./serve.sh                       # background on 0.0.0.0:8002
#   PORT=8002 MAX_BATCH=8 ./serve.sh
#   FOREGROUND=1 ./serve.sh          # run in foreground
set -euo pipefail

WORK_DIR="${WORK_DIR:-$HOME/hibana-spark}"
HIBANA_DIR="${HIBANA_DIR:-$WORK_DIR/hibana}"
HIBANA_BIN="$HIBANA_DIR/.venv/bin/hibana"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8002}"
MODEL_ALIAS="${MODEL_ALIAS:-cyber-frost-35b-nvfp4}"
PROFILE="${PROFILE:-fast}"
MAX_BATCH="${MAX_BATCH:-8}"
VISION="${VISION:-1}"
HOST_FLOOR_GIB="${HOST_FLOOR_GIB:-14}"
CACHE_ROOT="${CACHE_ROOT:-$HOME/.cache/hibana-spark}"
LOG_FILE="${LOG_FILE:-/tmp/hibana-spark.log}"

[ -x "$HIBANA_BIN" ] || { echo "ERROR: $HIBANA_BIN not found. Run ./setup.sh first." >&2; exit 1; }

# Idempotent guard when invoked from @reboot
if [ "${RESTART:-0}" != "1" ] && curl -sf --max-time 2 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "[hibana-kit] Already serving on :$PORT (set RESTART=1 to bounce)"
    exit 0
fi

# Stop any prior instance cleanly
for pid in $(pgrep -f "$HIBANA_BIN serve" || true); do
    [ "$pid" != "$$" ] && kill "$pid" 2>/dev/null || true
done
sleep 1

mkdir -p "$CACHE_ROOT"/{ssd,results,flashinfer,triton,inductor}

ENV_ARGS=(
    "PATH=$HIBANA_DIR/.venv/bin:/usr/local/cuda/bin:$PATH"
    "FLASHINFER_WORKSPACE_BASE=$CACHE_ROOT/flashinfer"
    "TRITON_CACHE_DIR=$CACHE_ROOT/triton"
    "TORCHINDUCTOR_CACHE_DIR=$CACHE_ROOT/inductor"
    "HIBANA_HF_CACHE=$WORK_DIR/hfcache"
    "HIBANA_RESULTS=$CACHE_ROOT/results"
    "HIBANA_SSD_DIR=$CACHE_ROOT/ssd"
    "HIBANA_MODEL_ALIAS=$MODEL_ALIAS"
    "HIBANA_VISION=$VISION"
    "HIBANA_HOST_FLOOR_GIB=$HOST_FLOOR_GIB"
    "HF_HUB_OFFLINE=1"
)

CMD=(
    "$HIBANA_BIN" serve qwen4
    "--$PROFILE"
    --max-batch "$MAX_BATCH"
    --host "$HOST"
    --port "$PORT"
)

cd "$HIBANA_DIR"
if [ "${FOREGROUND:-0}" = "1" ]; then
    exec env "${ENV_ARGS[@]}" "${CMD[@]}"
fi

setsid env "${ENV_ARGS[@]}" "${CMD[@]}" </dev/null >"$LOG_FILE" 2>&1 &
HPID=$!
echo "[hibana-kit] Started Hibana (PID $HPID, alias=$MODEL_ALIAS, port=$PORT). Log: $LOG_FILE"
echo "[hibana-kit] First boot compiles GB10 kernels (~3 min); subsequent boots take ~90s."
