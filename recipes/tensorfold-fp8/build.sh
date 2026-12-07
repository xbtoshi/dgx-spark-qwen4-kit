#!/usr/bin/env bash
# Build tensorfold:source with xgrammar v0.2.8 (libtfgrammar.so) baked in for 6/6 OpenAI tool_choice="required" support.
#
# Usage:
#   ./build.sh
#   CPUS="0-7" MEM_CAP="14g" ./build.sh   # cap build resources if another model is live on the Spark
set -euo pipefail

WORK_DIR="${WORK_DIR:-$HOME/tensorfold-spark}"
TF_REPO="${TF_REPO:-https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark.git}"
XGRAMMAR_TAG="${XGRAMMAR_TAG:-v0.2.8}"
IMAGE="${IMAGE:-tensorfold:source}"
CPUS="${CPUS:-}"
MEM_CAP="${MEM_CAP:-}"

mkdir -p "$WORK_DIR"

# 1. Clone TensorFold Qwen4 FP8 recipe
if [ ! -d "$WORK_DIR/Qwen4-35B-FP8-DGX-Spark/.git" ]; then
    echo "[tensorfold-kit] Cloning $TF_REPO..."
    git clone --depth 1 "$TF_REPO" "$WORK_DIR/Qwen4-35B-FP8-DGX-Spark"
fi

# 2. Clone xgrammar v0.2.8 with submodules (required by TensorFold's grammar.zig exact-tag check)
if [ ! -d "$WORK_DIR/xgrammar-$XGRAMMAR_TAG/.git" ]; then
    echo "[tensorfold-kit] Cloning mlc-ai/xgrammar ($XGRAMMAR_TAG)..."
    git clone --depth 1 --branch "$XGRAMMAR_TAG" --recurse-submodules --shallow-submodules \
        https://github.com/mlc-ai/xgrammar.git "$WORK_DIR/xgrammar-$XGRAMMAR_TAG"
fi

BUILD_LIMITS=()
[ -n "$CPUS" ] && BUILD_LIMITS+=(--cpuset-cpus "$CPUS")
[ -n "$MEM_CAP" ] && BUILD_LIMITS+=(--memory "$MEM_CAP" --memory-swap "$MEM_CAP")

# 3. Build builder stage + runtime image
echo "[tensorfold-kit] Building tensorfold:builder and $IMAGE..."
cd "$WORK_DIR/Qwen4-35B-FP8-DGX-Spark/TensorFold"
docker build "${BUILD_LIMITS[@]}" --target build -t tensorfold:builder -f Dockerfile.source .
docker build "${BUILD_LIMITS[@]}" -t "$IMAGE" -f Dockerfile.source .

# 4. Compile libtfgrammar.so using the cached builder image and package it into tensorfold:source
echo "[tensorfold-kit] Compiling libtfgrammar.so (xgrammar $XGRAMMAR_TAG)..."
mkdir -p "$WORK_DIR/grammar-out"
docker run --rm \
    "${BUILD_LIMITS[@]}" \
    -v "$WORK_DIR/xgrammar-$XGRAMMAR_TAG:/xgrammar:ro" \
    -v "$WORK_DIR/grammar-out:/out" \
    -w /tensorfold \
    tensorfold:builder \
    bash -c "git config --global --add safe.directory /xgrammar && /opt/zig/zig build grammar -Dxgrammar=/xgrammar -Doptimize=fast --prefix /out"

echo "[tensorfold-kit] Packaging libtfgrammar.so into $IMAGE..."
cd "$WORK_DIR/grammar-out"
docker build -t "$IMAGE" -f - . <<'DOCKERFILE'
FROM tensorfold:source
USER root
COPY native/lib/libtfgrammar.so /opt/tensorfold/native/lib/libtfgrammar.so
RUN chmod 755 /opt/tensorfold/native/lib/libtfgrammar.so && chown -R ubuntu:ubuntu /opt/tensorfold/native/lib
USER ubuntu
DOCKERFILE

docker run --rm "$IMAGE" --version
echo "[tensorfold-kit] Built $IMAGE with libtfgrammar.so ready!"
