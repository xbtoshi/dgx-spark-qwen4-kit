# DGX Spark Qwen4-35B Production Kit (`Hibana` + `TensorFold FP8` + `spark-eval`)

Battle-tested, copy-paste production recipes and an objective local benchmark suite for running **`Qwen4-35B-A3B`** on **1× or 2× NVIDIA DGX Spark (GB10, SM 12.1, 128 GB unified memory)** behind real multi-turn coding agents (`opencode`, Claude Code, Raycast, custom tool-calling swarms).

<p align="center">
  <img src="assets/dgx-spark-hibana-vs-vllm-vs-tensorfold.png" alt="DGX Spark 3-Engine Showdown: vLLM vs TensorFold FP8 vs Hibana" width="100%">
</p>

## Why This Kit Exists

Cold single-stream benchmarks on X hide what breaks the moment real multi-turn coding agents hit your DGX Spark:
1. **Missing prefix caches** cause 20K–40K token agent turns to re-prefill from scratch (spiking to `76°C / 73W` and stalling decode to `20 tok/s`).
2. **Missing `xgrammar` (`libtfgrammar.so`)** breaks `tool_choice="required"` and structured JSON schemas with `HTTP 400`.
3. **Base-trained `DFlash2` on abliterated checkpoints** drops speculative acceptance to `1.50×` and disables CUDA decode graphs in TensorFold.
4. **Unaligned safetensors offsets** in `Cyber-Frost-35B-NVFP4` (1-byte FP8 tensor immediately before a 4-byte FP32 scale) crash Hibana's zero-copy `view()` loader without a 3-line patch.

Everything in this repo fixes those issues out of the box and ships our zero-dependency eval suite (`bench/spark-eval.py`) so you can measure your own workload instead of trusting cherry-picked screenshots.

<p align="center">
  <img src="assets/dgx-spark-3-production-fixes.png" alt="3 Production Traps Running TensorFold FP8 Behind Coding Agents" width="100%">
</p>

---

## Measured Results (`spark-eval.py`, Thinking ON, `T=0.6`, Vision ON)

All runs measured locally on NVIDIA DGX Spark (GB10, driver 580, CUDA 13.0/13.2) with the exact same 22-task suite (raw JSON snapshots in [`bench/results/`](bench/results/)).

| Metric | `vLLM NVFP4` (MTP `k=2`, `262K`) | `TensorFold FP8` (Native MTP + Graph, `512K`) | **`Hibana NVFP4`** (`Cyber-Frost` + matched `DFlash2`, `262K`) |
|---|---:|---:|---:|
| **`1×` Code / Reason** | `50.5` / `47.0` (`48.8` avg) | `64.3` / `59.2` (`61.7` avg) | **`104.5` / `86.3` (`95.4` avg — 2.0× vLLM)** |
| **`1×` Peak Logic / Math / RE** | `61.0 tok/s` | `90.1 tok/s` | **`207.3 tok/s` (3.4× vLLM!)** |
| **`4×` Concurrent Swarm** | `132.9 tok/s` | `114.7 tok/s` | **`162.4 tok/s` (+22%)** |
| **`8×` Concurrent Swarm** | `204.3 tok/s` | `178.8 tok/s` | **`250.8 tok/s` (+23%)** |
| **`25K–31K` Cold Prefill + NIAH** | `4,742 tok/s` · PASS | **`5,176 tok/s`** · PASS | `4,799 tok/s` · PASS |
| **Full 22-Task Eval Time** | `448.4 s` | `476.5 s` | **`269.0 s` (1.67× faster)** |
| **Tool-Calling (`required` incl.)** | **`6/6`** | **`6/6`** *(with `libtfgrammar.so`)* | **`6/6`** |
| **Unified RAM / Live Temp** | `110.0 GB (90%)` · `75°C` | **`74.5 GB (62%)` · `66°C`** | **`95.4 GB (78%)` · `68°C`** |
| **Extra Features** | Prefix cache, Vision | **Full FP8, `512K` ctx, `24G` cache, Vision** | **Matched `DFlash2`, `200G` NVMe SSD cache, Vision, Anthropic API** |

---

## Quick Start

### 1. Hibana + `Cyber-Frost-35B-NVFP4` + Matched `Cyber-Frost-35B-DFlash2` (`95–207 tok/s` 1×, `251 tok/s` 8×)

Zero 47 GB re-download if you already have `Cyber-Frost-35B-NVFP4` on local NVMe — just pass `MODEL_DIR`. Automatically applies [`patches/0001-unaligned-safetensors-view.patch`](recipes/hibana-cyber-frost/patches/0001-unaligned-safetensors-view.patch).

```bash
cd recipes/hibana-cyber-frost
./setup.sh
# Or reuse existing local weights:
# MODEL_DIR=/path/to/Cyber-Frost-35B-NVFP4 ./setup.sh

./serve.sh   # OpenAI + Anthropic API on 0.0.0.0:8002 (Vision ON, 200 GiB NVMe SSD cache)
```

### 2. TensorFold FP8 (`512K` ctx, `64 tok/s` 1×, `46 ms` TTFT, `6/6` Tools, `24 GiB` Prefix Cache)

Builds `tensorfold:source` with **`libtfgrammar.so` (`xgrammar v0.2.8`)** baked in, enforces a hard `104g` unified-memory ceiling (`--memory 104g --memory-swap 104g`), turns prefix caching ON (`--prompt-cache-gib 24`), and defaults to **Native MTP + `TF_FLASHNEXT_DECODE_GRAPH=1`** (which beats base-trained `DFlash2` at `1×`, `4×`, and `8×` on abliterated FP8 checkpoints).

```bash
cd recipes/tensorfold-fp8
./build.sh                                          # builds tensorfold:source + libtfgrammar.so
MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8 ./serve.sh     # serves on 0.0.0.0:8001 (512K ctx, 24G cache)
# For official base Qwen/Qwen4-35B-A3B-FP8 with DFlash2:
# MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8 DFLASH_DIR=/path/to/Qwen4-35B-A3B-Dflash2 ./serve.sh
```

### 3. Benchmark Any OpenAI Endpoint Yourself (`bench/spark-eval.py`)

Zero external dependencies (stdlib Python 3 only). Measures `1×`/`4×`/`8×` tok/s, `25K` cold prefill + NIAH recall, `6` OpenAI tool-calling conformance tests, `6` subprocess unit-tested Python coding tasks, `4` security/refusal checks, and `6` exact math/logic/JSON + repetition-loop checks.

```bash
# Full 22-task suite + perf:
./bench/spark-eval.py --url http://127.0.0.1:8002 --label my-run

# Quick 60-second perf-only or tools-only check:
./bench/spark-eval.py --url http://127.0.0.1:8001 --suite perf --label quick-perf
./bench/spark-eval.py --url http://127.0.0.1:8001 --suite tools --label quick-tools

# Side-by-side Markdown comparison:
./bench/spark-eval.py --compare bench/results/vllm-cyber-frost-nvfp4-spark2.json \
                                bench/results/hibana-cyber-frost-nvfp4-dflash2-spark2.json
```

### 4. Hybrid Dual-Spark Overflow Router (`gateway/overflow-router.py`)

Run **Spark-1** (`TensorFold FP8 512K`) + **Spark-2** (`Hibana NVFP4`) behind one OpenAI endpoint with least-inflight burst overflow and 3-second automatic failover (`~430 tok/s` combined across 16 workers):

```bash
cd gateway
cp .env.example .env
pip install fastapi httpx uvicorn
SPARK1_URL=http://127.0.0.1:8001 SPARK2_URL=http://spark-2.local:8002 \
  uvicorn overflow-router:app --host 0.0.0.0 --port 8080
```

### 5. Live Telemetry Daemon (`telemetry/spark-statsd.py`)

Zero-dependency stdlib HTTP stats daemon (`:8087/stats`) that auto-detects **vLLM**, **TensorFold**, and **Hibana** live `tok/s`, active requests, KV cache %, prefix cache hit %, speculative multiplier, GPU temp/wattage, and unified RAM — pairs directly with **[spark-widgets](https://github.com/xbtoshi/spark-widgets)** (native macOS Liquid Glass desktop widgets).

<p align="center">
  <img src="assets/dgx-spark-dual-live-widgets.png" alt="Live Dual-Spark Liquid Glass Widgets" width="420">
</p>

---

## Credits & Upstream Projects

This kit stands on the shoulders of the builders pushing local Blackwell / GB10 inference forward:

- **[Hibana (`sharar-project/hibana`)](https://github.com/sharar-project/hibana)** — GB10-native engine, NVMe SSD prefix cache, Vision, and agent-first OpenAI/Anthropic server.
- **[@Blackwellboy](https://github.com/Blackwellboy/qwen4-be-spark-multi)** — Transparent GB10 benchmarks and the Hibana pinned-cache symlink pattern.
- **[Blackfrost-AI](https://huggingface.co/Blackfrost-AI)** — `Cyber-Frost-35B-NVFP4` and the matched `Cyber-Frost-35B-DFlash2` drafter (`3.46+` tok/round).
- **[TensorFold (`ashhart/TensorFold`)](https://github.com/ashhart/TensorFold)** & **[@miaai_lab](https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark)** — Zig + SM121 CUDA engine with `1×64 FP8G` quantization and `512K–1M` context.
- **[MLC xgrammar](https://github.com/mlc-ai/xgrammar)** — Constrained grammar library (`v0.2.8`) for `tool_choice="required"`.
- **[RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** & **[Qwen](https://huggingface.co/Qwen)** — DFlash2 speculative drafting and `Qwen4-35B-A3B`.

## License

Apache-2.0 — see [LICENSE](LICENSE).
