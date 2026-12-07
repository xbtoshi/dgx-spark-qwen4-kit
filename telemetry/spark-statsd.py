#!/usr/bin/env python3
"""
spark-statsd.py — Ultra-lightweight zero-dependency telemetry daemon for DGX Spark.
Listens on 0.0.0.0:8087 and serves live hardware + vLLM/llama.cpp inference stats at GET /stats.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
import socket
import subprocess
import threading
import time
import urllib.request

PORT = int(os.environ.get("SPARK_STATSD_PORT", "8087"))
POLL_PORTS = [int(p) for p in os.environ.get("SPARK_MODEL_PORTS", "8888,8001,8002").split(",") if p.strip()]
CACHE_TTL = 1.5

_LOCK = threading.Lock()
_LAST_SAMPLE = None
_LAST_TS = 0.0
_PREV_GEN_TOKENS = {}   # (port, model) -> (ts, val)
_PREV_PROMPT_TOKENS = {}


def _read_meminfo():
    info = {}
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    info[parts[0].rstrip(":")] = int(parts[1])  # KiB
    except Exception:
        pass
    mem_total = info.get("MemTotal", 0) / (1024 * 1024)
    mem_avail = info.get("MemAvailable", 0) / (1024 * 1024)
    mem_used = max(0.0, mem_total - mem_avail)
    swap_total = info.get("SwapTotal", 0) / (1024 * 1024)
    swap_free = info.get("SwapFree", 0) / (1024 * 1024)
    swap_used = max(0.0, swap_total - swap_free)
    return {
        "mem_total_gb": round(mem_total, 1),
        "mem_used_gb": round(mem_used, 1),
        "mem_avail_gb": round(mem_avail, 1),
        "mem_pct": round((mem_used / mem_total * 100.0) if mem_total > 0 else 0.0, 1),
        "swap_used_gb": round(swap_used, 2),
        "swap_total_gb": round(swap_total, 1),
    }


def _read_gpu():
    res = {"temp_c": None, "power_w": None, "gpu_util_pct": None, "gpu_name": "NVIDIA GB10"}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,temperature.gpu,power.draw,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        ).strip()
        if out:
            line = out.splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                res["gpu_name"] = parts[0]
                if parts[1] not in ("", "[N/A]", "N/A"):
                    res["temp_c"] = int(float(parts[1]))
                if parts[2] not in ("", "[N/A]", "N/A"):
                    res["power_w"] = round(float(parts[2]), 1)
                if parts[3] not in ("", "[N/A]", "N/A"):
                    res["gpu_util_pct"] = int(float(parts[3]))
    except Exception:
        pass
    return res


def _read_uptime_and_load():
    uptime_s = 0.0
    load1 = 0.0
    try:
        with open("/proc/uptime") as f:
            uptime_s = float(f.read().split()[0])
    except Exception:
        pass
    try:
        with open("/proc/loadavg") as f:
            load1 = float(f.read().split()[0])
    except Exception:
        pass
    return {"uptime_s": int(uptime_s), "load_1m": round(load1, 2)}


def _http_get(url, timeout=0.8):
    req = urllib.request.Request(url, headers={"User-Agent": "spark-statsd/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "ignore")


def _parse_prom_metric(text, name):
    # Match metric line with optional labels
    pat = re.compile(rf"^{re.escape(name)}(?:\{{([^}}]*)\}})?\s+([0-9.eE+-]+)$", re.MULTILINE)
    total = 0.0
    found = False
    model = None
    for m in pat.finditer(text):
        found = True
        total += float(m.group(2))
        if m.group(1) and model is None:
            mm = re.search(r'model_name="([^"]+)"', m.group(1))
            if mm:
                model = mm.group(1)
    return (total if found else None), model


def _read_inference(now):
    global _PREV_GEN_TOKENS, _PREV_PROMPT_TOKENS
    for port in POLL_PORTS:
        # 1. Try /v1/models first to confirm port is serving
        model_id = None
        max_ctx = None
        try:
            raw_m = _http_get(f"http://127.0.0.1:{port}/v1/models", timeout=0.5)
            dm = json.loads(raw_m)
            data = dm.get("data") or []
            if data:
                model_id = data[0].get("id")
                max_ctx = data[0].get("max_model_len")
        except Exception:
            continue

        # 2. Try Prometheus /metrics (vLLM / llama-server)
        gen_tps = 0.0
        prompt_tps = 0.0
        running = 0
        waiting = 0
        kv_pct = 0.0
        prefix_hit_pct = None
        spec_accept_len = None
        total_gen_tokens = 0
        total_prompt_tokens = 0
        engine = "vllm"

        try:
            prom = _http_get(f"http://127.0.0.1:{port}/metrics", timeout=0.6)
            if "hibana_" in prom:
                engine = "hibana"
                r_val, m_prom = _parse_prom_metric(prom, "hibana_running")
                w_val, _ = _parse_prom_metric(prom, "hibana_queued")
                gen_tot, _ = _parse_prom_metric(prom, "hibana_decode_tokens")
                prm_tot, _ = _parse_prom_metric(prom, "hibana_prefill_tokens")
                kv_val = None
                ph_hits = None
                ph_q = None
                sp_acc = None
                sp_drf = None
                try:
                    info = json.loads(_http_get(f"http://127.0.0.1:{port}/get_server_info", timeout=0.6))
                    sp = info.get("spec_stats") or {}
                    tpr = sp.get("tokens_per_round")
                    if tpr and tpr > 0:
                        spec_accept_len = round(float(tpr), 2)
                    sched = info.get("scheduler") or {}
                    cache = sched.get("cache") or {}
                    ch = cache.get("hits") or 0
                    cm = cache.get("misses") or 0
                    if ch + cm > 0:
                        prefix_hit_pct = round(100.0 * ch / (ch + cm), 1)
                    kv_pages = info.get("kv_pages") or 0
                    cached_toks = cache.get("cached_tokens") or 0
                    if kv_pages > 0:
                        kv_val = min(cached_toks / kv_pages, 1.0)
                except Exception:
                    pass
            elif "tensorfold:" in prom:
                engine = "tensorfold"
                r_val, m_prom = _parse_prom_metric(prom, "tensorfold:num_requests_running")
                if r_val is None:
                    r_val, m_prom = _parse_prom_metric(prom, "tensorfold:requests_running")
                w_val, _ = _parse_prom_metric(prom, "tensorfold:num_requests_waiting")
                if w_val is None:
                    w_val, _ = _parse_prom_metric(prom, "tensorfold:requests_waiting")
                kv_val, _ = _parse_prom_metric(prom, "tensorfold:kv_cache_usage_perc")
                if kv_val is None:
                    kv_val, _ = _parse_prom_metric(prom, "tensorfold:kv_cache_usage_ratio")
                gen_fin, _ = _parse_prom_metric(prom, "tensorfold:generation_tokens_total")
                gen_run, _ = _parse_prom_metric(prom, "tensorfold:generation_tokens_running")
                gen_tot = (gen_fin or 0.0) + (gen_run or 0.0) if (gen_fin is not None or gen_run is not None) else None
                prm_tot, _ = _parse_prom_metric(prom, "tensorfold:prompt_tokens_total")
                ph_hits, _ = _parse_prom_metric(prom, "tensorfold:prefix_cache_hits_total")
                ph_q, _ = _parse_prom_metric(prom, "tensorfold:prefix_cache_queries_total")
                rounds_tot, _ = _parse_prom_metric(prom, "tensorfold:decode_rounds_total")
                if gen_fin and rounds_tot and rounds_tot > 0:
                    spec_accept_len = round(gen_fin / rounds_tot, 2)
                sp_acc = None
                sp_drf = None
            else:
                r_val, m_prom = _parse_prom_metric(prom, "vllm:num_requests_running")
                w_val, _ = _parse_prom_metric(prom, "vllm:num_requests_waiting")
                kv_val, _ = _parse_prom_metric(prom, "vllm:kv_cache_usage_perc")
                if kv_val is None:
                    kv_val, _ = _parse_prom_metric(prom, "vllm:gpu_cache_usage_perc")
                gen_tot, _ = _parse_prom_metric(prom, "vllm:generation_tokens_total")
                prm_tot, _ = _parse_prom_metric(prom, "vllm:prompt_tokens_total")
                ph_hits, _ = _parse_prom_metric(prom, "vllm:prefix_cache_hits_total")
                ph_q, _ = _parse_prom_metric(prom, "vllm:prefix_cache_queries_total")
                sp_acc, _ = _parse_prom_metric(prom, "vllm:spec_decode_num_accepted_tokens_total")
                sp_drf, _ = _parse_prom_metric(prom, "vllm:spec_decode_num_drafts_total")

            if m_prom and not model_id:
                model_id = m_prom
            if r_val is not None:
                running = int(r_val)
            if w_val is not None:
                waiting = int(w_val)
            if kv_val is not None:
                kv_pct = round(min(kv_val * 100.0, 100.0), 1)
            if ph_hits is not None and ph_q and ph_q > 0:
                prefix_hit_pct = round(ph_hits / ph_q * 100.0, 1)
            if sp_acc is not None and sp_drf and sp_drf > 0:
                spec_accept_len = round(1.0 + (sp_acc / sp_drf), 2)

            key = (port, model_id or "")
            if gen_tot is not None:
                total_gen_tokens = int(gen_tot)
                prev = _PREV_GEN_TOKENS.get(key)
                if prev is not None and now > prev[0] and gen_tot >= prev[1]:
                    gen_tps = round((gen_tot - prev[1]) / (now - prev[0]), 1)
                _PREV_GEN_TOKENS[key] = (now, gen_tot)
            if prm_tot is not None:
                total_prompt_tokens = int(prm_tot)
                prevp = _PREV_PROMPT_TOKENS.get(key)
                if prevp is not None and now > prevp[0] and prm_tot >= prevp[1]:
                    prompt_tps = round((prm_tot - prevp[1]) / (now - prevp[0]), 1)
                _PREV_PROMPT_TOKENS[key] = (now, prm_tot)
        except Exception:
            engine = "server"

        return {
            "serving": True,
            "engine": engine,
            "port": port,
            "model": model_id or "unknown",
            "max_ctx": max_ctx,
            "gen_tps": gen_tps,
            "prompt_tps": prompt_tps,
            "running_reqs": running,
            "waiting_reqs": waiting,
            "kv_cache_pct": kv_pct,
            "prefix_hit_pct": prefix_hit_pct,
            "spec_accept_len": spec_accept_len,
            "total_gen_tokens": total_gen_tokens,
            "total_prompt_tokens": total_prompt_tokens,
        }

    # Check if this node is a TP=2 worker (dsv41-exl3-worker running without HTTP port)
    try:
        out = subprocess.check_output(
            ["docker", "ps", "--filter", "status=running", "--format", "{{.Names}}"],
            stderr=subprocess.DEVNULL,
            timeout=1.5,
            text=True,
        )
        names = [n.strip() for n in out.splitlines() if n.strip()]
        if "dsv41-exl3-worker" in names:
            return {
                "serving": True,
                "engine": "tp2-worker",
                "port": None,
                "model": "deepseek-v4.1-flash (TP=2)",
                "max_ctx": 600000,
                "gen_tps": 0.0,
                "prompt_tps": 0.0,
                "running_reqs": 0,
                "waiting_reqs": 0,
                "kv_cache_pct": 0.0,
                "prefix_hit_pct": None,
                "spec_accept_len": None,
                "total_gen_tokens": 0,
                "total_prompt_tokens": 0,
            }
    except Exception:
        pass

    return {
        "serving": False,
        "engine": "idle",
        "port": None,
        "model": "Idle",
        "max_ctx": None,
        "gen_tps": 0.0,
        "prompt_tps": 0.0,
        "running_reqs": 0,
        "waiting_reqs": 0,
        "kv_cache_pct": 0.0,
        "prefix_hit_pct": None,
        "spec_accept_len": None,
        "total_gen_tokens": 0,
        "total_prompt_tokens": 0,
    }


def collect_stats():
    global _LAST_SAMPLE, _LAST_TS
    now = time.monotonic()
    with _LOCK:
        if _LAST_SAMPLE is not None and (now - _LAST_TS) < CACHE_TTL:
            return _LAST_SAMPLE
        data = {
            "hostname": socket.gethostname(),
            "ts": int(time.time()),
            "gpu": _read_gpu(),
            "memory": _read_meminfo(),
            "system": _read_uptime_and_load(),
            "inference": _read_inference(now),
        }
        _LAST_SAMPLE = data
        _LAST_TS = now
        return data


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return  # silent

    def do_GET(self):
        if self.path in ("/stats", "/health", "/"):
            payload = json.dumps(collect_stats()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.send_response(404)
            self.end_headers()


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    server.daemon_threads = True
    server.serve_forever()
