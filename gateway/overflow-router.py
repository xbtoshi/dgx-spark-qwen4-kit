#!/usr/bin/env python3
"""
overflow-router.py — Lightweight dual-DGX-Spark OpenAI API router with
least-inflight burst overflow and 3-second health-probe failover.

Routes virtual models across a hybrid pair of Qwen4-family Spark nodes:
  - `auto` / `auto-coding` / `auto-reasoning` -> prefers SPARK1 (e.g. TensorFold FP8 512K),
    automatically overflows burst requests to SPARK2 when SPARK1 is busy or down.
  - `auto-fast` / `auto-security` -> prefers SPARK2 (e.g. Hibana NVFP4 + DFlash2),
    automatically overflows burst requests to SPARK1 when SPARK2 is busy or down.
  - Explicit model IDs -> forwarded directly to the node serving that model.

Requires: fastapi, httpx, uvicorn (or `pip install fastapi httpx uvicorn`)
Usage:
  SPARK1_URL=http://127.0.0.1:8001 SPARK2_URL=http://spark-2.local:8002 \
    uvicorn overflow-router:app --host 0.0.0.0 --port 8080
"""

import json
import os
import time
from typing import Dict, Optional, Tuple

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

SPARK1_URL = os.getenv("SPARK1_URL", "http://127.0.0.1:8001").rstrip("/")
SPARK2_URL = os.getenv("SPARK2_URL", "http://127.0.0.1:8002").rstrip("/")
API_KEY = os.getenv("SPARK_API_KEY", "").strip()
OVERFLOW_THRESHOLD = int(os.getenv("SPARK_OVERFLOW_THRESHOLD", "1"))
PROBE_TTL = float(os.getenv("SPARK_PROBE_TTL", "3.0"))

BACKENDS = {"spark1": SPARK1_URL, "spark2": SPARK2_URL}
INFLIGHT: Dict[str, int] = {"spark1": 0, "spark2": 0}
_PROBE_CACHE: Dict[str, Tuple[float, Optional[str]]] = {}
_CLIENT = httpx.AsyncClient(timeout=httpx.Timeout(connect=5.0, read=300.0, write=30.0, pool=10.0))

app = FastAPI(title="DGX Spark Dual-Node Overflow Router")


def _check_auth(authorization: Optional[str]):
    if not API_KEY:
        return
    if not authorization or authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer token")


async def _probe_backend(name: str) -> Optional[str]:
    now = time.monotonic()
    cached = _PROBE_CACHE.get(name)
    if cached and (now - cached[0]) < PROBE_TTL:
        return cached[1]
    model_id = None
    try:
        r = await _CLIENT.get(f"{BACKENDS[name]}/v1/models", timeout=2.0)
        if r.status_code == 200:
            data = r.json().get("data") or []
            if data:
                model_id = data[0].get("id")
    except Exception:
        model_id = None
    _PROBE_CACHE[name] = (now, model_id)
    return model_id


async def _live_backends() -> Dict[str, str]:
    live: Dict[str, str] = {}
    for name in ("spark1", "spark2"):
        mid = await _probe_backend(name)
        if mid:
            live[name] = mid
    return live


async def _select_backend(requested_model: str) -> Tuple[str, str, str]:
    live = await _live_backends()
    if not live:
        raise HTTPException(status_code=503, detail="No live Spark inference backends available")

    m = (requested_model or "auto").strip().lower()
    if m in ("auto", "auto-coding", "auto-reasoning", "spark-auto"):
        primary, secondary = "spark1", "spark2"
    elif m in ("auto-fast", "auto-security"):
        primary, secondary = "spark2", "spark1"
    else:
        for name, mid in live.items():
            if mid.lower() == m:
                return name, BACKENDS[name], mid
        primary, secondary = "spark1", "spark2"

    chosen = primary if primary in live else secondary
    other = secondary if chosen == primary else primary
    if (
        other in live
        and INFLIGHT[chosen] >= OVERFLOW_THRESHOLD
        and INFLIGHT[other] < INFLIGHT[chosen]
    ):
        chosen = other
    return chosen, BACKENDS[chosen], live[chosen]


@app.get("/health")
async def health():
    live = await _live_backends()
    return {
        "status": "ok" if live else "degraded",
        "backends": {k: (k in live) for k in ("spark1", "spark2")},
        "models": live,
        "inflight": dict(INFLIGHT),
    }


@app.get("/v1/models")
async def list_models(authorization: Optional[str] = Header(default=None)):
    _check_auth(authorization)
    live = await _live_backends()
    ts = int(time.time())
    items = [{"id": vid, "object": "model", "created": ts, "owned_by": "spark-router"} for vid in ("auto", "auto-coding", "auto-fast", "auto-security")]
    for mid in live.values():
        items.append({"id": mid, "object": "model", "created": ts, "owned_by": "spark-backend"})
    return {"object": "list", "data": items}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request, authorization: Optional[str] = Header(default=None)):
    _check_auth(authorization)
    body = await request.json()
    name, base_url, target_model = await _select_backend(body.get("model", "auto"))
    body["model"] = target_model
    is_stream = bool(body.get("stream", False))

    INFLIGHT[name] += 1
    if not is_stream:
        try:
            r = await _CLIENT.post(f"{base_url}/v1/chat/completions", json=body)
            return JSONResponse(status_code=r.status_code, content=r.json(), headers={"X-Spark-Node": name})
        finally:
            INFLIGHT[name] = max(0, INFLIGHT[name] - 1)

    async def stream_gen():
        try:
            async with _CLIENT.stream("POST", f"{base_url}/v1/chat/completions", json=body) as r:
                async for chunk in r.aiter_bytes():
                    yield chunk
        finally:
            INFLIGHT[name] = max(0, INFLIGHT[name] - 1)

    return StreamingResponse(stream_gen(), media_type="text/event-stream", headers={"X-Spark-Node": name})
