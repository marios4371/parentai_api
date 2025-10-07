# src/parentai/mistral_client.py
import httpx
import logging
import json
from fastapi import HTTPException
from typing import Optional
from .config import MISTRAL_API_BASE, MISTRAL_API_KEY, HTTPX_TIMEOUT

logger = logging.getLogger(__name__)

_client: Optional[httpx.AsyncClient] = None

def init_client():
    """Initialize global httpx AsyncClient if needed."""
    global _client
    if _client is None:
        _client = httpx.AsyncClient(timeout=HTTPX_TIMEOUT)

async def close_client():
    """Close global client when app shuts down."""
    global _client
    if _client:
        try:
            await _client.aclose()
        finally:
            _client = None

async def post_chat(messages, model, temperature, max_tokens, extra=None):
    if not MISTRAL_API_KEY:
        raise RuntimeError("Missing MISTRAL_API_KEY")
    if _client is None:
        init_client()

    url = f"{MISTRAL_API_BASE.rstrip('/')}/v1/chat/completions"
    headers = {"Authorization": f"Bearer {MISTRAL_API_KEY}", "Content-Type": "application/json"}

    payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    if extra and isinstance(extra, dict):
        payload.update(extra)

    cleaned_payload = {k: v for k, v in payload.items() if v is not None}
    try:
        preview = [
            {"role": m.get("role"), "content": (m.get("content") or "")[:160]}
            for m in messages[-4:]
        ]
        logger.debug("POST to Mistral (cleaned): model=%s temp=%s max_tokens=%s extra_keys=%s last_msgs_preview=%s",
                    cleaned_payload.get("model"), cleaned_payload.get("temperature"), cleaned_payload.get("max_tokens"),
                    [k for k in cleaned_payload.keys() if k not in ("model","messages","temperature","max_tokens")],
                    preview)
    except Exception:
        logger.debug("POST to Mistral (cleaned)")

    resp = await _client.post(url, headers=headers, json=cleaned_payload)
    text = resp.text
    try:
        data = resp.json()
    except Exception:
        data = None

    if resp.status_code != 200:
        logger.error("Mistral upstream error status=%s body=%s", resp.status_code, text)
        detail = data if isinstance(data, dict) else {"raw": text}
        raise HTTPException(status_code=502, detail={"mistral_status": resp.status_code, "mistral_body": detail})

    return data

def stream_chat(messages, model, temperature, max_tokens, extra=None):
    """
    Return the AsyncGeneratorContextManager from httpx.AsyncClient.stream.
    Caller should NOT await this function; instead:
        resp_ctx = stream_chat(...)
        async with resp_ctx as resp:
            async for line in resp.aiter_lines(): ...
    """
    if not MISTRAL_API_KEY:
        raise RuntimeError("Missing MISTRAL_API_KEY")
    if _client is None:
        init_client()

    url = f"{MISTRAL_API_BASE.rstrip('/')}/v1/chat/completions"
    headers = {"Authorization": f"Bearer {MISTRAL_API_KEY}", "Content-Type": "application/json"}

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }
    if extra and isinstance(extra, dict):
        payload.update(extra)

    cleaned_payload = {k: v for k, v in payload.items() if v is not None}

    # Debug preview για το streaming payload
    try:
        preview = [
            {"role": m.get("role"), "content": (m.get("content") or "")[:160]}
            for m in messages[-4:]
        ]
        extra_keys = [k for k in cleaned_payload.keys() if k not in ("model","messages","temperature","max_tokens","stream")]
        logger.debug("STREAM to Mistral: model=%s temp=%s max_tokens=%s stream=%s extra_keys=%s last_msgs_preview=%s",
                    cleaned_payload.get("model"), cleaned_payload.get("temperature"), cleaned_payload.get("max_tokens"),
                    cleaned_payload.get("stream"), extra_keys, preview)
    except Exception:
        logger.debug("STREAM to Mistral")

    # **Do not await** here — return the context manager
    return _client.stream("POST", url, headers=headers, json=cleaned_payload)