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
    logger.debug("POST to Mistral (cleaned): %s", cleaned_payload)

    resp = await _client.post(url, headers=headers, json=cleaned_payload)
    text = resp.text
    try:
        data = resp.json()
    except Exception:
        data = None

    if resp.status_code != 200:
        # Πλούσιο logging για debugging
        logger.error("Mistral upstream error status=%s body=%s", resp.status_code, text)
        # Αν υπάρχει δομή JSON στο body, περιέλαβε την στο exception detail
        detail = data if isinstance(data, dict) else {"raw": text}
        # Raise HTTPException so FastAPI returns a useful 502 with upstream details in dev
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
    # **Do not await** here — return the context manager
    return _client.stream("POST", url, headers=headers, json=cleaned_payload)
