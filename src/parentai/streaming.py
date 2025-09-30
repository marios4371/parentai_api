# src/parentai/streaming.py
import json
import logging
from typing import AsyncGenerator, List, Dict

from .mistral_client import stream_chat
from .utils import trim_overlap
from .config import STOP_TOKEN, TOP_P, FREQ_PENALTY, PRES_PENALTY

logger = logging.getLogger(__name__)


async def sse_stream_generator(
    messages: List[Dict],
    model: str,
    temperature: float,
    max_tokens: int,
    max_loops: int = 4,
) -> AsyncGenerator[bytes, None]:
    """
    SSE streaming generator που καλείται από το endpoint /chat/stream.
    Επιστρέφει bytes με events μορφής `data: {...}\n\n`.
    Κάνει dedupe με trim_overlap, ανιχνεύει STOP_TOKEN και υποστηρίζει
    autcontinuation up to max_loops.
    """
    collected = ""
    loops = 0
    cur_messages = list(messages)

    while True:
        # payload extras — αν ο upstream υποστηρίζει αυτά τα fields
        extras = {
            "top_p": TOP_P,
            "frequency_penalty": FREQ_PENALTY,
            "presence_penalty": PRES_PENALTY,
            "stop": [STOP_TOKEN],
        }

        try:
            # stream_chat επιστρέφει context manager για httpx stream
            resp_ctx = stream_chat(cur_messages, model, temperature, max_tokens, extra=extras)
        except Exception as e:
            logger.exception("stream_chat failed to open stream: %s", e)
            yield b"data: " + json.dumps({"error": f"Network/open stream error: {str(e)}"}).encode("utf-8") + b"\n\n"
            break

        try:
            async with resp_ctx as resp:
                if resp.status_code != 200:
                    text = await resp.aread()
                    try:
                        body = json.loads(text.decode("utf-8", errors="ignore"))
                    except Exception:
                        body = text.decode("utf-8", errors="ignore")
                    yield b"data: " + json.dumps({"error": "mistral_upstream_error", "status": resp.status_code, "body": body}).encode("utf-8") + b"\n\n"
                    break

                async for raw_line in resp.aiter_lines():
                    if not raw_line or not raw_line.startswith("data:"):
                        continue
                    datum = raw_line[len("data:"):].strip()
                    if datum == "[DONE]":
                        # upstream finished streaming
                        break

                    # try parse JSON chunk
                    try:
                        obj = json.loads(datum)
                    except Exception:
                        # non-json fallback: treat datum as plain text delta
                        trimmed = trim_overlap(collected, datum)
                        if trimmed:
                            collected += trimmed
                            yield b"data: " + json.dumps({"delta": trimmed}).encode("utf-8") + b"\n\n"
                        continue

                    ch0 = (obj.get("choices") or [{}])[0]
                    delta = (ch0.get("delta") or {}).get("content") or ch0.get("message", {}).get("content") or ""
                    if not delta:
                        continue

                    # stop token inside delta?
                    if STOP_TOKEN in delta:
                        stop_index = delta.find(STOP_TOKEN)
                        delta = delta[:stop_index]
                        trimmed = trim_overlap(collected, delta)
                        if trimmed:
                            collected += trimmed
                            yield b"data: " + json.dumps({"delta": trimmed}).encode("utf-8") + b"\n\n"
                        # we've reached stop token -> finish this loop
                        break

                    # normal delta handling with dedupe
                    trimmed = trim_overlap(collected, delta)
                    if trimmed:
                        collected += trimmed
                        yield b"data: " + json.dumps({"delta": trimmed}).encode("utf-8") + b"\n\n"

        except Exception as e:
            logger.exception("Error while reading stream: %s", e)
            yield b"data: " + json.dumps({"error": f"Stream read error: {str(e)}"}).encode("utf-8") + b"\n\n"
            break

        # increment loop counter and check exit conditions
        loops += 1
        if loops >= max_loops:
            logger.debug("Reached max_loops=%s, stopping stream auto-continue", max_loops)
            break

        # if nothing was collected this round, stop
        if not collected:
            break

        # prepare continuation: append assistant content and ask to continue precisely
        cur_messages = cur_messages + [
            {"role": "assistant", "content": collected},
            {"role": "user", "content": f"Συνέχισε ΑΚΡΙΒΩΣ από εκεί που σταμάτησες. Όταν ολοκληρώσεις, γράψε {STOP_TOKEN} σε νέα γραμμή και σταμάτα."}
        ]
        collected = ""

    # signal done for SSE consumer
    yield b"data: [DONE]\n\n"
