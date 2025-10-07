# src/parentai/streaming.py
import json
import logging
import re
from typing import AsyncGenerator, List, Dict

from .mistral_client import stream_chat, post_chat
from .utils import trim_overlap
from .config import STOP_TOKEN, TOP_P, MISTRAL_MODEL

logger = logging.getLogger(__name__)


def _ends_with_sentence(text: str) -> bool:
    if not text or not text.strip():
        return False
    return bool(re.search(r"[\.!\;\…]\s*$", text.strip()))


async def _stream_tail_completion(total_output: str, model: str) -> str:
    """
    Μικρή κλήση για να κλείσει η τελευταία πρόταση, αν έχει μείνει κομμένη.
    Επιστρέφει τις λίγες λέξεις που λείπουν (ή "" αν δεν χρειάζεται/αποτύχει).
    """
    ctx = total_output[-600:] if total_output else ""
    if not ctx:
        return ""
    system = (
        "Συμπλήρωσε ΜΟΝΟ τις ελάχιστες λέξεις που λείπουν ώστε να ολοκληρωθεί η τελευταία πρόταση. "
        "Μην επαναλάβεις υπάρχον κείμενο. Μην ξεκινήσεις νέα πρόταση. Μέγιστο 3–15 λέξεις."
    )
    msgs = [
        {"role": "system", "content": system},
        {"role": "user", "content": ctx},
    ]
    try:
        data = await post_chat(msgs, model or MISTRAL_MODEL, temperature=0.3, max_tokens=40, extra={"top_p": TOP_P})
        add = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        add = add.strip()
        if not add:
            return ""
        if STOP_TOKEN in add:
            add = add.split(STOP_TOKEN, 1)[0].strip()
        add = trim_overlap(total_output, add).strip()
        # κόψε αν “ξέφυγε” σε δεύτερη πρόταση
        m = re.search(r"[\.!\;\…]", add)
        if m:
            add = add[: m.end()]
        return add
    except Exception as e:
        logger.debug("Stream tail completion failed: %s", e)
        return ""


async def sse_stream_generator(
    messages: List[Dict],
    model: str,
    temperature: float,
    max_tokens: int,
    max_loops: int = 4,
) -> AsyncGenerator[bytes, None]:
    model = model or MISTRAL_MODEL

    collected = ""
    total_output = ""  # κρατά ΟΛΟ το κείμενο που στείλαμε
    loops = 0
    stop_reached = False
    cur_messages = list(messages)

    while True:
        extras = {
            "top_p": TOP_P,
            # Δεν περνάμε stop, για να μπορέσει να εμφανιστεί το STOP_TOKEN αν το γράψει το μοντέλο.
        }

        try:
            resp_ctx = stream_chat(cur_messages, model, temperature, max_tokens, extra=extras)
        except Exception as e:
            logger.exception("stream_chat failed to open stream: %s", e)
            # Δώσε τουλάχιστον το μέχρι τώρα output
            if total_output and not _ends_with_sentence(total_output):
                add = await _stream_tail_completion(total_output, model)
                if add:
                    total_output += ("" if total_output.endswith((" ", "\n")) else " ") + add
                    yield b"data: " + json.dumps({"delta": add}).encode("utf-8") + b"\n\n"
            break

        try:
            async with resp_ctx as resp:
                if resp.status_code != 200:
                    text = await resp.aread()
                    try:
                        body = json.loads(text.decode("utf-8", errors="ignore"))
                    except Exception:
                        body = text.decode("utf-8", errors="ignore")
                    logger.error("Mistral upstream error (stream) status=%s body=%s", resp.status_code, body)
                    # Προσπάθησε να κλείσεις κομμένη πρόταση αν έχεις ήδη υλικό
                    if total_output and not _ends_with_sentence(total_output):
                        add = await _stream_tail_completion(total_output, model)
                        if add:
                            total_output += ("" if total_output.endswith((" ", "\n")) else " ") + add
                            yield b"data: " + json.dumps({"delta": add}).encode("utf-8") + b"\n\n"
                    break

                async for raw_line in resp.aiter_lines():
                    if not raw_line or not raw_line.startswith("data:"):
                        continue
                    datum = raw_line[len("data:"):].strip()
                    if datum == "[DONE]":
                        break

                    try:
                        obj = json.loads(datum)
                        ch0 = (obj.get("choices") or [{}])[0]
                        delta = (ch0.get("delta") or {}).get("content") or ch0.get("message", {}).get("content") or ""
                    except Exception:
                        delta = datum

                    if not delta:
                        continue

                    if STOP_TOKEN in delta:
                        stop_index = delta.find(STOP_TOKEN)
                        delta = delta[:stop_index]

                    trimmed = trim_overlap(collected, delta)
                    if trimmed:
                        collected += trimmed
                        total_output += trimmed
                        yield b"data: " + json.dumps({"delta": trimmed}).encode("utf-8") + b"\n\n"

                    # Αν εντοπίστηκε STOP μέσα στο ίδιο chunk, θεωρούμε ότι τελειώσαμε
                    if STOP_TOKEN in (obj.get("choices", [{}])[0].get("delta", {}).get("content", "") if isinstance(obj, dict) else ""):
                        stop_reached = True
                        break

        except Exception as e:
            logger.exception("Error while reading stream: %s", e)
            # Τελείωσε ευγενικά την τελευταία πρόταση αν γίνεται
            if total_output and not _ends_with_sentence(total_output):
                add = await _stream_tail_completion(total_output, model)
                if add:
                    total_output += ("" if total_output.endswith((" ", "\n")) else " ") + add
                    yield b"data: " + json.dumps({"delta": add}).encode("utf-8") + b"\n\n"
            break

        if stop_reached:
            break

        loops += 1
        if loops >= max_loops:
            break

        if not collected:
            break

        # prepare continuation
        short_collected = collected[-2000:]
        cur_messages = cur_messages + [
            {"role": "assistant", "content": short_collected},
            {"role": "user", "content": f"Συνέχισε ΑΚΡΙΒΩΣ από εκεί που σταμάτησες, χωρίς επανάληψη. Όταν ολοκληρώσεις, γράψε {STOP_TOKEN} σε νέα γραμμή και σταμάτα."},
        ]
        collected = ""

    # Αν το τελικό output είναι κομμένο, προσπάθησε μια μικρή συμπλήρωση ακόμα
    if total_output and not _ends_with_sentence(total_output):
        add = await _stream_tail_completion(total_output, model)
        if add:
            total_output += ("" if total_output.endswith((" ", "\n")) else " ") + add
            yield b"data: " + json.dumps({"delta": add}).encode("utf-8") + b"\n\n"

    # Τέλος SSE
    yield b"data: [DONE]\n\n"