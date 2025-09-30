import os
import json
import logging
from typing import Optional, AsyncGenerator

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

# Προαιρετικό tokenizer
try:
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from mistral_common.protocol.instruct.messages import UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    MISTRAL_COMMON_AVAILABLE = True
except Exception:
    MISTRAL_COMMON_AVAILABLE = False

load_dotenv()

PROVIDER = os.getenv("PROVIDER", "mistral").strip().lower()

# Mistral
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
MISTRAL_API_BASE = os.getenv("MISTRAL_API_BASE", "https://api.mistral.ai")
MISTRAL_MODEL = os.getenv("MISTRAL_MODEL", "open-mistral-7b")

# Defaults (μεγαλύτερα όρια για πλήρη απάντηση)
DEFAULT_MAX_NEW_TOKENS = int(os.getenv("DEFAULT_MAX_NEW_TOKENS", "768"))
DEFAULT_TEMPERATURE = float(os.getenv("DEFAULT_TEMPERATURE", "0.4"))
# Μείωσε λίγο για να αποφύγουμε υπερβολικά πολλαπλά continue
MAX_CONTINUE_LOOPS = int(os.getenv("MAX_CONTINUE_LOOPS", "4"))

# Stop token και όρια συνολικών tokens (προσεγγιστικά)
STOP_TOKEN = os.getenv("STOP_TOKEN", "<<END>>")
MAX_TOTAL_TOKENS = int(os.getenv("MAX_TOTAL_TOKENS", "2048"))
TOP_P = float(os.getenv("TOP_P", "0.95"))
FREQ_PENALTY = float(os.getenv("FREQ_PENALTY", "0.0"))
PRES_PENALTY = float(os.getenv("PRES_PENALTY", "0.0"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

app = FastAPI(title="parentAI LLM proxy service (prompt-engineered)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # σφίξε το σε prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client: Optional[httpx.AsyncClient] = None

@app.on_event("startup")
async def on_startup():
    global client
    client = httpx.AsyncClient(timeout=90.0)

@app.on_event("shutdown")
async def on_shutdown():
    global client
    if client:
      await client.aclose()
      client = None

# ----------------- Helpers -----------------
def default_system_prompt():
    """
    Πιο αυστηρό και δομημένο system prompt για στοχευμένες, σύντομες, και τελικές απαντήσεις.
    Περιλαμβάνει ρητές απαιτήσεις μορφής, όρια μήκους και το stop token που ζητάμε πάντα.
    """
    return (
        "Είσαι σύμβουλος γονεϊκότητας με πρακτικές, evidence-aware απαντήσεις. "
        "Απαντάς ΜΟΝΟ σε θέματα γονεϊκότητας (όρια, εκρήξεις θυμού, ρουτίνες, επικοινωνία). "
        "Κάθε απάντηση πρέπει να ακολουθεί αυτή τη δομή:\n"
        "1) Σύντομη απάντηση — 1 παράγραφος, μέχρι 100 λέξεις.\n"
        "2) Βήματα προς δράση — αριθμημένη λίστα 3-6 σημείων, κάθε σημείο 1 πρόταση.\n"
        "3) ΣΥΜΠΕΡΑΣΜΑ — 1-2 προτάσεις σαφές συμπέρασμα.\n"
        "4) Τέλος: Γράψε μόνο το stop token %s σε νέα γραμμή και σταμάτησε.\n"
        "Αν η ερώτηση είναι εκτός θέματος, απάντησε με 'Εκτός θέματος' και τέλος. "
        "Μην ζητάς παραπάνω διευκρινίσεις — αν χρειάζεται, δώσε 1 σύντομη ερώτηση."
    ) % STOP_TOKEN

def normalize_messages(incoming) -> list:
    out = []
    if not isinstance(incoming, list):
        return out
    for m in incoming:
        try:
            role = str(m.get("role") or "").strip().lower()
            content = str(m.get("content") or "").strip()
            if role in ("user","assistant","system") and content:
                out.append({"role": role, "content": content})
            elif role == "bot" and content:
                out.append({"role": "assistant", "content": content})
        except Exception:
            continue
    return out

def trim_overlap(prev_text: str, new_delta: str, max_check: int = 400) -> str:
    """
    Αφαιρεί επικαλύψεις ώστε να αποφεύγεται επανάληψη.
    """
    if not prev_text or not new_delta:
        return new_delta
    max_k = min(len(prev_text), max_check, len(new_delta))
    for k in range(max_k, 0, -1):
        if new_delta.startswith(prev_text[-k:]):
            return new_delta[k:]
    return new_delta

async def mistral_chat_raw(messages, model, temperature, max_tokens):
    if not MISTRAL_API_KEY:
        raise HTTPException(status_code=500, detail="Missing MISTRAL_API_KEY")
    if client is None:
        raise HTTPException(status_code=500, detail="HTTP client not initialized")

    url = f"{MISTRAL_API_BASE.rstrip('/')}/v1/chat/completions"
    headers = {"Authorization": f"Bearer {MISTRAL_API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        # Προσθέτουμε μερικές παραμέτρους για περισσότερη ελεγχόμενη συμπεριφορά
        "top_p": TOP_P,
        "frequency_penalty": FREQ_PENALTY,
        "presence_penalty": PRES_PENALTY,
        "stop": [STOP_TOKEN],
    }
    resp = await client.post(url, headers=headers, json=payload)
    text = resp.text
    try:
        data = resp.json()
    except Exception:
        data = None
    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail={"error":"mistral_upstream_error","status":resp.status_code,"body":data or text})
    return data

async def mistral_complete_with_autocontinue(messages, model, temperature, max_tokens, max_loops=MAX_CONTINUE_LOOPS):
    """
    Μη-streaming εκδοχή με βελτιωμένους ελέγχους για να αποφύγουμε endless responses:
    - Ελέγχουμε για stop token μέσα στην απάντηση
    - Μετράμε «no progress» και τελειώνουμε αν δεν υπάρχει νέα πληροφορία
    - Προσεγγιστικός έλεγχος συνολικών tokens
    """
    # Προσπάθεια για ακριβέστερη μέτρηση tokens αν υπάρχει tokenizer
    def approx_tokens(text: str) -> int:
        if not text:
            return 0
        if MISTRAL_COMMON_AVAILABLE:
            try:
                tok = MistralTokenizer.v1()
                # απλή κωδικοποίηση για εκτίμηση
                enc = tok.encode(text)
                return len(enc.tokens)
            except Exception:
                pass
        # fallback: ~4 chars = 1 token (προσεγγιστικά)
        return max(1, len(text) // 4)

    full_text = ""
    cur_messages = list(messages)
    loops = 0
    no_progress = 0
    total_tokens_used = 0

    while True:
        data = await mistral_chat_raw(cur_messages, model, temperature, max_tokens)
        chunk = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""

        # άμεσος έλεγχος για το stop token μέσα σε chunk
        if STOP_TOKEN in chunk:
            # κρατάμε μέχρι το stop token
            stop_index = chunk.find(STOP_TOKEN)
            chunk = chunk[:stop_index]
            trimmed = trim_overlap(full_text, chunk)
            full_text += trimmed
            break

        trimmed = trim_overlap(full_text, chunk)
        if trimmed:
            full_text += trimmed
            no_progress = 0
        else:
            no_progress += 1

        # ενημέρωση tokens
        added_tokens = approx_tokens(trimmed)
        total_tokens_used += added_tokens

        finish = ((data.get("choices") or [{}])[0]).get("finish_reason")
        if finish and finish != "length":
            break

        loops += 1
        if loops >= max_loops:
            break

        # αν δεν βλέπουμε πρόοδο σε 2 συνεχόμενους γύρους, κόβουμε
        if no_progress >= 2:
            break

        # περιορισμός συνολικών tokens
        if total_tokens_used >= MAX_TOTAL_TOKENS:
            break

        # Ζήτα συνέχεια χωρίς επανάληψη, με σαφέστερες οδηγίες και stop token
        cur_messages = cur_messages + [
            {"role": "assistant", "content": chunk},
            {"role": "user", "content": f"Συνέχισε ΑΠΟ ΕΚΕΙ ΠΟΥ ΣΤΑΜΑΤΗΣΕΣ, χωρίς επανάληψη προηγούμενων σημείων. "
                                         f"Αν είναι λίστα, συνέχισε με το επόμενο νούμερο. Όταν ολοκληρώσεις, γράψε {STOP_TOKEN} σε νέα γραμμή και σταμάτα."}
        ]
    return full_text

async def sse_generator_to_mistral(messages, model, temperature, max_tokens, max_loops=MAX_CONTINUE_LOOPS) -> AsyncGenerator[bytes, None]:
    """
    SSE streaming με dedupe overlap. Προσθέσαμε έλεγχο για stop token, no-progress και όρια συνολικών tokens.
    """
    if not MISTRAL_API_KEY:
        yield b"data: " + json.dumps({"error": "Missing MISTRAL_API_KEY"}).encode("utf-8") + b"\n\n"
        return

    base_url = f"{MISTRAL_API_BASE.rstrip('/')}/v1/chat/completions"
    headers = {"Authorization": f"Bearer {MISTRAL_API_KEY}", "Content-Type": "application/json"}

    collected = ""
    loops = 0
    cur_messages = list(messages)
    total_tokens_used = 0
    no_progress = 0

    while True:
        payload = {"model": model, "messages": cur_messages, "temperature": temperature, "max_tokens": max_tokens, "stream": True,
                   "top_p": TOP_P, "stop": [STOP_TOKEN], "frequency_penalty": FREQ_PENALTY, "presence_penalty": PRES_PENALTY}

        try:
            async with client.stream("POST", base_url, headers=headers, json=payload) as resp:
                if resp.status_code != 200:
                    text = await resp.aread()
                    try:
                        body = json.loads(text.decode("utf-8", errors="ignore"))
                    except Exception:
                        body = text.decode("utf-8", errors="ignore")
                    yield b"data: " + json.dumps({"error":"mistral_upstream_error","status":resp.status_code,"body":body}).encode("utf-8") + b"\n\n"
                    break

                async for raw_line in resp.aiter_lines():
                    if not raw_line or not raw_line.startswith("data:"):
                        continue
                    datum = raw_line[len("data:"):].strip()
                    if datum == "[DONE]":
                        break
                    try:
                        obj = json.loads(datum)
                    except Exception:
                        trimmed = trim_overlap(collected, datum)
                        if trimmed:
                            collected += trimmed
                            yield b"data: " + json.dumps({"delta": trimmed}).encode("utf-8") + b"\n\n"
                        continue

                    ch0 = (obj.get("choices") or [{}])[0]
                    delta = (ch0.get("delta") or {}).get("content") or ch0.get("message", {}).get("content") or ""
                    if delta:
                        # Έλεγχος για stop token μέσα στο delta
                        if STOP_TOKEN in delta:
                            stop_index = delta.find(STOP_TOKEN)
                            delta = delta[:stop_index]
                            trimmed = trim_overlap(collected, delta)
                            if trimmed:
                                collected += trimmed
                                yield b"data: " + json.dumps({"delta": trimmed}).encode("utf-8") + b"\n\n"
                            # Τέλος
                            break

                        trimmed = trim_overlap(collected, delta)
                        if trimmed:
                            collected += trimmed
                            yield b"data: " + json.dumps({"delta": trimmed}).encode("utf-8") + b"\n\n"

                # Αν κόπηκε λόγω max_tokens, δοκίμασε συνέχεια μέχρι max_loops
        except httpx.RequestError as e:
            yield b"data: " + json.dumps({"error": f"Network error: {str(e)}"}).encode("utf-8") + b"\n\n"
            break

        loops += 1
        if loops >= max_loops:
            break

        # αν δεν είχαμε νέο περιεχόμενο, αυξάνουμε counter
        if not collected:
            no_progress += 1
            if no_progress >= 2:
                break
            else:
                break

        # εκτίμηση tokens
        if MISTRAL_COMMON_AVAILABLE:
            try:
                total_tokens_used += len(MistralTokenizer.v1().encode(collected).tokens)
            except Exception:
                total_tokens_used += max(1, len(collected)//4)
        else:
            total_tokens_used += max(1, len(collected)//4)

        if total_tokens_used >= MAX_TOTAL_TOKENS:
            break

        # Ετοίμασε συνέχεια χωρίς επανάληψη
        cur_messages = cur_messages + [
            {"role": "assistant", "content": collected},
            {"role": "user", "content": f"Συνέχισε ΑΚΡΙΒΩΣ από εκεί που σταμάτησες, χωρίς επανάληψη. Αν είναι λίστα, προχώρησε στο επόμενο στοιχείο. Όταν ολοκληρώσεις, γράψε {STOP_TOKEN} σε νέα γραμμή και σταμάτα."}
        ]
        collected = ""

    yield b"data: [DONE]\n\n"

# ----------------- Endpoints -----------------
@app.get("/health")
async def health():
    return {"status": "ok", "provider": PROVIDER}

@app.get("/debug-config")
async def debug_config():
    key_ok_mistral = bool(MISTRAL_API_KEY) and len(MISTRAL_API_KEY) > 10
    return {
        "provider": PROVIDER,
        "mistral": {
            "api_base": (MISTRAL_API_BASE or "").rstrip("/"),
            "default_model": MISTRAL_MODEL,
            "has_api_key": key_ok_mistral,
            "api_key_prefix": (MISTRAL_API_KEY[:8] + "...") if key_ok_mistral else None
        },
        "defaults": {
            "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
            "temperature": DEFAULT_TEMPERATURE,
            "max_continue_loops": MAX_CONTINUE_LOOPS,
            "stop_token": STOP_TOKEN,
            "max_total_tokens": MAX_TOTAL_TOKENS
        }
    }

@app.post("/chat")
async def chat(request: Request):
    raw = await request.body()
    raw_text = raw.decode("utf-8", errors="ignore") if raw else ""
    try:
        data = await request.json()
    except Exception:
        try:
            data = json.loads(raw_text) if raw_text else {}
        except Exception:
            data = {}

    message = (str(data.get("message") or data.get("text") or data.get("inputs") or "")).strip()
    model = data.get("model") or MISTRAL_MODEL
    tokens = int(data.get("max_new_tokens") or data.get("maxNewTokens") or DEFAULT_MAX_NEW_TOKENS)
    temperature = float(data.get("temperature") if data.get("temperature") is not None else DEFAULT_TEMPERATURE)

    incoming_messages = normalize_messages(data.get("messages"))
    messages = [{"role": "system", "content": default_system_prompt()}]
    if incoming_messages:
        messages.extend(incoming_messages)
    elif message:
        messages.append({"role": "user", "content": message})
    else:
        return JSONResponse(status_code=400, content={"error":"Empty message and no messages[]", "raw": raw_text})

    # Προσθέτουμε ρητή οδηγία για το stop token αν δεν υπάρχει
    if not any(STOP_TOKEN in (m.get("content") or "") for m in messages):
        messages.append({"role": "user", "content": f"Όταν ολοκληρώσεις, γράψε {STOP_TOKEN} σε νέα γραμμή και σταμάτα."})

    if PROVIDER != "mistral":
        return JSONResponse(status_code=500, content={"error":"Only mistral provider implemented"})

    reply = await mistral_complete_with_autocontinue(
        messages=messages,
        model=model,
        temperature=temperature,
        max_tokens=tokens
    )
    return {"reply": reply, "model": model}

@app.post("/chat/stream")
async def chat_stream(request: Request):
    raw = await request.body()
    raw_text = raw.decode("utf-8", errors="ignore") if raw else ""
    try:
        data = await request.json()
    except Exception:
        try:
            data = json.loads(raw_text) if raw_text else {}
        except Exception:
            data = {}

    message = (str(data.get("message") or data.get("text") or data.get("inputs") or "")).strip()
    model = data.get("model") or MISTRAL_MODEL
    tokens = int(data.get("max_new_tokens") or data.get("maxNewTokens") or DEFAULT_MAX_NEW_TOKENS)
    temperature = float(data.get("temperature") if data.get("temperature") is not None else DEFAULT_TEMPERATURE)

    incoming_messages = normalize_messages(data.get("messages"))
    messages = [{"role": "system", "content": default_system_prompt()}]
    if incoming_messages:
        messages.extend(incoming_messages)
    elif message:
        messages.append({"role": "user", "content": message})
    else:
        async def error_stream():
            yield b"data: " + json.dumps({"error":"Empty message and no messages[]"}).encode("utf-8") + b"\n\n"
            yield b"data: [DONE]\n\n"
        return StreamingResponse(error_stream(), media_type="text/event-stream")

    if not any(STOP_TOKEN in (m.get("content") or "") for m in messages):
        messages.append({"role": "user", "content": f"Όταν ολοκληρώσεις, γράψε {STOP_TOKEN} σε νέα γραμμή και σταμάτα."})

    if PROVIDER != "mistral":
        async def error_stream2():
            yield b"data: " + json.dumps({"error":"Only mistral provider implemented"}).encode("utf-8") + b"\n\n"
            yield b"data: [DONE]\n\n"
        return StreamingResponse(error_stream2(), media_type="text/event-stream")

    stream = sse_generator_to_mistral(messages, model, temperature, tokens, max_loops=MAX_CONTINUE_LOOPS)
    return StreamingResponse(stream, media_type="text/event-stream")

@app.post("/tokenize")
async def tokenize(request: Request):
    if not MISTRAL_COMMON_AVAILABLE:
        raise HTTPException(status_code=501, detail="mistral_common not installed on server")
    try:
        data = await request.json()
    except Exception:
        data = {}
    message = str(data.get("message") or "")
    tok = MistralTokenizer.v1()
    completion_request = ChatCompletionRequest(messages=[UserMessage(content=message)])
    encoded = tok.encode_chat_completion(completion_request)
    tokens = encoded.tokens
    try:
        decoded = tok.convert_tokens_to_string(tokens)
    except Exception:
        decoded = " ".join(str(t) for t in tokens[:200]) + (" ..." if len(tokens) > 200 else "")
    return {"tokens_len": len(tokens), "tokens_preview": tokens[:200], "decoded_preview": decoded[:2000]}

@app.post("/echo")
async def echo(request: Request, content_type: str = Header(None)):
    raw = await request.body()
    return {
        "content_type": content_type,
        "headers": dict(request.headers),
        "raw_len": len(raw or b""),
        "raw_text": (raw.decode("utf-8", errors="ignore") if raw else ""),
    }
