# src/parentai/main.py
import logging
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from .logging_config import configure_logging
from .config import PROVIDER, DEFAULT_TEMPERATURE, DEFAULT_MAX_NEW_TOKENS
from .mistral_client import init_client, close_client
from .utils import normalize_messages
from .chat_service import generate_with_autocontinue
from .streaming import sse_stream_generator

configure_logging()
logger = logging.getLogger(__name__)

app = FastAPI(title="parentAI")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # σφίξ' το σε production
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    init_client()
    logger.info("parentAI starting up")

@app.on_event("shutdown")
async def shutdown_event():
    await close_client()
    logger.info("parentAI shutting down")

@app.get("/health")
async def health():
    return {"status": "ok", "provider": PROVIDER}

@app.post("/chat")
async def chat(request: Request):
    data = await request.json()
    message = (str(data.get("message") or data.get("text") or "")).strip()
    model = data.get("model")
    tokens = int(data.get("max_new_tokens") or DEFAULT_MAX_NEW_TOKENS)
    temperature = float(data.get("temperature") if data.get("temperature") is not None else DEFAULT_TEMPERATURE)

    incoming = data.get("messages")
    if incoming:
        incoming_messages = normalize_messages(incoming)
    else:
        incoming_messages = [{"role": "user", "content": message}] if message else []

    if not incoming_messages:
        return JSONResponse(status_code=400, content={"error": "Empty message and no messages[]"})

    try:
        reply = await generate_with_autocontinue(incoming_messages, model=model, temperature=temperature, max_tokens=tokens)
        return {"reply": reply, "model": model or "open-mistral-7b"}
    except HTTPException as he:
        # Αν προέρχεται από μας / upstream με χρήσιμη λεπτομέρεια, προώθησέ το
        raise he
    except Exception as e:
        logger.exception("Unhandled error in /chat: %s", e)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat/stream")
async def chat_stream(request: Request):
    data = await request.json()
    message = (str(data.get("message") or data.get("text") or "")).strip()
    model = data.get("model")
    tokens = int(data.get("max_new_tokens") or DEFAULT_MAX_NEW_TOKENS)
    temperature = float(data.get("temperature") if data.get("temperature") is not None else DEFAULT_TEMPERATURE)

    incoming = data.get("messages")
    if incoming:
        incoming_messages = normalize_messages(incoming)
    else:
        incoming_messages = [{"role": "user", "content": message}] if message else []

    if not incoming_messages:
        async def error_stream():
            yield b"data: " + b"{\"error\": \"Empty message and no messages[]\"}" + b"\n\n"
            yield b"data: [DONE]\n\n"
        return StreamingResponse(error_stream(), media_type="text/event-stream")

    stream = sse_stream_generator(incoming_messages, model or None, temperature, tokens)
    return StreamingResponse(stream, media_type="text/event-stream")
