from typing import List, Dict, Any




def normalize_messages(incoming) -> List[Dict[str, Any]]:
    out = []
    if not isinstance(incoming, list):
        return out
    for m in incoming:
        try:
            role = str(m.get("role") or "").strip().lower()
            content = str(m.get("content") or "").strip()
            if role in ("user", "assistant", "system") and content:
                out.append({"role": role, "content": content})
            elif role == "bot" and content:
                out.append({"role": "assistant", "content": content})
        except Exception:
            continue
    return out




def trim_overlap(prev_text: str, new_delta: str, max_check: int = 400) -> str:
    if not prev_text or not new_delta:
        return new_delta
    max_k = min(len(prev_text), max_check, len(new_delta))
    for k in range(max_k, 0, -1):
        if new_delta.startswith(prev_text[-k:]):
            return new_delta[k:]
    return new_delta




def approx_tokens(text: str) -> int:
    if not text:
        return 0
    # rough heuristic: ~4 chars = 1 token
    return max(1, len(text) // 4)




def extract_content(resp: dict) -> str:
    """Ασφαλής ανάγνωση περιεχομένου από response του Mistral-like API."""
    try:
        ch = (resp.get("choices") or [{}])[0]
    # new format: message.content
        return (ch.get("message") or {}).get("content") or ch.get("text") or ""
    except Exception:
        return ""




def get_finish_reason(resp: dict) -> str:
    try:
        ch = (resp.get("choices") or [{}])[0]
        return ch.get("finish_reason")
    except Exception:
        return None




def has_conclusion(text: str) -> bool:
    if not text:
        return False
    return "ΣΥΜΠΕΡΑΣΜΑ" in text or "Συμπέρασμα" in text