import logging
from typing import List, Dict
from .prompts import build_system_messages
from .mistral_client import post_chat
from .utils import trim_overlap, approx_tokens, extract_content, get_finish_reason, has_conclusion
from .config import MAX_CONTINUE_LOOPS, MAX_TOTAL_TOKENS, STOP_TOKEN, DEFAULT_TEMPERATURE, DEFAULT_MAX_NEW_TOKENS

logger = logging.getLogger(__name__)


async def generate_with_autocontinue(user_messages: List[Dict], model: str = None, temperature: float = None, max_tokens: int = None):
    model = model or DEFAULT_MISTRAL_MODEL if False else (model or 'open-mistral-7b')
    temperature = DEFAULT_TEMPERATURE if temperature is None else temperature
    max_tokens = DEFAULT_MAX_NEW_TOKENS if max_tokens is None else max_tokens

    messages = build_system_messages(user_messages)
    full_text = ""
    loops = 0
    no_progress = 0
    total_tokens_used = 0

    while True:
        # add safety: always include stop token instruction as user if not present
        if not any(STOP_TOKEN in (m.get('content') or '') for m in messages):
            messages.append({"role": "user", "content": f"Όταν ολοκληρώσεις, γράψε {STOP_TOKEN} σε νέα γραμμή και σταμάτα."})

        data = await post_chat(messages, model, temperature, max_tokens)
        chunk = extract_content(data) or ""

        # check stop
        if STOP_TOKEN in chunk:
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

        added_tokens = approx_tokens(trimmed)
        total_tokens_used += added_tokens

        finish = get_finish_reason(data)
        if finish and finish != "length":
            break

        loops += 1
        if loops >= MAX_CONTINUE_LOOPS:
            logger.info("Reached max loops=%s", loops)
            break

        if no_progress >= 2:
            logger.info("No progress detected, stopping")
            break

        if total_tokens_used >= MAX_TOTAL_TOKENS:
            logger.info("Token budget exceeded, stopping")
            break

        # prepare continuation instruction
        messages = messages + [
            {"role": "assistant", "content": chunk},
            {"role": "user", "content": f"Συνέχισε ΑΠΟ ΕΚΕΙ ΠΟΥ ΣΤΑΜΑΤΗΣΕΣ, χωρίς επανάληψη. Αν είναι λίστα, προχώρα στο επόμενο. Όταν ολοκληρώσεις, γράψε {STOP_TOKEN} σε νέα γραμμή και σταμάτα."}
        ]

    # Ensure conclusion
    if not has_conclusion(full_text):
        logger.info("No conclusion detected, generating short conclusion")
        concl_prompt = [{"role": "system", "content": "Δώσε μόνο το ΣΥΜΠΕΡΑΣΜΑ (1-2 προτάσεις) για το παρακάτω κείμενο:"},
                        {"role": "user", "content": full_text + f"\n\nΓράψε {STOP_TOKEN} στην νέα γραμμή και σταμάτα."}]
       