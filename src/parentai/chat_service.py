import re
import logging
from typing import List, Dict

from .prompts import build_system_messages
from .mistral_client import post_chat
from .utils import trim_overlap, approx_tokens, extract_content, get_finish_reason, has_conclusion
from .config import (
    MAX_CONTINUE_LOOPS,
    MAX_TOTAL_TOKENS,
    STOP_TOKEN,
    DEFAULT_TEMPERATURE,
    DEFAULT_MAX_NEW_TOKENS,
    TOP_P,
)

logger = logging.getLogger(__name__)

def ends_with_sentence (text : str):
    if not text or not text.strip(): return False
    return bool(re.search(r"[\.!\;\...]\s*$", text.strip()))

async def _complete_last_sentence(
    base_text: str,
    model: str,
    temperature: float = 0.3,
    max_tokens: int = 40,
) -> str:
    """
    Συμπληρώνει ΜΟΝΟ την τελευταία πρόταση, με ελάχιστες λέξεις, για να κλείσει γραμματικά.
    Επιστρέφει το επιπλέον κείμενο που πρέπει να προστεθεί στο τέλος.
    """
    if not base_text:
        return ""

    tail_ctx = base_text[-600:]  # μικρό context αρκεί
    system = (
        "Συμπλήρωσε ΜΟΝΟ τις ελάχιστες λέξεις που λείπουν ώστε να ολοκληρωθεί η τελευταία πρόταση "
        "ορθογραφικά και συντακτικά. Μην επαναλάβεις υπάρχον κείμενο. Μην προσθέσεις νέα πρόταση. "
        "Μέγιστο 3–15 λέξεις."
    )
    msgs = build_system_messages(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": tail_ctx},
        ],
        include_few_shot=False,
    )
    extras = {
        "top_p": TOP_P,
        # δεν περνάμε stop εδώ — θέλουμε τις λίγες λέξεις που λείπουν
    }
    try:
        data = await post_chat(msgs, model, temperature, max_tokens, extra=extras)
        add = (extract_content(data) or "").strip()
        if not add:
            return ""
        # Αφαίρεση STOP_TOKEN αν “χώθηκε” κατά λάθος
        if STOP_TOKEN in add:
            add = add.split(STOP_TOKEN, 1)[0].strip()
        # Dedup με το τέλος
        add = trim_overlap(base_text, add)
        # Μην αφήσεις add να ανοίγει νέα ιδέα — μόνο κλείσιμο πρότασης
        # Κόψε αν “ξέφυγε” σε δεύτερη πρόταση.
        if re.search(r"[\.!\;\…].+?[\.!\;\…]", add):
            # κράτα μόνο μέχρι το πρώτο τελείωμα πρότασης
            m = re.search(r"[\.!\;\…]", add)
            if m:
                add = add[: m.end()]
        return add.strip()
    except Exception as e:
        logger.debug("Tail completion failed: %s", e)
        return ""


async def generate_with_autocontinue(
    user_messages: List[Dict],
    model: str = None,
    temperature: float = None,
    max_tokens: int = None,
) -> str:
    """
    Γεννά απάντηση με auto-continue μέχρι να δει STOP_TOKEN ή να ολοκληρώσει,
    με περιορισμό context μεταξύ γύρων και fallback για ΣΥΜΠΕΡΑΣΜΑ στο τέλος.
    """
    model = model or "open-mistral-7b"
    temperature = DEFAULT_TEMPERATURE if temperature is None else temperature
    max_tokens = DEFAULT_MAX_NEW_TOKENS if max_tokens is None else max_tokens

    messages = build_system_messages(user_messages)
    full_text = ""
    loops = 0
    no_progress = 0
    total_tokens_used = 0

    # Μπορείς να στείλεις extra ρυθμίσεις αν θες (χωρίς stop για να εμφανιστεί το STOP_TOKEN μέσα στο κείμενο)
    extras = {
        "top_p": TOP_P,
        # "stop": [STOP_TOKEN],  # Αν το ενεργοποιήσεις, το μοντέλο δεν θα επιστρέψει το STOP_TOKEN μέσα στο κείμενο.
    }

    while True:
        # Πάντα υπενθύμιση για STOP_TOKEN μέσα στο κείμενο (αν δεν θες να το βλέπεις, βγάλε το)
        if not any(STOP_TOKEN in (m.get("content") or "") for m in messages):
            messages.append({
                "role": "user",
                "content": f"Όταν ολοκληρώσεις, γράψε {STOP_TOKEN} σε νέα γραμμή και σταμάτα."
            })

        data = await post_chat(messages, model, temperature, max_tokens, extra=extras)
        chunk = extract_content(data) or ""

        # Έλεγχος για STOP_TOKEN στο chunk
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
        # Αν τελείωσε κανονικά και δεν είναι λόγω μήκους, σταμάτα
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

        # Προετοιμασία για συνέχεια:
        # - Επισυνάπτουμε ΜΟΝΟ ένα μικρό απόσπασμα του προηγούμενου chunk για να αποφύγουμε bloat.
        short_tail = chunk[-2000:] if chunk else ""
        messages = messages + [
            {"role": "assistant", "content": short_tail},
            {
                "role": "user",
                "content": (
                    "Συνέχισε ΑΠΟ ΕΚΕΙ ΠΟΥ ΣΤΑΜΑΤΗΣΕΣ, χωρίς επανάληψη προηγούμενου κειμένου. "
                    "Αν ήσουν σε λίστα, συνέχισε με το επόμενο σημείο. Όταν ολοκληρώσεις, "
                    f"γράψε {STOP_TOKEN} σε νέα γραμμή και σταμάτα."
                ),
            },
        ]


    if not ends_with_sentence(full_text):
            add = await _complete_last_sentence(full_text, model=model, temperature=0.3, max_tokens=40)
            if add:
                full_text = (full_text + (" " if not full_text.endswith((" ", "\n")) else "") + add).strip()

    if not has_conclusion(full_text):
            logger.info("No conclusion detected, generating short conclusion")
            concl_prompt = [
                {
                    "role": "system",
                    "content": "Δώσε ΜΟΝΟ το ΣΥΜΠΕΡΑΣΜΑ (1-2 προτάσεις) για το παρακάτω κείμενο. "
                            "Μην επαναλαμβάνεις όλο το κείμενο. Ανάφερέ το ως 'ΣΥΜΠΕΡΑΣΜΑ: ...'. "
                            f"Στο τέλος, μην προσθέτεις τίποτα άλλο.",
                },
                {"role": "user", "content": full_text},
            ]
            concl_messages = build_system_messages(concl_prompt, include_few_shot=False)
            concl_data = await post_chat(concl_messages, model, temperature=0.3, max_tokens=128, extra={"top_p": TOP_P})
            conclusion = (extract_content(concl_data) or "").strip()
            if STOP_TOKEN in conclusion:
                conclusion = conclusion.split(STOP_TOKEN, 1)[0].rstrip()
            if conclusion:
                conclusion = trim_overlap(full_text, conclusion).strip()
                # Προσάρμοσε διάστημα/νέα γραμμή
                sep = "\n\n" if not full_text.endswith("\n") else ""
                full_text = (full_text + sep + conclusion).strip()

    return full_text