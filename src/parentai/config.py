from dotenv import load_dotenv
import os


load_dotenv()


PROVIDER = os.getenv("PROVIDER", "mistral").strip().lower()
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
MISTRAL_API_BASE = os.getenv("MISTRAL_API_BASE", "https://api.mistral.ai")
MISTRAL_MODEL = os.getenv("MISTRAL_MODEL", "open-mistral-7b")


DEFAULT_MAX_NEW_TOKENS = int(os.getenv("DEFAULT_MAX_NEW_TOKENS", "1536"))
DEFAULT_TEMPERATURE = float(os.getenv("DEFAULT_TEMPERATURE", "0.3"))
MAX_CONTINUE_LOOPS = int(os.getenv("MAX_CONTINUE_LOOPS", "5"))


STOP_TOKEN = os.getenv("STOP_TOKEN", "<<END>>")
MAX_TOTAL_TOKENS = int(os.getenv("MAX_TOTAL_TOKENS", "4096"))
TOP_P = float(os.getenv("TOP_P", "0.95"))
FREQ_PENALTY = float(os.getenv("FREQ_PENALTY", "0.0"))
PRES_PENALTY = float(os.getenv("PRES_PENALTY", "0.0"))


# HTTP client timeout settings
HTTPX_TIMEOUT = float(os.getenv("HTTPX_TIMEOUT", "90.0"))


# Development flags
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")