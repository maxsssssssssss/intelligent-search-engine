import logging
import os
from pathlib import Path

from dotenv import load_dotenv


logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"
_LOADED = False


def load_environment() -> None:
    global _LOADED
    if _LOADED:
        return

    loaded = load_dotenv(dotenv_path=ENV_PATH, override=False)
    logger.info("Loaded .env from project root: %s", loaded)
    logger.info("ALPHA_VANTAGE_API_KEY configured: %s", bool(os.getenv("ALPHA_VANTAGE_API_KEY")))
    logger.info("GEOAPIFY_API_KEY configured: %s", bool(os.getenv("GEOAPIFY_API_KEY")))
    _LOADED = True
