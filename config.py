"""
config.py
---------
Central configuration for FashionLens AI.

Everything that might change between computers (API key, model name, token
limits) is read from environment variables, so nothing secret or outdated is
hard-coded in the source code. Values are loaded from a local `.env` file
(see `.env.example`) or from Streamlit secrets.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DOCUMENTS_DIR = BASE_DIR / "documents"
RESULTS_DIR = BASE_DIR / "results"
ASSETS_DIR = BASE_DIR / "assets"

# Default datasets shipped with the repository (clearly labelled synthetic).
SAMPLE_SALES_FILE = DATA_DIR / "sample_fashion_data_SYNTHETIC.csv"
SAMPLE_REVIEWS_FILE = DATA_DIR / "customer_reviews_SYNTHETIC.csv"

# Real public dataset (Kaggle, CC0). If the user downloads it into /data the
# application uses it automatically instead of the synthetic reviews.
REAL_REVIEWS_FILE = DATA_DIR / "Womens Clothing E-Commerce Reviews.csv"

# Load variables from .env (does nothing if the file does not exist).
load_dotenv(BASE_DIR / ".env")


def _get_setting(name: str, default: str = "") -> str:
    """Read a setting from environment variables, then Streamlit secrets."""
    value = os.getenv(name)
    if value:
        return value.strip()
    try:  # Streamlit secrets are optional; ignore if Streamlit is not running.
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return default


# --------------------------------------------------------------------------
# LLM settings
# --------------------------------------------------------------------------
# The model name is configurable so the project does not break when Google
# retires a model. Check https://ai.google.dev/gemini-api/docs/models
LLM_API_KEY: str = _get_setting("LLM_API_KEY") or _get_setting("GEMINI_API_KEY")
LLM_MODEL: str = _get_setting("LLM_MODEL", "gemini-3.5-flash-lite")
LLM_TEMPERATURE: float = float(_get_setting("LLM_TEMPERATURE", "0.2"))
LLM_MAX_OUTPUT_TOKENS: int = int(_get_setting("LLM_MAX_OUTPUT_TOKENS", "1200"))
LLM_MAX_RETRIES: int = int(_get_setting("LLM_MAX_RETRIES", "3"))

# Context length management: we never send more than this many characters of
# document text to the model (roughly 4 characters ≈ 1 token).
MAX_DOCUMENT_CHARS: int = int(_get_setting("MAX_DOCUMENT_CHARS", "12000"))
# How many customer reviews are sent per sentiment batch (cost control).
SENTIMENT_BATCH_SIZE: int = int(_get_setting("SENTIMENT_BATCH_SIZE", "20"))
# Upload limits
MAX_UPLOAD_MB: int = 50


def has_api_key() -> bool:
    """Return True when a (non-placeholder) API key is configured."""
    return bool(LLM_API_KEY) and "your_api_key" not in LLM_API_KEY.lower()


# --------------------------------------------------------------------------
# Visual identity
# --------------------------------------------------------------------------
APP_NAME = "FashionLens AI"
TAGLINE = "See Fashion Through the Lens of Data."

PALETTE = {
    "ivory": "#F8F5EF",
    "beige": "#E8DED1",
    "charcoal": "#242424",
    "taupe": "#A89B8C",
    "white": "#FFFFFF",
    "burgundy": "#722F37",
}

# Ordered colour sequence for categorical charts (validated for contrast on
# an ivory background; the brand burgundy leads).
CHART_SEQUENCE = [
    "#722F37",  # burgundy
    "#242424",  # charcoal
    "#A89B8C",  # taupe
    "#B5838D",  # dusty rose
    "#5C6B73",  # slate
    "#C9A66B",  # camel
    "#8E9A7B",  # sage
    "#D4C4B0",  # sand
]
