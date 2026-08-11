"""
The routing table: task category -> (provider name, model override).

This is deliberately a plain dict, not scattered if/else logic, so that
re-pointing a category at a different provider -- or adding a brand new
category -- is a one-line change here, with no edits needed in main.py
or the classifier.
"""
from app.config import get_settings

CATEGORIES = ["coding", "writing", "summarization", "translation", "reasoning"]


def get_routing_table() -> dict[str, dict[str, str]]:
    settings = get_settings()
    return {
        "coding": {"provider": "groq", "model": settings.groq_model},
        "reasoning": {"provider": "groq", "model": settings.groq_model},
        "writing": {"provider": "gemini", "model": settings.gemini_model},
        "summarization": {"provider": "gemini", "model": settings.gemini_model},
        # translation is special-cased in main.py: HuggingFace for supported
        # language pairs, Gemini fallback otherwise -- see HuggingFaceProvider
        # .resolve_target_lang() and SUPPORTED_TARGETS.
        "translation": {"provider": "huggingface", "model": settings.huggingface_translation_model},
    }
