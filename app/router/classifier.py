"""
Two-stage classification.

Stage 1 (always runs, zero cost): keyword/regex scoring against each
category. Fast, deterministic, free, and transparent -- you can read the
KEYWORDS dict and know exactly why a query was classified a certain way.

Stage 2 (only runs when Stage 1 is unsure): a single cheap LLM call
(Groq's small/fast model) asked to output one category name. This is the
"AI-native" fallback for genuinely ambiguous queries, e.g. "Can you help
me with this?" -- while keeping the common case free and instant.

This hybrid is a deliberate cost/latency/accuracy trade-off: most queries
carry strong lexical signal (code fences, "translate", "summarize", "write
a story about") and don't need an LLM just to be routed to one.
"""
import re

from app.config import get_settings
from app.providers.groq_provider import GroqProvider
from app.providers.base import ProviderError
from app.router.routing_config import CATEGORIES

KEYWORDS: dict[str, list[str]] = {
    "coding": [
        "code", "function", "bug", "debug", "python", "javascript", "java ",
        "class ", "def ", "compile", "error", "exception", "algorithm",
        "refactor", "api", "script", "regex", "sql", "stack trace", "syntax",
    ],
    "writing": [
        "write a", "story", "poem", "essay", "blog post",
        "email", "letter", "draft", "creative", "narrative", "tagline",
        "slogan", "caption",
    ],
    "summarization": [
        "summarize", "summarise", "summary", "tl;dr", "tldr", "key points",
        "bullet points", "condense", "shorten this", "brief overview", "gist of",
    ],
    "translation": [
        "translate", "translation", "in french", "in spanish", "in hindi",
        "in german", "into french", "into spanish", "in marathi",
        "what does this mean in",
    ],
    "reasoning": [
        "why", "explain", "how does", "compare", "difference between",
        "solve", "calculate", "logic", "reason", "analyze", "analyse",
        "pros and cons", "should i",
    ],
}

CODE_BLOCK_PATTERN = re.compile(r"```|def \w+\(|function\s+\w+\(|class \w+[:{]")


def _rule_based_scores(query: str) -> dict[str, float]:
    text = query.lower()
    scores = {cat: 0.0 for cat in CATEGORIES}

    for category, words in KEYWORDS.items():
        hits = sum(1 for w in words if w in text)
        if hits:
            # Normalise so a query mentioning many keywords from one
            # category doesn't dominate purely by keyword-list length.
            scores[category] = min(1.0, hits / 3)

    if CODE_BLOCK_PATTERN.search(query):
        scores["coding"] = max(scores["coding"], 0.9)

    return scores


async def _llm_fallback_classify(query: str) -> str:
    settings = get_settings()
    classifier = GroqProvider(model=settings.groq_fast_model)
    prompt = (
        "Classify the user's request into exactly one of these categories: "
        f"{', '.join(CATEGORIES)}.\n"
        "Respond with only the category name, nothing else.\n\n"
        f"Request: {query}"
    )
    raw = await classifier.generate(prompt, temperature=0.0)
    cleaned = raw.strip().lower()
    for cat in CATEGORIES:
        if cat in cleaned:
            return cat
    return "reasoning"  # safe general-purpose default


async def classify(query: str) -> tuple[str, float, str]:
    """
    Returns (category, confidence, method) where method is
    'rules' or 'llm_fallback'.
    """
    settings = get_settings()
    scores = _rule_based_scores(query)
    top_category = max(scores, key=scores.get)
    top_score = scores[top_category]

    if top_score >= settings.classification_confidence_threshold:
        return top_category, top_score, "rules"

    if settings.enable_llm_fallback_classifier and settings.groq_api_key:
        try:
            category = await _llm_fallback_classify(query)
            return category, 0.6, "llm_fallback"
        except ProviderError:
            pass  # fall through to the best guess from Stage 1

    return top_category, top_score, "rules"
