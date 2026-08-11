import pytest

from app.router.classifier import _rule_based_scores, classify


@pytest.mark.parametrize(
    "query,expected_category",
    [
        ("Write a Python function to reverse a linked list", "coding"),
        ("```python\ndef add(a, b): return a + b\n```", "coding"),
        ("Write a short poem about the monsoon", "writing"),
        ("Summarize this article in three bullet points", "summarization"),
        ("Translate 'good morning' into French", "translation"),
        ("Explain why the sky is blue", "reasoning"),
    ],
)
def test_rule_based_scores_pick_expected_category(query, expected_category):
    scores = _rule_based_scores(query)
    top = max(scores, key=scores.get)
    assert top == expected_category
    assert scores[top] > 0


@pytest.mark.asyncio
async def test_classify_returns_rules_method_for_clear_query(monkeypatch):
    # Disable the LLM fallback so this test never touches the network,
    # regardless of local .env contents.
    from app.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setenv("ENABLE_LLM_FALLBACK_CLASSIFIER", "false")
    get_settings.cache_clear()

    category, confidence, method = await classify("Debug this Python stack trace for me")
    assert category == "coding"
    assert method == "rules"
    assert confidence > 0

    get_settings.cache_clear()
