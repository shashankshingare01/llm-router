import pytest

from app.providers.huggingface_provider import HuggingFaceProvider
from app.providers.registry import PROVIDER_REGISTRY, get_provider


@pytest.mark.parametrize(
    "hint,expected",
    [
        ("french", "fr"),
        ("in Hindi", "hi"),
        ("fr", "fr"),
        ("translate into Spanish please", "es"),
        ("klingon", None),
        (None, None),
    ],
)
def test_resolve_target_lang(hint, expected):
    assert HuggingFaceProvider.resolve_target_lang(hint) == expected


def test_registry_contains_all_providers():
    assert set(PROVIDER_REGISTRY) == {"groq", "gemini", "huggingface", "openai"}


def test_get_provider_unknown_name_raises():
    with pytest.raises(ValueError):
        get_provider("does-not-exist")


def test_get_provider_returns_correct_instance():
    provider = get_provider("groq")
    assert provider.name == "groq"
