import httpx

from app.config import get_settings
from app.providers.base import LLMProvider, ProviderError

GEMINI_URL_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
)


class GeminiProvider(LLMProvider):
    """
    Google's Gemini has a generous free tier via AI Studio and is strong at
    fluent, well-structured prose -- a good fit for writing and
    summarisation tasks. Also used as the general-purpose fallback for
    translation requests HuggingFace can't handle (see routing_config.py).
    """

    name = "gemini"

    def __init__(self, model: str | None = None):
        settings = get_settings()
        self.api_key = settings.gemini_api_key
        self.model = model or settings.gemini_model
        self.timeout = settings.request_timeout_seconds

    async def generate(self, prompt: str, **kwargs) -> str:
        if not self.api_key:
            raise ProviderError("GEMINI_API_KEY is not set.")

        url = GEMINI_URL_TEMPLATE.format(model=self.model, key=self.api_key)
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": kwargs.get("temperature", 0.4)},
        }

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(url, json=payload)

        if resp.status_code != 200:
            raise ProviderError(f"Gemini API error {resp.status_code}: {resp.text}")

        data = resp.json()
        try:
            return data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError) as exc:
            raise ProviderError(f"Unexpected Gemini response shape: {data}") from exc
