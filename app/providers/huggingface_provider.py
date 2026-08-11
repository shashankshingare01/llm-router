import httpx

from app.config import get_settings
from app.providers.base import LLMProvider, ProviderError

HF_URL_TEMPLATE = "https://api-inference.huggingface.co/models/{model}"

# Small language-name -> ISO code map so users can say "translate to French"
# instead of "translate to fr". Extend freely.
LANGUAGE_CODES = {
    "french": "fr", "german": "de", "spanish": "es", "hindi": "hi",
    "marathi": "mr", "italian": "it", "portuguese": "pt", "chinese": "zh",
    "japanese": "ja", "russian": "ru", "arabic": "ar",
}

# opus-mt only ships specific language pairs; this whitelist reflects the
# pairs that are actually published under Helsinki-NLP. Anything outside
# this set is routed to Gemini instead (see routing_config.py).
SUPPORTED_TARGETS = {"fr", "de", "es", "hi", "it", "pt", "ru", "ar", "zh"}


class HuggingFaceProvider(LLMProvider):
    """
    Uses a dedicated MarianMT translation model (Helsinki-NLP/opus-mt-en-xx)
    via the free HuggingFace Inference API. A small specialised model tends
    to translate more literally/reliably than prompting a general chat LLM,
    and it's free -- a deliberate "best tool for the task" routing choice
    rather than defaulting to a big LLM for everything.
    """

    name = "huggingface"

    def __init__(self, target_lang: str = "fr"):
        settings = get_settings()
        self.api_key = settings.huggingface_api_key
        self.timeout = settings.request_timeout_seconds
        self.target_lang = target_lang
        self.model = settings.huggingface_translation_model.format(src="en", tgt=target_lang)

    @staticmethod
    def resolve_target_lang(text_hint: str | None) -> str | None:
        """Turn a free-text hint ('french', 'fr', 'to Hindi') into an ISO code, if supported."""
        if not text_hint:
            return None
        hint = text_hint.lower().strip()
        if hint in SUPPORTED_TARGETS:
            return hint
        for name, code in LANGUAGE_CODES.items():
            if name in hint or hint == code:
                return code if code in SUPPORTED_TARGETS else None
        return None

    async def generate(self, prompt: str, **kwargs) -> str:
        if not self.api_key:
            raise ProviderError("HUGGINGFACE_API_KEY is not set.")

        url = HF_URL_TEMPLATE.format(model=self.model)
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = {"inputs": prompt}

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(url, json=payload, headers=headers)

        if resp.status_code != 200:
            raise ProviderError(f"HuggingFace API error {resp.status_code}: {resp.text}")

        data = resp.json()
        try:
            return data[0]["translation_text"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"Unexpected HuggingFace response shape: {data}") from exc
