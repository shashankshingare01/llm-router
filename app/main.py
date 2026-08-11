import logging
import time

from fastapi import FastAPI, HTTPException

from app.config import get_settings
from app.providers.base import ProviderError
from app.providers.huggingface_provider import HuggingFaceProvider
from app.providers.registry import get_provider
from app.router.classifier import classify
from app.router.routing_config import get_routing_table
from app.schemas import QueryRequest, QueryResponse, RoutingInfo

settings = get_settings()
logging.basicConfig(level=settings.log_level)
logger = logging.getLogger("llm_router")

app = FastAPI(
    title="Intelligent LLM Router",
    description="Routes a user query to the most appropriate LLM provider based on task type.",
    version="1.0.0",
)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/route", response_model=QueryResponse)
async def route_query(request: QueryRequest):
    start = time.perf_counter()
    routing_table = get_routing_table()

    # --- 1. Classify -----------------------------------------------------
    if request.force_category:
        if request.force_category not in routing_table:
            raise HTTPException(400, f"Unknown category '{request.force_category}'.")
        category, confidence, method = request.force_category, 1.0, "forced"
    else:
        category, confidence, method = await classify(request.query)

    route = routing_table[category]
    provider_name, model = route["provider"], route["model"]

    # --- 2. Special-case translation: pick a supported language pair or
    #        fall back to a general-purpose LLM ---------------------------
    if category == "translation":
        target = HuggingFaceProvider.resolve_target_lang(
            request.target_language or request.query
        )
        if target:
            provider_kwargs = {"target_lang": target}
        else:
            provider_name, model = "gemini", settings.gemini_model
            provider_kwargs = {"model": model}
    else:
        provider_kwargs = {"model": model}

    # --- 3. Generate -------------------------------------------------------
    try:
        provider = get_provider(provider_name, **provider_kwargs)
        result = await provider.generate(request.query)
    except ProviderError as exc:
        logger.error("Provider '%s' failed: %s", provider_name, exc)
        raise HTTPException(502, f"Upstream provider '{provider_name}' failed: {exc}") from exc

    latency_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "category=%s method=%s provider=%s latency_ms=%.1f",
        category, method, provider_name, latency_ms,
    )

    return QueryResponse(
        response=result,
        routing=RoutingInfo(
            category=category,
            confidence=round(confidence, 2),
            classification_method=method,
            provider=provider_name,
            model=provider.model,
        ),
        latency_ms=round(latency_ms, 1),
    )
