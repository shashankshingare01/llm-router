from typing import Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="The user's natural-language request.")
    # Optional overrides -- lets a caller force a category or provider for
    # testing/debugging without changing the router's default behaviour.
    force_category: Optional[str] = Field(
        default=None, description="Skip classification and route directly to this task category."
    )
    target_language: Optional[str] = Field(
        default=None, description="Hint for translation tasks, e.g. 'fr', 'hindi'."
    )


class RoutingInfo(BaseModel):
    category: str
    confidence: float
    classification_method: str  # "rules" | "llm_fallback" | "forced"
    provider: str
    model: str


class QueryResponse(BaseModel):
    response: str
    routing: RoutingInfo
    latency_ms: float
