# Intelligent LLM Router

A single FastAPI endpoint that reads a user's query, figures out what *kind*
of task it is (coding / writing / summarization / translation / general
reasoning), and routes it to whichever LLM provider is best suited for that
task — instead of sending every request to one general-purpose model.

## Why route at all?

No single model is the best choice for every task, and the strongest model
for a job is often not the cheapest or fastest one. A production system that
cares about cost and latency should send a one-line coding question to a
fast, free model and reserve slower/pricier calls for tasks that need them.
This project treats **provider selection as a first-class decision**, not an
afterthought — the routing logic is the actual deliverable here, not just
plumbing in front of an LLM call.

## Architecture

```
                        POST /route  {"query": "..."}
                                │
                                ▼
                      ┌───────────────────┐
                      │   Classifier       │
                      │  (app/router/)     │
                      │                    │
                      │ 1. rule-based      │  <- fast, free, deterministic
                      │    keyword scoring │
                      │ 2. LLM fallback    │  <- only when rules are unsure
                      │    (Groq, cheap)   │
                      └─────────┬──────────┘
                                │  category + confidence
                                ▼
                      ┌───────────────────┐
                      │  Routing Table     │   category -> (provider, model)
                      │ (routing_config.py)│
                      └─────────┬──────────┘
                                │  provider name
                                ▼
                      ┌───────────────────┐
                      │ Provider Registry  │   name -> LLMProvider subclass
                      │  (registry.py)     │
                      └─────────┬──────────┘
                                │
                 ┌──────────────┼──────────────┬───────────────┐
                 ▼              ▼               ▼               ▼
             GroqProvider  GeminiProvider  HuggingFaceProvider  (OpenAIProvider)
             coding,       writing,        translation          not wired by
             reasoning     summarization                        default (paid)
```

Every box above is its own file, and each box only knows about the layer
directly below it. The classifier doesn't know what a "provider" is; the
registry doesn't know what a "category" is. That separation is what makes
the system extensible (see below).

## Routing logic

**Stage 1 — rule-based classification (`app/router/classifier.py`).**
Every incoming query is scored against a keyword/regex table for each of the
five categories (code fences and `def foo(`-style patterns are also
detected directly). This runs in microseconds, costs nothing, and is fully
transparent — you can read `KEYWORDS` and know exactly why a query landed in
a given bucket. Most real queries carry strong lexical signal ("translate
this", "summarize the following", "write a poem about…"), so this handles
the large majority of traffic on its own.

**Stage 2 — LLM fallback classifier.** If the top rule-based score is below
a configurable confidence threshold (`CLASSIFICATION_CONFIDENCE_THRESHOLD`,
default `0.35`) — e.g. for something ambiguous like *"can you help me with
this thing I'm stuck on?"* — the router makes one cheap, low-temperature
call to Groq's small/fast model (`llama-3.1-8b-instant`) asking it to output
a single category name. This is deliberately the *smallest* model in the
stack, used only for classification, so ambiguous queries still get routed
correctly without materially increasing cost or latency. This stage can be
disabled entirely via `ENABLE_LLM_FALLBACK_CLASSIFIER=false` to keep the
whole system at zero marginal classification cost.

**Category → provider mapping (`app/router/routing_config.py`):**

| Category       | Provider     | Why                                                                 |
|----------------|--------------|----------------------------------------------------------------------|
| Coding         | Groq         | Fast inference, strong code generation, free tier                   |
| General reasoning | Groq      | Same — fast and free, good enough for most reasoning queries        |
| Writing        | Gemini       | Strong at fluent, well-structured prose                             |
| Summarization  | Gemini       | Same strength — good at condensing/restructuring text               |
| Translation    | HuggingFace (Helsinki-NLP/opus-mt) | A model *specialised* for translation beats prompting a general chat LLM for literal accuracy, and it's free |

**Translation gets a second-level decision.** `opus-mt` only ships specific
language pairs. `HuggingFaceProvider.resolve_target_lang()` tries to detect
the requested target language from the query (or an explicit
`target_language` field in the request); if it's a supported pair, the
request goes to HuggingFace. If not, the router transparently falls back to
Gemini instead of failing the request. This is a small example of routing
being *task-aware*, not just *category-aware*.

## Extensibility — adding a new provider

This was a specific design goal, so here's exactly what "adding a provider"
looks like in this codebase:

1. Create `app/providers/my_provider.py`, subclass `LLMProvider`, implement
   `async def generate(self, prompt, **kwargs) -> str`.
2. Add one line to `PROVIDER_REGISTRY` in `app/providers/registry.py`.
3. Point a category at it in `app/router/routing_config.py`.

No changes to `main.py`, the classifier, or any other provider are needed.
`app/providers/openai_provider.py` is included specifically to demonstrate
this — it's a fully working 4th provider that isn't wired into the default
routing table (since it's paid, not free-tier), included purely to prove the
pattern holds for a second real example, not just the original three.

## Configuration

All configuration is environment-driven (`app/config.py`, via
`pydantic-settings`) — see [`.env.example`](.env.example) for the full list.
Nothing is hardcoded: API keys, model names per provider, the classification
confidence threshold, and the LLM-fallback on/off switch are all overridable
without touching code.

```bash
cp .env.example .env
# then fill in whichever keys you have — the app degrades gracefully:
# a category whose provider key is missing returns a clear 502, the rest
# keep working.
```

## Running it

```bash
python -m venv venv && source venv/bin/activate   # or your preferred env manager
pip install -r requirements.txt
cp .env.example .env   # fill in your API keys
uvicorn app.main:app --reload
```

Interactive docs are then available at `http://localhost:8000/docs`.

### Example requests

```bash
curl -X POST http://localhost:8000/route \
  -H "Content-Type: application/json" \
  -d '{"query": "Write a Python function to check if a string is a palindrome"}'

curl -X POST http://localhost:8000/route \
  -H "Content-Type: application/json" \
  -d '{"query": "Summarize the plot of Romeo and Juliet in three sentences"}'

curl -X POST http://localhost:8000/route \
  -H "Content-Type: application/json" \
  -d '{"query": "Translate hello, how are you into French"}'
```

Every response includes a `routing` block showing exactly what happened:

```json
{
  "response": "...",
  "routing": {
    "category": "coding",
    "confidence": 0.9,
    "classification_method": "rules",
    "provider": "groq",
    "model": "llama-3.3-70b-versatile"
  },
  "latency_ms": 812.4
}
```

Set `force_category` in the request body to bypass classification and route
directly to a category — useful for testing/debugging a specific provider
without depending on the classifier's decision.

### Getting free API keys

- **Groq**: [console.groq.com/keys](https://console.groq.com/keys) — free tier, no card required.
- **Gemini**: [aistudio.google.com/apikey](https://aistudio.google.com/apikey) — free tier via Google AI Studio.
- **HuggingFace**: [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) — free inference API token.

## Testing

```bash
pytest
```

The test suite (20 tests, `tests/`) covers the rule-based classifier's
category assignment, the HuggingFace language-resolution helper, the
provider registry, and the `/route` endpoint's behaviour (forced routing,
unknown category, and upstream provider failure) — all mocked, so it runs
with **no API keys and no network access**.

## Design decisions worth calling out

- **Hybrid rule-based + LLM classification**, rather than an LLM call for
  every single request, because most queries don't need one to be routed
  correctly, and skipping the call when it's not needed is free latency and
  cost savings. This is deliberately a small "AI-engineering" judgment call
  about where to spend a model call and where not to.
- **A specialised translation model over a general chat LLM** for
  translation specifically, because for a narrow, well-defined task a
  purpose-built model is often both cheaper and more literal/reliable than
  prompting a general-purpose LLM to "translate this."
- **Provider abstraction is a hard boundary.** `LLMProvider.generate()` is
  the only method the rest of the system depends on, so provider-specific
  quirks (auth headers, request/response shape) never leak into the router
  or the API layer.
- **Config over code.** The confidence threshold, model choices, and
  whether the LLM fallback classifier runs at all are environment
  variables, not constants buried in logic — so behaviour can be tuned per
  environment without a redeploy of new code.

## Known limitations / what I'd add next

- The rule-based classifier is keyword-based, which is transparent and fast
  but will misfire on cleverly-phrased or multi-intent queries; a small
  embedding-based classifier (e.g. sentence-transformers + cosine
  similarity against category exemplars) would generalise better while
  staying free/local.
- No caching layer — identical queries currently always re-hit the
  provider. A Redis cache keyed on `(category, query)` would cut cost on
  repeated/demo traffic.
- No streaming responses — providers return the full text after
  generation completes, which is simpler but not ideal for long outputs.
- No per-provider retry/backoff — a transient provider failure currently
  surfaces as a single 502 rather than retrying once.
