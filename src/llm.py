"""
Gateway layer - every model call in this app goes through here.

Design goals
------------
1. Provider-agnostic. The graph never imports a vendor SDK; it asks this module
   for a chat model. Swap the gateway or the model by editing .env, not code.
2. Observable. When a Portkey gateway is configured, all traffic is routed
   through it so latency, cost and failures are visible in one place.
3. Runs keyless. If no gateway key is present, we fall back to a small local
   model so the whole pipeline still runs end-to-end on a laptop for teaching.

Configuration (see .env.example)
--------------------------------
    PORTKEY_API_KEY   gateway key. If unset -> OpenAI, else local fallback.
    PORTKEY_BASE_URL  gateway endpoint, e.g. https://<host>/v1
    LLM_MODEL         model slug the gateway understands
    OPENAI_API_KEY    use OpenAI directly with your own key
    LOCAL_MODEL       HF model id used when no key is set (default: small)
"""
from __future__ import annotations

import os
from functools import lru_cache

try:  # let .env populate os.environ for cli.py, notebooks, tests (langgraph dev loads it itself)
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def gateway_active() -> bool:
    """True when a Portkey gateway key is configured."""
    return bool(os.getenv("PORTKEY_API_KEY", "").strip())


def provider() -> str:
    """
    Which backend get_chat_model() uses, decided from the env:

      PORTKEY_API_KEY set -> 'portkey'  (gateway: observability, fallback, no lock-in)
      OPENAI_API_KEY  set -> 'openai'   (your own key, straight to OpenAI)
      neither         set -> 'local'    (small offline model; requirements-local.txt)

    Portkey is preferred only if both keys are present. Nothing in the graph or
    the Day 8 loop depends on this choice.
    """
    if os.getenv("PORTKEY_API_KEY", "").strip():
        return "portkey"
    if os.getenv("OPENAI_API_KEY", "").strip():
        return "openai"
    return "local"


def _maybe_enable_tracing() -> None:
    """
    If a LangSmith key is present, turn on tracing so every graph run shows up at
    smith.langchain.com (per-node latency, tokens, inputs/outputs). No-op without a key.
    """
    key = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")
    if key:
        os.environ.setdefault("LANGCHAIN_API_KEY", key)
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
        os.environ.setdefault("LANGCHAIN_PROJECT", os.getenv("LANGCHAIN_PROJECT", "fintech-llmops-agent"))


_maybe_enable_tracing()


# --------------------------------------------------------------------------- #
#  Header hygiene: strip client telemetry headers before they hit the gateway
# --------------------------------------------------------------------------- #
def _clean_transport():
    """
    Some OpenAI-compatible clients attach x-stainless-* telemetry headers that
    a strict gateway rejects. This transport removes them on the way out.
    """
    import httpx

    class _CleanHeaders(httpx.HTTPTransport):
        def handle_request(self, request):
            for h in list(request.headers.keys()):
                if h.lower().startswith("x-stainless-"):
                    del request.headers[h]
            return super().handle_request(request)

    return _CleanHeaders()


# --------------------------------------------------------------------------- #
#  Chat model
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def get_chat_model(temperature: float = 0.0):
    """
    Return a LangChain chat model, chosen from the environment (see provider()).

    portkey: ChatOpenAI pointed at the Portkey base URL, authenticated with the
             x-portkey-api-key header (NOT bearer); the OpenAI api_key is a dummy.
    openai:  ChatOpenAI straight to OpenAI with your own key.
    local:   a small offline model, still a real generation path.
    """
    p = provider()

    if p == "portkey":
        import httpx
        from langchain_openai import ChatOpenAI

        base_url = os.environ["PORTKEY_BASE_URL"].rstrip("/")
        model = os.getenv("LLM_MODEL", "").strip()
        headers = {"x-portkey-api-key": os.environ["PORTKEY_API_KEY"].strip()}

        return ChatOpenAI(
            model=model,
            temperature=temperature,
            base_url=base_url,
            api_key="pk-dummy",  # gateway authenticates via the header above
            default_headers=headers,
            http_client=httpx.Client(transport=_clean_transport(), timeout=60.0),
            max_retries=2,
        )

    if p == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=temperature,
            api_key=os.environ["OPENAI_API_KEY"].strip(),
            max_retries=2,
        )

    # ---- keyless fallback: small local model, still a real generation path ---
    return _LocalChat()


class _LocalChat:
    """
    Minimal local chat model so the pipeline runs without a gateway.
    Exposes .invoke(messages)->obj with .content, matching how the graph calls it.
    """

    def __init__(self) -> None:
        self._pipe = None

    def _ensure(self):
        if self._pipe is None:
            try:
                from transformers import pipeline
            except ImportError as e:
                raise RuntimeError(
                    "No API key is set and the offline model is not installed. "
                    "Set OPENAI_API_KEY or PORTKEY_API_KEY in .env, or run "
                    "`pip install -r requirements-local.txt` to use the local model."
                ) from e

            model_id = os.getenv("LOCAL_MODEL", "HuggingFaceTB/SmolLM2-360M-Instruct")
            max_tokens = int(os.getenv("LOCAL_MAX_TOKENS", "256"))
            self._pipe = pipeline("text-generation", model=model_id, max_new_tokens=max_tokens)
        return self._pipe

    def invoke(self, messages):
        pipe = self._ensure()
        # messages: list of (role, content) tuples or LangChain messages
        prompt = _flatten(messages)
        out = pipe(prompt, do_sample=False, return_full_text=False)
        text = out[0]["generated_text"].strip()
        return _Msg(text)


class _Msg:
    def __init__(self, content: str) -> None:
        self.content = content


def _flatten(messages) -> str:
    parts = []
    for m in messages:
        if isinstance(m, tuple):
            role, content = m
        else:  # LangChain message
            role, content = getattr(m, "type", "user"), getattr(m, "content", str(m))
        parts.append(f"{role}: {content}")
    parts.append("assistant:")
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
#  Retrieval note
# --------------------------------------------------------------------------- #
# This demo's graph grounds each answer on policy BY INTENT (see the retrieve node
# in src/graph.py: it maps the routed intent -> the matching policy text). That is
# a deliberate choice for a Day 8 shipping demo, so no embedding model is needed.
# To extend to vector RAG, add an embedder here and have retrieve() search a vector
# store instead of the intent -> policy map; every downstream gate/canary/monitor
# works unchanged.
