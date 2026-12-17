from app.core.config import get_settings
from app.llm.base import FallbackLLM, LLMResult


class LangChainLLM:
    def __init__(self, provider: str):
        s = get_settings()
        self.provider = provider
        if provider == "anthropic":
            from langchain_anthropic import ChatAnthropic

            self.model = s.anthropic_model
            self.chat = ChatAnthropic(model=self.model, api_key=s.anthropic_api_key, timeout=s.llm_timeout_s, max_retries=0)
        else:
            from langchain_openai import ChatOpenAI

            self.model = s.openai_model
            self.compat = bool(s.openai_base_url)
            self.chat = ChatOpenAI(model=self.model, api_key=s.openai_api_key or "none", base_url=s.openai_base_url or None,
                                   timeout=s.llm_timeout_s, max_retries=0)

    def structured(self, schema, *, role, system, prompt, context) -> LLMResult:
        kw = {"method": get_settings().openai_structured_method} if getattr(self, "compat", False) else {}
        out = self.chat.with_structured_output(schema, include_raw=True, **kw).invoke([("system", system), ("human", prompt)])
        if out.get("parsed") is None:
            raise ValueError(f"unparseable output: {out.get('parsing_error')}")
        usage = getattr(out["raw"], "usage_metadata", None) or {}
        return LLMResult(out["parsed"], usage.get("input_tokens", 0), usage.get("output_tokens", 0), self.model, self.provider)


def _available() -> list[str]:
    s = get_settings()
    return [p for p, k in (("anthropic", s.anthropic_api_key), ("openai", s.openai_api_key or (s.openai_base_url and "local"))) if k]


def get_llm(role: str = "agent"):
    """role: supervisor | agent | cheap. Each role can pin a provider; 'auto' uses what has an API key."""
    s = get_settings()
    pref = {"supervisor": s.supervisor_provider, "agent": s.agent_provider, "cheap": s.cheap_provider}[role]
    avail = _available()
    if pref == "fake" or (pref == "auto" and not avail):
        from app.llm.fake import FakeLLM

        return FakeLLM()
    order = [pref] if pref in ("anthropic", "openai") else []
    # cheap role prefers OpenAI, the others prefer Anthropic; the other provider is the fallback
    pref_order = ["openai", "anthropic"] if role == "cheap" else ["anthropic", "openai"]
    order += [p for p in pref_order if p in avail and p not in order]
    return FallbackLLM([LangChainLLM(p) for p in order], s.llm_max_retries)
