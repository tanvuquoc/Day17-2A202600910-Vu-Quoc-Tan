from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ProviderConfig:
    provider: str
    model_name: str
    temperature: float = 0.2
    api_key: str | None = None
    base_url: str | None = None


def normalize_provider(value: str) -> str:
    v = (value or "openai").strip().lower().replace("-", "_")

    aliases = {
        "open_router": "openrouter",
        "openai_compatible": "custom",
        "google": "gemini",
        "google_genai": "gemini",
        "anthorpic": "anthropic",
        "claude": "anthropic",
        "local": "ollama",
    }

    v = aliases.get(v, v)

    allowed = {"openai", "custom", "gemini", "anthropic", "ollama", "openrouter"}
    if v not in allowed:
        raise ValueError(f"Unsupported provider: {value}. Allowed: {sorted(allowed)}")

    return v


def build_chat_model(config: ProviderConfig):
    """
    Optional live LLM builder.

    Lab code below runs offline by default, so this function is only needed
    if you later want to connect a real model.
    """
    provider = normalize_provider(config.provider)

    if provider in {"openai", "custom", "openrouter"}:
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise RuntimeError("Install langchain-openai to use OpenAI/custom/openrouter.") from exc

        base_url = config.base_url
        api_key = config.api_key

        if provider == "openrouter":
            base_url = base_url or "https://openrouter.ai/api/v1"

        kwargs = {
            "model": config.model_name,
            "temperature": config.temperature,
        }

        if api_key:
            kwargs["api_key"] = api_key
        if base_url:
            kwargs["base_url"] = base_url

        return ChatOpenAI(**kwargs)

    if provider == "gemini":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise RuntimeError("Install langchain-google-genai to use Gemini.") from exc

        kwargs = {
            "model": config.model_name,
            "temperature": config.temperature,
        }
        if config.api_key:
            kwargs["google_api_key"] = config.api_key
        return ChatGoogleGenerativeAI(**kwargs)

    if provider == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as exc:
            raise RuntimeError("Install langchain-anthropic to use Anthropic.") from exc

        kwargs = {
            "model": config.model_name,
            "temperature": config.temperature,
        }
        if config.api_key:
            kwargs["api_key"] = config.api_key
        return ChatAnthropic(**kwargs)

    if provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            raise RuntimeError("Install langchain-ollama to use Ollama.") from exc

        kwargs = {
            "model": config.model_name,
            "temperature": config.temperature,
        }
        if config.base_url:
            kwargs["base_url"] = config.base_url
        return ChatOllama(**kwargs)

    raise ValueError(f"Unsupported provider: {provider}")