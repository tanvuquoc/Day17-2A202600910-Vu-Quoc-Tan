from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from model_provider import ProviderConfig, normalize_provider

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


@dataclass
class LabConfig:
    base_dir: Path
    data_dir: Path
    state_dir: Path
    compact_threshold_tokens: int
    compact_keep_messages: int
    model: ProviderConfig
    judge_model: ProviderConfig


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _provider_config(prefix: str = "LLM") -> ProviderConfig:
    provider = normalize_provider(os.getenv(f"{prefix}_PROVIDER", os.getenv("LLM_PROVIDER", "openrouter")))
    model_name = os.getenv(f"{prefix}_MODEL", os.getenv("LLM_MODEL", "offline-dummy-model"))
    temperature_raw = os.getenv(f"{prefix}_TEMPERATURE", os.getenv("LLM_TEMPERATURE", "0.2"))

    try:
        temperature = float(temperature_raw)
    except ValueError:
        temperature = 0.2

    api_key = None
    base_url = None

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
    elif provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    elif provider == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY")
    elif provider == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL")
    elif provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY")
        base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    elif provider == "custom":
        api_key = os.getenv("CUSTOM_API_KEY")
        base_url = os.getenv("CUSTOM_BASE_URL")

    return ProviderConfig(
        provider=provider,
        model_name=model_name,
        temperature=temperature,
        api_key=api_key,
        base_url=base_url,
    )


def load_config(base_dir: Path | None = None) -> LabConfig:
    root = (base_dir or Path(__file__).resolve().parent.parent).resolve()

    if load_dotenv is not None:
        env_path = root / ".env"
        if env_path.exists():
            load_dotenv(env_path)

    data_dir = root / "data"
    state_dir = root / "state"
    state_dir.mkdir(parents=True, exist_ok=True)

    return LabConfig(
        base_dir=root,
        data_dir=data_dir,
        state_dir=state_dir,
        compact_threshold_tokens=_env_int("COMPACT_THRESHOLD_TOKENS", 800),
        compact_keep_messages=_env_int("COMPACT_KEEP_MESSAGES", 6),
        model=_provider_config("LLM"),
        judge_model=_provider_config("JUDGE"),
    )