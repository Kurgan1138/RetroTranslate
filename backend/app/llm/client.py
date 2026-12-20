"""OpenAI-compatible client configuration (Task 1.4).

All LLM/VLM traffic goes through a single ``AsyncOpenAI`` client pointed at a
local OpenAI-compatible server (Ollama / LM Studio / llama.cpp), per
``AGENTS.md`` §2 and ``docs/03-ai-pipelines.md``. No cloud-only APIs or
hardcoded secrets.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from openai import AsyncOpenAI

#: Default local llama.cpp server endpoint; override via LLMConfig or RT_LLM_BASE_URL.
DEFAULT_BASE_URL = "http://127.0.0.1:9931/v1"


@dataclass(frozen=True)
class LLMConfig:
    """Connection + model settings for the local AI server."""

    base_url: str = DEFAULT_BASE_URL
    api_key: str = "not-needed"  # local servers ignore the key
    vision_model: str = "qwen4-vl"  # OCR (image -> text)
    text_model: str = "qwen4"  # translation / agent
    # Local 35B multimodal inference can exceed a minute on CPU-heavy boxes.
    request_timeout: float = 240.0
    #: Passed as ``extra_body`` to every chat call. llama.cpp honours
    #: ``chat_template_kwargs``; disabling reasoning avoids long think-then-
    #: empty responses and is ~2.7x faster on the local server.
    extra_body: dict[str, Any] | None = None

    @classmethod
    def from_env(cls) -> LLMConfig:
        """Build an ``LLMConfig`` from ``RT_*`` environment variables."""
        return cls(
            base_url=os.environ.get("RT_LLM_BASE_URL", DEFAULT_BASE_URL),
            api_key=os.environ.get("RT_LLM_API_KEY", "not-needed"),
            vision_model=os.environ.get("RT_VISION_MODEL", "qwen4-vl"),
            text_model=os.environ.get("RT_TEXT_MODEL", "qwen4"),
            extra_body={"chat_template_kwargs": {"reasoning": False}},
        )


def make_client(cfg: LLMConfig) -> AsyncOpenAI:
    """Build the shared ``AsyncOpenAI`` client for *cfg*."""
    return AsyncOpenAI(
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        timeout=cfg.request_timeout,
    )