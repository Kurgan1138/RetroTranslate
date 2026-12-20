"""Probe the local llama.cpp server for reasoning-control kwargs."""

from __future__ import annotations

import asyncio
import json
import time

from openai import AsyncOpenAI

BASE = "http://127.0.0.1:9931/v1"
MODEL = (
    r"H:\text-generation-webui-main\user_data\models\qwen4_unbound\IQ4_XS"
    r"\Qwen4-35B-A3B-Unbound-IQ4_XS-00001-of-00002.gguf"
)


async def probe(client: AsyncOpenAI, label: str, **kw) -> None:
    t0 = time.perf_counter()
    try:
        resp = await client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "Say OK."}],
            **kw,
        )
        msg = resp.choices[0].message
        content = msg.content or ""
        reasoning = getattr(msg, "reasoning", None)
        print(
            f"{label}: {time.perf_counter() - t0:.1f}s "
            f"content={content[:60]!r} reasoning_len={len(reasoning or '')}"
        )
    except Exception as exc:  # noqa: BLE001
        print(f"{label}: ERROR {exc}")


async def main() -> None:
    client = AsyncOpenAI(base_url=BASE, api_key="x", timeout=120)
    await probe(client, "plain")
    await probe(client, "effort-low", reasoning_effort="low")
    await probe(client, "effort-none", reasoning_effort="none")
    await probe(
        client, "tpl-enable_thinking-false",
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    await probe(
        client, "tpl-reasoning-false",
        extra_body={"chat_template_kwargs": {"reasoning": False}},
    )


if __name__ == "__main__":
    asyncio.run(main())