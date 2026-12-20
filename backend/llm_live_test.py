"""Live smoke test for the LLM translator (Task 1.4) against a local server.

Runs the full OCR -> cache -> translate pipeline twice on the same image and
asserts the second run is a cache hit. Skips (exit 0) unless
``RT_LLM_BASE_URL`` is set, e.g.::

    $env:RT_LLM_BASE_URL = "http://127.0.0.1:11434/v1"
    $env:RT_VISION_MODEL = "qwen4-vl"
    $env:RT_TEXT_MODEL   = "qwen4"
    python backend/llm_live_test.py --png crop.png
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.llm import LLMConfig, TranslationCache, Translator, make_client  # noqa: E402
from app.vision import load_frame  # noqa: E402


async def run(png: Path, cfg: LLMConfig, cache_path: Path) -> int:
    image = load_frame(png)
    with TranslationCache(cache_path) as cache:
        translator = Translator(make_client(cfg), cfg, cache=cache)
        first = await translator.process(image, rom_hash="live-smoke")
        second = await translator.process(image, rom_hash="live-smoke")
    print(f"OCR      : {first.source_text!r}")
    print(f"speaker  : {first.speaker!r}")
    print(f"translate: {first.translation!r}")
    print(f"cached   : first={first.cached} second={second.cached}")
    if not second.cached:
        print("FAIL: repeat line was not served from cache")
        return 1
    print("PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--png", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path(os.environ.get("TEMP", ".")) / "rt_llm_cache.db")
    args = parser.parse_args()

    base_url = os.environ.get("RT_LLM_BASE_URL")
    if not base_url:
        print("SKIP: set RT_LLM_BASE_URL (and RT_VISION_MODEL/RT_TEXT_MODEL) to run live")
        return 0
    if not args.png.is_file():
        print(f"FAIL: png not found: {args.png}")
        return 1

    cfg = LLMConfig(
        base_url=base_url,
        vision_model=os.environ.get("RT_VISION_MODEL", "qwen4-vl"),
        text_model=os.environ.get("RT_TEXT_MODEL", "qwen4"),
    )
    try:
        return asyncio.run(run(args.png, cfg, args.cache))
    except Exception as exc:  # noqa: BLE001 - report any server/parse failure
        print(f"FAIL: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())