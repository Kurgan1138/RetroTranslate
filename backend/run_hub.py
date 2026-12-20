"""Launch the Retrotranslate hub for live runs (Task 1.5).

Sets the local llama.cpp model IDs (single multimodal Qwen4 model serves
both OCR and translation) unless overridden by ``RT_*`` env vars, then runs
uvicorn on 127.0.0.1:8765.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))

MODEL = (
    r"H:\text-generation-webui-main\user_data\models\qwen4_unbound\IQ4_XS"
    r"\Qwen4-35B-A3B-Unbound-IQ4_XS-00001-of-00002.gguf"
)
os.environ.setdefault("RT_VISION_MODEL", MODEL)
os.environ.setdefault("RT_TEXT_MODEL", MODEL)

import logging  # noqa: E402

import uvicorn  # noqa: E402

from app.main import app  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="info")