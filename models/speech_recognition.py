"""Cached OpenAI Whisper transcription helpers."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from config import WHISPER_MODEL
from utils.device import get_device


@lru_cache(maxsize=1)
def _load_model(model_name: str):
    import whisper

    return whisper.load_model(model_name, device=get_device())


def transcribe(path: str | Path) -> str:
    """Transcribe English speech with punctuation using cached Whisper weights."""
    try:
        result = _load_model(WHISPER_MODEL).transcribe(
            str(path), language="en", task="transcribe", fp16=get_device() == "cuda"
        )
    except ImportError as exc:
        raise RuntimeError("Whisper is not installed. Install the project requirements and try again.") from exc
    text = str(result.get("text", "")).strip()
    if not text:
        raise ValueError("Whisper could not detect English speech. Try a clearer recording.")
    return text
