"""Application settings, configurable through environment variables."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.getenv("ACCENT_OUTPUT_DIR", str(PROJECT_ROOT / "outputs")))
TOKAN_ROOT = Path(os.getenv("TOKAN_ROOT", str(PROJECT_ROOT / "vendor" / "TokAN"))).expanduser()
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
MAX_AUDIO_SECONDS = int(os.getenv("MAX_AUDIO_SECONDS", "600"))
MIN_AUDIO_SECONDS = float(os.getenv("MIN_AUDIO_SECONDS", "0.5"))
TOKAN_TIMEOUT_SECONDS = int(os.getenv("TOKAN_TIMEOUT_SECONDS", "3600"))
SAMPLE_RATE = 16_000
SUPPORTED_SUFFIXES = {".wav", ".mp3", ".flac"}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
