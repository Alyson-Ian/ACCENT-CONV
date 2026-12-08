"""Input validation for audio uploads and recordings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

from config import MAX_AUDIO_SECONDS, MAX_UPLOAD_MB, MIN_AUDIO_SECONDS, SUPPORTED_SUFFIXES


@dataclass(frozen=True)
class AudioInfo:
    path: Path
    duration_seconds: float
    sample_rate: int
    channels: int
    format: str


def validate_audio(path: str | Path) -> AudioInfo:
    """Validate file type, size, duration, and decodability."""
    audio_path = Path(path)
    if not audio_path.exists() or not audio_path.is_file():
        raise ValueError("Choose an audio file or record audio before continuing.")
    if audio_path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError("Supported formats are WAV, MP3, and FLAC.")
    size = audio_path.stat().st_size
    if size == 0:
        raise ValueError("The audio file is empty.")
    if size > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"The audio file is larger than the {MAX_UPLOAD_MB} MB limit.")
    try:
        info = sf.info(str(audio_path))
        duration, sample_rate, channels, frames = (
            float(info.duration), int(info.samplerate), int(info.channels), int(info.frames)
        )
        audio_format = str(info.format)
    except Exception:
        # MP3 support depends on the system libsndfile build; librosa has an
        # audioread fallback on systems where SoundFile cannot inspect MP3.
        try:
            import librosa

            samples, sample_rate = librosa.load(str(audio_path), sr=None, mono=False)
            frames = int(samples.shape[-1])
            channels = 1 if samples.ndim == 1 else int(samples.shape[0])
            duration = frames / sample_rate
            audio_format = audio_path.suffix[1:].upper()
        except Exception as exc:
            raise ValueError("The audio file could not be decoded. Try exporting it as WAV, MP3, or FLAC.") from exc
    if frames <= 0 or sample_rate <= 0 or channels <= 0:
        raise ValueError("The audio file has invalid audio properties.")
    if duration < MIN_AUDIO_SECONDS:
        raise ValueError(f"Please provide at least {MIN_AUDIO_SECONDS:g} seconds of audio.")
    if duration > MAX_AUDIO_SECONDS:
        raise ValueError(f"Audio must be {MAX_AUDIO_SECONDS // 60} minutes or shorter.")
    return AudioInfo(audio_path, duration, sample_rate, channels, audio_format)
