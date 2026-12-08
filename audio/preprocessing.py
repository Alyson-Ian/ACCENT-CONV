"""Decode and prepare audio without modifying the uploaded original."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from config import SAMPLE_RATE
from utils.validation import AudioInfo, validate_audio


def prepare_audio(path: str | Path, destination: str | Path) -> tuple[AudioInfo, float]:
    """Convert supported input to normalized mono WAV and report silence fraction."""
    import librosa

    info = validate_audio(path)
    samples, _ = librosa.load(str(info.path), sr=SAMPLE_RATE, mono=True)
    if samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("No valid audio samples were found in this recording.")
    peak = float(np.max(np.abs(samples)))
    if peak < 1e-5:
        raise ValueError("This recording is almost silent. Check the microphone and try again.")
    # Peak normalization is deliberately conservative; the original is untouched.
    samples = samples * min(0.95 / peak, 4.0)
    frame_rms = librosa.feature.rms(y=samples, frame_length=1024, hop_length=512)[0]
    silence_fraction = float(np.mean(frame_rms < 0.008)) if frame_rms.size else 0.0
    output = Path(destination)
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), samples, SAMPLE_RATE, subtype="PCM_16")
    return info, silence_fraction
