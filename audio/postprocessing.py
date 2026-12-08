"""Validate and gently normalize generated audio."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def postprocess_audio(path: str | Path) -> tuple[float, float]:
    """Check generated audio and apply safe peak limiting; return duration and peak."""
    audio_path = Path(path)
    samples, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
    if samples.size == 0 or sample_rate <= 0 or not np.isfinite(samples).all():
        raise ValueError("The conversion engine did not produce valid audio.")
    peak = float(np.max(np.abs(samples)))
    if peak < 1e-5:
        raise ValueError("The conversion engine produced silent audio.")
    if peak > 0.99:
        samples *= 0.99 / peak
        sf.write(str(audio_path), samples, sample_rate, subtype="PCM_16")
    return samples.shape[0] / sample_rate, min(peak, 0.99)
