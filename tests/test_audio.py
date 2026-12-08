from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from audio.postprocessing import postprocess_audio
from audio.preprocessing import prepare_audio


class AudioTests(unittest.TestCase):
    def test_prepare_audio_creates_mono_16khz_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "stereo.wav"
            target = Path(directory) / "prepared.wav"
            signal = np.column_stack([np.sin(np.arange(32_000) / 30), np.sin(np.arange(32_000) / 20)]) * 0.1
            sf.write(source, signal, 16_000)
            _, silence = prepare_audio(source, target)
            prepared, rate = sf.read(target, always_2d=True)
            self.assertEqual(rate, 16_000)
            self.assertEqual(prepared.shape[1], 1)
            self.assertLessEqual(np.max(np.abs(prepared)), 0.951)
            self.assertLess(silence, 0.1)
            self.assertEqual(sf.info(source).channels, 2)

    def test_postprocess_rejects_silence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "silent.wav"
            sf.write(path, np.zeros(16_000, dtype=np.float32), 16_000)
            with self.assertRaisesRegex(ValueError, "silent audio"):
                postprocess_audio(path)


if __name__ == "__main__":
    unittest.main()
