from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from utils.validation import validate_audio


class ValidationTests(unittest.TestCase):
    def test_valid_wav_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "short.wav"
            sf.write(path, np.zeros(16_000, dtype=np.float32), 16_000)
            info = validate_audio(path)
            self.assertEqual(info.sample_rate, 16_000)
            self.assertAlmostEqual(info.duration_seconds, 1.0)

    def test_unsupported_format_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "voice.ogg"
            path.write_bytes(b"not audio")
            with self.assertRaisesRegex(ValueError, "WAV, MP3, and FLAC"):
                validate_audio(path)

    def test_empty_audio_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.wav"
            path.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "empty"):
                validate_audio(path)


if __name__ == "__main__":
    unittest.main()
