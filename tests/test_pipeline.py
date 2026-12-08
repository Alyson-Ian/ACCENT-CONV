from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from app import convert_recording


class FakeConverter:
    def convert(self, input_path, output_path):
        sf.write(output_path, np.sin(np.arange(24_000) / 25) * 0.1, 24_000)


class PipelineTests(unittest.TestCase):
    def test_pipeline_reports_matching_words(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.wav"
            sf.write(source, np.sin(np.arange(24_000) / 25) * 0.1, 24_000)
            with patch("app.get_converter", return_value=FakeConverter()), \
                 patch("app.transcribe", return_value="Hello there."):
                original, converted, status, converted_text = convert_recording(
                    str(source), "Hello there.", progress=lambda *_args, **_kwargs: None
                )
            self.assertTrue(Path(original).is_file())
            self.assertTrue(Path(converted).is_file())
            self.assertIn("same words", status)
            self.assertEqual(converted_text, "Hello there.")

    def test_pipeline_requires_reviewed_transcript(self):
        result = convert_recording("unused.wav", "", progress=lambda *_args, **_kwargs: None)
        self.assertIn("Review the transcript", result[2])


if __name__ == "__main__":
    unittest.main()
