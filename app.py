"""Gradio interface for local English accent normalization."""

from __future__ import annotations

import difflib
import logging
import re
import shutil
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory

import gradio as gr

from audio.postprocessing import postprocess_audio
from audio.preprocessing import prepare_audio
from config import MAX_UPLOAD_MB, OUTPUT_DIR, TOKAN_TIMEOUT_SECONDS
from models.accent_converter import get_converter
from models.speech_recognition import transcribe
from utils.device import get_device
from utils.validation import validate_audio

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("accent_converter")


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:['’][a-z0-9]+)*", text.casefold())


def analyze_recording(audio_path: str | None):
    """Validate and transcribe a recording so the user can review the words."""
    if not audio_path:
        return "", "Add an audio file or make a microphone recording first."
    try:
        with TemporaryDirectory(prefix="accent-analyze-") as temp_dir:
            wav_path = Path(temp_dir) / "input.wav"
            info, silence_fraction = prepare_audio(audio_path, wav_path)
            transcript = transcribe(wav_path)
        note = f"Ready to review · {info.duration_seconds:.1f} sec · {info.sample_rate:,} Hz · {info.channels} channel(s)"
        if silence_fraction > 0.45:
            note += " · Much of the recording is quiet; check that the full sentence was captured."
        return transcript, note
    except Exception as exc:
        logger.exception("Audio analysis failed")
        return "", f"Could not prepare this recording: {exc}"


def convert_recording(audio_path: str | None, reviewed_text: str | None, progress=gr.Progress()):
    """Convert speech with TokAN and compare Whisper transcripts for quality feedback."""
    if not audio_path:
        return None, None, "Add an audio file or make a microphone recording first.", ""
    expected = _tokens(reviewed_text or "")
    if not expected:
        return None, None, "Review the transcript before converting so the result can be checked for missing or changed words.", ""
    try:
        progress(0.05, desc="Checking audio")
        validate_audio(audio_path)
        job_id = uuid.uuid4().hex
        output_path = OUTPUT_DIR / f"converted-{job_id}.wav"
        with TemporaryDirectory(prefix="accent-convert-") as temp_dir:
            input_path = Path(temp_dir) / "input.wav"
            info, silence_fraction = prepare_audio(audio_path, input_path)
            progress(0.15, desc="Preparing speech recognition")
            # Ensure the same original audio path can be used after Gradio cleans uploads.
            original_copy = OUTPUT_DIR / f"original-{job_id}{Path(audio_path).suffix.lower()}"
            shutil.copy2(audio_path, original_copy)
            progress(0.25, desc="Converting accent with TokAN (first run downloads models)")
            get_converter().convert(input_path, output_path)
        progress(0.8, desc="Checking converted speech")
        output_duration, _ = postprocess_audio(output_path)
        with TemporaryDirectory(prefix="accent-check-") as temp_dir:
            check_path = Path(temp_dir) / "converted.wav"
            shutil.copy2(output_path, check_path)
            converted_text = transcribe(check_path)
        actual = _tokens(converted_text)
        ratio = difflib.SequenceMatcher(a=expected, b=actual, autojunk=False).ratio()
        if expected == actual:
            quality = "Word check passed: Whisper heard the same words in both transcripts. This is an automatic check, not a guarantee."
        else:
            quality = (
                f"Word check needs review: Whisper transcript similarity is {ratio:.0%}. "
                "Listen to the result and compare it with your reviewed transcript; the conversion may have changed or missed words."
            )
        if abs(output_duration - info.duration_seconds) > max(2.0, info.duration_seconds * 0.2):
            quality += " The output duration differs noticeably from the input."
        if silence_fraction > 0.45:
            quality += " The input contained long quiet sections, so check the beginning and end too."
        progress(1, desc="Complete")
        return str(original_copy), str(output_path), quality, converted_text
    except Exception as exc:
        logger.exception("Accent conversion failed")
        message = str(exc)
        if "No module named" in message or "TokAN" in message:
            message += f"\n\nSee README.md for setup. Engine timeout is {TOKAN_TIMEOUT_SECONDS // 60} minutes."
        return None, None, f"Conversion could not be completed: {message}", ""


def build_ui() -> gr.Blocks:
    """Build the complete upload, review, conversion, and download interface."""
    with gr.Blocks(title="American Accent Converter AI", theme=gr.themes.Soft(), css="""
      .gradio-container {max-width: 1050px !important; margin: auto;}
      .hero {padding: 24px 8px 10px; text-align: center;}
      .hero h1 {letter-spacing: -0.035em;}
      .hint {color: #667085; font-size: 0.95rem;}
      .panel {border-radius: 16px;}
    """) as demo:
        gr.Markdown("# AMERICAN ACCENT CONVERTER AI\n### Transform your spoken English toward General American English.", elem_classes=["hero"])
        gr.Markdown(
            f"Runs on your computer using **{get_device().upper()}**. Uploads and generated audio are processed locally. "
            "Review the transcript before conversion, then listen to the result because automatic word checks can miss errors.",
            elem_classes=["hint"],
        )
        with gr.Row():
            source_audio = gr.Audio(
                label="Your recording", sources=["upload", "microphone"], type="filepath",
                format="wav", max_length=600,
            )
            original_player = gr.Audio(label="Original audio preview", interactive=False)
        analyze_button = gr.Button("Transcribe & review words", variant="secondary")
        status = gr.Markdown("Add a WAV, MP3, or FLAC recording, or record with your microphone.")
        transcript = gr.Textbox(
            label="Review or correct the transcript", lines=4,
            placeholder="Your recognized words will appear here. Correct any errors before conversion.",
        )
        convert_button = gr.Button("Convert Accent", variant="primary")
        with gr.Row():
            converted_player = gr.Audio(label="Converted audio", interactive=False)
            download_file = gr.File(label="Download converted WAV")
        converted_transcript = gr.Textbox(label="Transcript of converted audio", lines=3, interactive=False)
        quality_status = gr.Markdown()
        reset = gr.ClearButton(
            [source_audio, original_player, status, transcript, converted_player, download_file,
             converted_transcript, quality_status], value="Reset",
        )
        analyze_button.click(analyze_recording, inputs=[source_audio], outputs=[transcript, status])
        convert_button.click(
            convert_recording, inputs=[source_audio, transcript],
            outputs=[original_player, converted_player, quality_status, converted_transcript],
        ).then(lambda file: file, inputs=[converted_player], outputs=[download_file])
    return demo


if __name__ == "__main__":
    build_ui().queue().launch()
