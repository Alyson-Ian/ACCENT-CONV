# Architecture

```text
Upload / microphone
        │
        ▼
Validate size, format, duration ── keep original recording
        │
        ▼
Decode / mono / 16 kHz / conservative normalization
        │
        ├──► OpenAI Whisper ──► user reviews or corrects transcript
        │
        ▼
TokAN inference CLI ──► VAD chunks / speech tokens / token conversion
        │                  / source speaker embedding / waveform synthesis
        ▼
Normalize peak, validate generated audio, transcribe with Whisper
        │
        ▼
Compare words and duration, show warning, play and download WAV
```

The Gradio process owns the UI, preprocessing, Whisper models, output directory, and quality checks. `models/accent_converter.py` starts the upstream TokAN script in a subprocess so TokAN's research dependencies can live in their own Python environment. TokAN downloads and caches its checkpoints upstream. The subprocess has a configurable timeout, captures error details, and must create a non-empty output WAV to succeed.

At CPU runtime, the adapter writes a temporary inference script that changes the released direct CUDA placement to use the selected device. It leaves the TokAN checkout untouched and refuses to patch if the expected source fragment is not unique. The source waveform is preserved as a separate output artifact; preprocessing always writes a temporary converted copy.

Word preservation is estimated by Whisper transcript token equality and similarity. This can catch some errors but cannot establish phonetic intelligibility or accent quality. Accent similarity and speaker identity require a suitable evaluation set and human listening; the application does not claim those are automatically verified.
