# American Accent Converter AI

A local Gradio application that accepts an English recording, transcribes it for review, then runs the real TokAN speech-to-speech accent-normalization model. TokAN converts speech tokens and synthesizes speech while conditioning on a voice embedding from the input. The app does not rewrite the sentence and ask ordinary text-to-speech to read it.

## Current status

This repository contains the application and a TokAN adapter. It does **not** bundle the TokAN repository or its large model checkpoints. The conversion button works after TokAN's separate research dependencies and model files are installed. The app deliberately reports a setup error if the engine is missing; it has no fake conversion mode.

TokAN is an inference-only research release for accent normalization. Its code repository is MIT licensed, but model checkpoints and the dependencies it downloads may have separate terms. Check each model card and dependency license before redistribution or commercial use. OpenVoice V2 was reviewed but not selected: its own FAQ says its tone-color converter does not clone accent; the base TTS speaker controls accent. That would make OpenVoice a poor match for direct conversion of a recording.

The upstream TokAN setup notes recommend Python 3.8+ and PyTorch up to 2.5.1; fairseq installation can require an older pip and a C compiler. Its inference script splits long recordings with voice activity detection. This app caps clips at ten minutes, lets TokAN handle its own chunking, and does not claim real-time operation. CPU inference is supported by a small, temporary compatibility adjustment for the released inference script's direct `.cuda()` call; the vendor checkout is never edited. CUDA is used when the app's PyTorch environment detects it.

## Requirements

- Python 3.10 or 3.11 is recommended.
- FFmpeg is recommended for MP3 decode support on systems where the installed libsndfile cannot read MP3.
- 8 GB RAM minimum; 16 GB or more is recommended. GPU inference needs a compatible NVIDIA driver, CUDA-enabled PyTorch, and enough VRAM for TokAN's models. CPU works but may be slow.
- Internet access is needed for the initial Whisper and TokAN checkpoint downloads. Audio processing runs locally after setup.

## Install

Create the app environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install PyTorch for your computer using the command from [the PyTorch install selector](https://pytorch.org/get-started/locally/), then install the app dependencies:

```bash
pip install -r requirements.txt
```

Set up TokAN in its own checkout and environment. Keeping its research dependencies separate helps avoid conflicts with Gradio and Whisper:

```bash
git clone --recurse-submodules https://github.com/abylouw/TokAN.git vendor/TokAN
python3.11 -m venv .venv-tokan
source .venv-tokan/bin/activate
python -m pip install 'pip<=24.0'
```

Install a compatible PyTorch build in `.venv-tokan`, following TokAN's current README. Then, from the project directory:

```bash
cd vendor/TokAN/third_party/fairseq
pip install -e .
cd ../../../..
pip install -r vendor/TokAN/requirements.txt
pip install -e vendor/TokAN
```

The upstream fairseq submodule and its dependencies can be sensitive to compiler and package versions. If this setup fails, follow the current [TokAN installation guide](https://github.com/abylouw/TokAN#installation). Configure the app to use the separate interpreter:

```bash
export TOKAN_ROOT="$PWD/vendor/TokAN"
export TOKAN_PYTHON="$PWD/.venv-tokan/bin/python"
```

On Windows PowerShell, use `$env:TOKAN_ROOT="$PWD/vendor/TokAN"` and `$env:TOKAN_PYTHON="$PWD/.venv-tokan/Scripts/python.exe"`.

The first conversion downloads TokAN checkpoints and can take a while. Whisper's selected model is downloaded on first transcription. The default Whisper model is `base`; choose another supported model with `WHISPER_MODEL` (for example `small` for higher accuracy and higher resource use).

## Launch

From the activated app environment and project root:

```bash
python app.py
```

Open the local address printed by Gradio. Use **Upload** or **Microphone**, select **Transcribe & review words**, correct the transcript if needed, and then choose **Convert Accent**. The app shows the original and converted recordings, an automatic transcript comparison, and a WAV download.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `TOKAN_ROOT` | `vendor/TokAN` | TokAN source checkout |
| `TOKAN_PYTHON` | app Python interpreter | Python executable with TokAN dependencies installed |
| `WHISPER_MODEL` | `base` | OpenAI Whisper model size/name |
| `ACCENT_OUTPUT_DIR` | `outputs` | Original and converted files |
| `MAX_UPLOAD_MB` | `50` | Maximum upload size |
| `MAX_AUDIO_SECONDS` | `600` | Maximum clip duration |
| `TOKAN_TIMEOUT_SECONDS` | `3600` | Maximum conversion run time |

## Model selection and limits

TokAN is a direct accent-normalization pipeline: it extracts speech tokens, predicts converted tokens, and synthesizes a waveform using the source speaker embedding. Its release is new and inference-only, and its maintainers note that the code is still under development. General American accent strength, word accuracy, voice similarity, emotion, and output quality can vary by voice and recording. No audio-quality score can prove that output is sufficiently American or that identity was preserved.

Whisper transcribes the input so the user can review it. The model conversion itself is speech-to-speech, not transcript-conditioned. After conversion, Whisper transcribes the result and the app compares the token sequence with the reviewed transcript. A mismatch is a warning; a match is not a guarantee because both transcription passes can make the same error. Always listen to the result. The app will not silently edit or fill in words.

TokAN's currently documented conversion conditions from the source recording; it does not offer a dedicated selectable General American target label in this app. The published accent-normalization work and demos show accent normalization, but this application has not been evaluated on a multi-speaker General American benchmark. Treat the title's target as the intended direction, not a measured quality guarantee. Do not rely on it for professional voiceover without listening and checking the output.

Only process recordings you have permission to use. The application does not send audio to a hosted service, though first-time model setup downloads model files from upstream services. Generated files are saved in the configured output folder; remove them when no longer needed.

## Troubleshooting

- **TokAN is not installed:** install the upstream checkout and set `TOKAN_ROOT` / `TOKAN_PYTHON`.
- **Model download or network error:** confirm internet access and retry. Remove incomplete checkpoint files according to TokAN's instructions.
- **Fairseq / PyTorch errors:** use the versions recommended by TokAN and keep TokAN in its separate Python environment.
- **MP3 will not decode:** install FFmpeg or convert the clip to WAV/FLAC.
- **No speech found:** use a clearer recording with less background noise and check microphone permissions.
- **Word check warning:** review the generated transcript and listen to the full converted clip. The model may have omitted or changed speech.
- **Slow conversion:** run on a supported CUDA GPU or shorten the input. The app does not provide real-time conversion.

## Project layout

```text
app.py                      Gradio interface and orchestration
config.py                   Environment-based settings
audio/                      Input preparation and output checks
models/                     Whisper and TokAN adapters
utils/                      Device detection and audio validation
tests/                      Unit tests for local audio and pipeline logic
docs/architecture.md        System design and data flow
outputs/                    Generated WAV files (ignored by Git)
```

## Tests

The tests use generated audio and mock the heavyweight model adapters, so they check application logic without downloading model weights or claiming model quality:

```bash
python -m unittest discover -s tests -v
```

Testing real accent quality requires recordings from multiple consenting speakers and human listening review. No such recordings or benchmark are included here, so no conversion-quality result is claimed.

## References

- [TokAN official implementation and setup](https://github.com/abylouw/TokAN)
- [TokAN paper, Interspeech 2025](https://www.isca-archive.org/interspeech_2025/bai25_interspeech.pdf)
- [OpenVoice V2 FAQ](https://github.com/Render-AI-Team/OpenVoice/blob/v2/docs/QA.md)
- [OpenAI Whisper](https://github.com/openai/whisper)
