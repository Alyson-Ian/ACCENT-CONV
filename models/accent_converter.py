"""Adapter for the real TokAN accent-normalization inference engine."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from config import TOKAN_ROOT, TOKAN_TIMEOUT_SECONDS
logger = logging.getLogger(__name__)


class TokANConverter:
    """Invoke the official TokAN inference implementation; no synthetic fallback."""

    def __init__(self, repository: Path = TOKAN_ROOT) -> None:
        self.repository = repository.expanduser().resolve()

    def convert(self, input_path: str | Path, output_path: str | Path) -> None:
        """Run TokAN inference. First run downloads upstream model checkpoints."""
        inference = self.repository / "inference.py"
        if not inference.is_file():
            raise RuntimeError(
                f"TokAN is not installed at {self.repository}. Follow the setup steps in README.md, "
                "or set TOKAN_ROOT to your TokAN checkout."
            )
        output = Path(output_path).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        tok_an_python = os.getenv("TOKAN_PYTHON", sys.executable)
        command = [tok_an_python, str(inference), "--input_path", str(Path(input_path).resolve()),
                   "--output_path", str(output), "--download_models", "--preserve_duration"]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(self.repository) + os.pathsep + env.get("PYTHONPATH", "")

        # Inspect the engine interpreter; app and TokAN environments can differ.
        try:
            device_check = subprocess.run(
                [tok_an_python, "-c", "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')"],
                capture_output=True, text=True, timeout=30, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"Could not start the TokAN Python interpreter: {tok_an_python}") from exc
        if device_check.returncode != 0:
            raise RuntimeError("TokAN's Python environment could not import PyTorch. Install its dependencies first.\n" +
                               (device_check.stderr or "").strip()[-1500:])
        engine_device = device_check.stdout.strip().splitlines()[-1:]
        engine_device = engine_device[0] if engine_device else "cpu"
        if engine_device not in {"cpu", "cuda"}:
            raise RuntimeError("TokAN's Python environment returned an unknown device status.")

        # TokAN's released inference script places its HuBERT encoder on CUDA directly.
        # On CPU, use a temporary one-line device-aware copy instead of editing vendor files.
        if engine_device == "cpu":
            source = inference.read_text(encoding="utf-8")
            old = ").cuda()"
            if source.count(old) != 1:
                raise RuntimeError(
                    "This TokAN checkout has changed its CPU device setup. Review its inference.py before using CPU mode."
                )
            with tempfile.TemporaryDirectory(prefix="accent-tokan-") as temp_dir:
                patched = Path(temp_dir) / "inference.py"
                patched.write_text(source.replace(old, ").to(self.device)"), encoding="utf-8")
                command[1] = str(patched)
                self._run(command, env, output, self.repository, engine_device)
        else:
            self._run(command, env, output, self.repository, engine_device)

    @staticmethod
    def _run(command: list[str], env: dict[str, str], output: Path, repository: Path, device: str) -> None:
        logger.info("Starting TokAN accent conversion on %s", device)
        try:
            completed = subprocess.run(
                command, cwd=str(repository), env=env, capture_output=True,
                text=True, timeout=TOKAN_TIMEOUT_SECONDS, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Accent conversion took too long and was stopped. Try a shorter recording.") from exc
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "No error details were returned.").strip()
            raise RuntimeError("TokAN conversion failed. Check its dependencies and model downloads.\n" + detail[-2500:])
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError("TokAN finished without creating an output audio file.")


def get_converter() -> TokANConverter:
    """Return the cached lightweight adapter; checkpoints are cached by TokAN."""
    return TokANConverter()
