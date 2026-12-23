"""What a model has to implement. Subclass `Model` to add your own (see plugins/example_plugin.py)."""

from __future__ import annotations

import contextlib
import threading
from typing import Any

import numpy as np
from PIL import Image

from ..results import Detection


class ModelError(RuntimeError):
    """The model cannot answer; the message is shown to the user."""


class Model:
    """A model from models.yaml. Override the methods for what it can do and list them in `capabilities`."""

    capabilities: frozenset[str] = frozenset()  # any of: detect, segment, generate
    remote = False  # True when requests can run in parallel, as with an API

    def __init__(self, name: str, model: str, options: dict[str, Any]):
        self.name = name
        self.model = model
        self.options = options
        self._loaded = False
        self._lock = threading.RLock()

    # Lifecycle

    def problem(self) -> str | None:
        """Reason the model cannot be used as configured (missing key or package), else None."""
        return None

    def load(self) -> None:
        """Load weights. Called once, before the first request."""

    def unload(self) -> None:
        """Release memory."""

    @contextlib.contextmanager
    def session(self):
        """Hold the model ready for use; local models serve one request at a time."""
        with contextlib.nullcontext() if self.remote and self._loaded else self._lock:
            if not self._loaded:
                if problem := self.problem():
                    raise ModelError(problem)
                self.load()
                self._loaded = True
            yield self

    def release(self) -> None:
        with self._lock:
            if self._loaded:
                self.unload()
                self._loaded = False

    # Capabilities

    def detect(self, image: Image.Image, prompts: list[str], threshold: float | None, hint: str) -> list[Detection]:
        """Find every object that matches a prompt. `hint` holds free-text instructions, often empty."""
        raise NotImplementedError

    def segment(self, image: Image.Image, boxes=None, points=None) -> list[tuple[np.ndarray, float]]:
        """One (mask, score) per box, or a single one for `points`, a list of (x, y, is_positive)."""
        raise NotImplementedError

    def generate(self, prompt: str, image: Image.Image | None, schema: dict) -> Any:
        """Answer `prompt` with parsed JSON that follows `schema`."""
        raise NotImplementedError


def pick_device(requested: str | None = None) -> str:
    import os

    import torch

    requested = requested or os.getenv('AI_DEVICE')
    if requested and requested != 'auto':
        return requested
    if torch.cuda.is_available():
        return 'cuda'
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


def free_memory() -> None:
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def missing_package(*names: str) -> str | None:
    import importlib.util

    missing = [name for name in names if importlib.util.find_spec(name) is None]
    if not missing:
        return None
    profile = 'full' if 'ultralytics' in missing else 'local'
    return (
        f'Not installed: {", ".join(missing)}. Run "python lsai.py setup --install {profile}", then '
        '"python lsai.py up" again.'
    )
