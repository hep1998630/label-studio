"""Loads models.yaml, reloads it when edited, and keeps a limited number of local models in memory."""

from __future__ import annotations

import os
import re
import threading
from pathlib import Path

import yaml

from .providers import resolve
from .providers.base import Model, ModelError


def expand(value):
    """Replace ${VAR} and ${VAR:-default} in strings."""
    if isinstance(value, dict):
        return {k: expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v) for v in value]
    if isinstance(value, str):
        return re.sub(r'\$\{(\w+)(?::-([^}]*))?\}', lambda m: os.getenv(m[1]) or m[2] or '', value)
    return value


class Registry:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.max_loaded = max(int(os.getenv('AI_MAX_LOADED_MODELS', '3')), 1)
        self._lock = threading.Lock()
        self._stamp = None
        self._specs: dict[str, dict] = {}
        self._models: dict[str, Model] = {}
        self._recent: list[str] = []  # local models, least recently used first
        self._segmenter: str | None = None
        self._refresh()

    def _refresh(self) -> None:
        stamp = self.path.stat().st_mtime_ns
        if stamp == self._stamp:
            return
        try:
            raw = yaml.safe_load(self.path.read_text(encoding='utf-8')) or {}
        except yaml.YAMLError as exc:
            raise ModelError(f'{self.path.name} is not valid YAML: {exc}') from None
        specs = expand(raw.get('models') or {})
        for name, spec in specs.items():
            if not re.fullmatch(r'[\w.-]+', str(name)):
                raise ModelError(f'Model name "{name}": use letters, digits, ".", "-" and "_" only')
            if not isinstance(spec, dict) or not spec.get('provider'):
                raise ModelError(f'Model "{name}" needs a provider')
        for name in [n for n in self._models if specs.get(n) != self._specs.get(n)]:
            self._models.pop(name).release()
            self._recent = [n for n in self._recent if n != name]
        self._specs, self._segmenter, self._stamp = specs, raw.get('segmenter'), stamp

    def names(self) -> list[str]:
        with self._lock:
            self._refresh()
            return list(self._specs)

    def spec(self, name: str) -> dict:
        return self._specs[name]

    def get(self, name: str) -> Model:
        """The model, created but not loaded. Raises KeyError for an unknown name."""
        with self._lock:
            self._refresh()
            if name not in self._models:
                spec = self._specs[name]
                options = {k: v for k, v in spec.items() if k not in ('provider', 'model', 'class', 'description')}
                self._models[name] = resolve(spec)(name, spec.get('model', ''), options)
            model = self._models[name]
            if model.remote or model.problem():
                return model
            self._recent = [n for n in self._recent if n != name] + [name]
            extra = self._recent[: -self.max_loaded]
            self._recent = self._recent[-self.max_loaded :]
            evicted = [self._models[n] for n in extra]
        for old in evicted:
            old.release()
        return model

    def segmenter(self) -> Model | None:
        """Model that outlines the boxes of detectors without masks, if it is configured and installed."""
        if not self._segmenter or self._segmenter not in self._specs:
            return None
        model = self.get(self._segmenter)
        return None if model.problem() else model
