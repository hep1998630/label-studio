"""Maps the `provider` names of models.yaml to classes, importing each only when it is used."""

from __future__ import annotations

from importlib import import_module

from .base import Model, ModelError

PROVIDERS = {
    'openai': 'ls_ai.providers.openai_compat:OpenAICompatible',
    'anthropic': 'ls_ai.providers.claude:Claude',
    'hf-detector': 'ls_ai.providers.hf_detector:HFDetector',
    'sam': 'ls_ai.providers.sam:Sam',
    'sam3': 'ls_ai.providers.sam3:Sam3',
    'yolo': 'ls_ai.providers.yolo:Yolo',
}


def resolve(spec: dict) -> type[Model]:
    provider = spec.get('provider')
    path = spec.get('class') if provider == 'python' else PROVIDERS.get(provider)
    if not path:
        known = ', '.join([*PROVIDERS, 'python (with a "class")'])
        raise ModelError(f'Unknown provider "{provider}". Use one of: {known}')
    module, _, name = path.partition(':')
    try:
        return getattr(import_module(module), name)
    except (ImportError, AttributeError) as exc:
        raise ModelError(f'Cannot load {path}: {exc}') from exc
