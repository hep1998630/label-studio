"""Claude, through the Anthropic API."""

from __future__ import annotations

import math
import os

from .base import ModelError, missing_package
from .vlm import VisionLanguageModel, to_base64


def resized_size(width: int, height: int, max_edge: int, max_tokens: int) -> tuple[int, int]:
    """Size at which Claude sees an image. Sending exactly that keeps its pixel coordinates unambiguous.

    See https://platform.claude.com/docs/en/build-with-claude/vision-coordinates.md
    """

    def fits(w, h):
        return (
            math.ceil(w / 28) * 28 <= max_edge
            and math.ceil(h / 28) * 28 <= max_edge
            and math.ceil(w / 28) * math.ceil(h / 28) <= max_tokens
        )

    if fits(width, height):
        return width, height
    if height > width:
        h, w = resized_size(height, width, max_edge, max_tokens)
        return w, h
    aspect = width / height
    low, high = 1, width
    while low + 1 < high:
        middle = (low + high) // 2
        if fits(middle, max(round(middle / aspect), 1)):
            low = middle
        else:
            high = middle
    return low, max(round(low / aspect), 1)


class Claude(VisionLanguageModel):
    def __init__(self, name, model, options):
        super().__init__(name, model, {'box_format': 'pixel', **options})

    def problem(self):
        if missing := missing_package('anthropic'):
            return missing
        if not os.getenv('ANTHROPIC_API_KEY'):
            return 'ANTHROPIC_API_KEY is not set. Add it to ai_assist/.env, then run "python lsai.py up" again.'
        return None

    def load(self):
        import anthropic

        self.client = anthropic.Anthropic(timeout=float(self.options.get('timeout', 300)), max_retries=3)

    def prepare(self, image):
        # Models before Claude 4.7 process smaller images: set "standard_resolution: true" for those.
        limits = (1568, 1568) if self.options.get('standard_resolution') else (2576, 4784)
        size = resized_size(*image.size, *limits)
        return image if size == image.size else image.resize(size)

    def request(self, prompt, image, schema):
        import anthropic

        content = [{'type': 'text', 'text': prompt}]
        if image is not None:
            media_type, data = to_base64(image)
            source = {'type': 'base64', 'media_type': media_type, 'data': data}
            content.insert(0, {'type': 'image', 'source': source})
        output = {'format': {'type': 'json_schema', 'schema': schema}}
        if effort := self.options.get('effort'):
            output['effort'] = effort
        arguments = {
            'model': self.model,
            'max_tokens': int(self.options.get('max_tokens', 16000)),
            'messages': [{'role': 'user', 'content': content}],
            'output_config': output,
        }
        try:
            fallbacks = self.options.get('fallbacks')
            if fallbacks and 'haiku' not in self.model:  # Haiku has no fallback model
                response = self.client.beta.messages.create(
                    **arguments, betas=['server-side-fallback-2026-07-01'], fallbacks=fallbacks
                )
            else:
                response = self.client.messages.create(**arguments)
        except anthropic.AuthenticationError:
            raise ModelError(f'{self.name}: the API key was rejected') from None
        except anthropic.NotFoundError as exc:
            raise ModelError(f'{self.name}: model "{self.model}" not found ({exc.message})') from None
        except anthropic.RateLimitError:
            raise ModelError(f'{self.name}: rate limited; lower "concurrency" in models.yaml') from None
        except anthropic.APIConnectionError as exc:
            raise ModelError(f'{self.name}: cannot reach the Anthropic API ({exc})') from None
        except anthropic.APIStatusError as exc:
            raise ModelError(f'{self.name}: {exc.message}') from None
        text = ''.join(block.text for block in response.content if block.type == 'text')
        if response.stop_reason not in ('end_turn', 'max_tokens'):
            raise ModelError(f'{self.name}: no usable answer (stop reason: {response.stop_reason})')
        return text
