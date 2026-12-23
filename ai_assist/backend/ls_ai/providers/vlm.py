"""Shared behaviour of vision-language models: prompting for boxes and reading the reply."""

from __future__ import annotations

import base64
import io
import json
import re
from typing import Any

from PIL import Image

from ..results import Detection
from .base import Model, ModelError

# How each family of models expresses boxes. Using the wrong one gives plausible but misplaced boxes.
BOX_FORMATS = {
    'pixel': ('bbox_2d', '[x1, y1, x2, y2] in absolute pixels; the image is {w} pixels wide and {h} pixels high'),
    'norm1000': ('bbox_2d', '[x1, y1, x2, y2], normalized to 0-1000 of the image width and height'),
    'norm1000_yx': ('box_2d', '[ymin, xmin, ymax, xmax], normalized to 0-1000 of the image height and width'),
}


class VisionLanguageModel(Model):
    capabilities = frozenset({'detect', 'generate'})
    remote = True

    def __init__(self, name, model, options):
        super().__init__(name, model, options)
        self.box_format = options.get('box_format', 'norm1000')
        if self.box_format not in BOX_FORMATS:
            raise ModelError(f'{name}: box_format must be one of {", ".join(BOX_FORMATS)}')

    def request(self, prompt: str, image: Image.Image | None, schema: dict) -> str:
        """Send one request and return the text of the reply."""
        raise NotImplementedError

    def prepare(self, image: Image.Image) -> Image.Image:
        """Shrink an image to what the model accepts, so that pixel coordinates refer to what it sees."""
        side = int(self.options.get('max_image_side', 1536))
        if max(image.size) <= side:
            return image
        scale = side / max(image.size)
        return image.resize((max(round(image.width * scale), 1), max(round(image.height * scale), 1)))

    def generate(self, prompt, image, schema):
        return parse_json(self.request(prompt, image and self.prepare(image), schema))

    def detect(self, image, prompts, threshold, hint):
        sent = self.prepare(image)
        key, description = BOX_FORMATS[self.box_format]
        schema = _object(
            objects={
                'type': 'array',
                'items': _object(
                    label={'type': 'string', 'enum': list(dict.fromkeys(prompts))},
                    **{key: {'type': 'array', 'items': {'type': 'number'}}},
                ),
            }
        )
        lines = [
            'Locate every instance of these classes in the image:',
            *(f'- {p}' for p in prompts),
            'Give each instance its own tight box, including small and partly hidden ones. '
            'Do not report classes that are absent.',
            f'Boxes are {description.format(w=sent.width, h=sent.height)}.',
            f'Reply with JSON only: {{"objects": [{{"label": "<class>", "{key}": [n, n, n, n]}}]}}. '
            'Use an empty list when there is nothing to report.',
        ]
        if hint:
            lines.insert(-1, f'Additional instructions: {hint}')
        reply = self.request('\n'.join(lines), sent, schema)
        return self.read_boxes(reply, prompts, image.size, sent.size)

    def read_boxes(self, reply: str, prompts: list[str], size, sent_size) -> list[Detection]:
        try:
            data = parse_json(reply)
        except ModelError:
            # Replies cut off at the token limit still hold complete objects.
            data = [json.loads(m) for m in re.findall(r'\{[^{}]*\}', reply) if _is_json(m)]
            if not data:
                raise
        if isinstance(data, dict):
            lists = [v for v in data.values() if isinstance(v, list) and all(isinstance(i, dict) for i in v)]
            data = [data] if 'label' in data else (lists[0] if lists else [])

        index = {p.lower(): i for i, p in reversed(list(enumerate(prompts)))}
        reference = sent_size if self.box_format == 'pixel' else (1000, 1000)
        found = []
        for item in data if isinstance(data, list) else []:
            if not isinstance(item, dict):
                continue
            box = next((item[k] for k in ('bbox_2d', 'box_2d', 'bbox', 'box') if k in item), None)
            label = index.get(str(item.get('label', '')).lower().strip())
            if label is None or not isinstance(box, list) or len(box) != 4:
                continue
            try:
                a, b, c, d = map(float, box)
            except (TypeError, ValueError):
                continue
            x1, y1, x2, y2 = (b, a, d, c) if self.box_format == 'norm1000_yx' else (a, b, c, d)
            sx, sy = size[0] / reference[0], size[1] / reference[1]
            found.append(Detection(label, (x1 * sx, y1 * sy, x2 * sx, y2 * sy)))
        return found


def _object(**properties) -> dict:
    return {
        'type': 'object',
        'properties': properties,
        'required': list(properties),
        'additionalProperties': False,
    }


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


def parse_json(text: str) -> Any:
    """Read the JSON in a reply, ignoring reasoning, code fences and remarks around it."""
    text = re.sub(r'<think>.*?</think>', '', text or '', flags=re.DOTALL).strip()
    fenced = re.search(r'```(?:json)?\s*(.*?)```', text, flags=re.DOTALL)
    candidates = [fenced.group(1), text] if fenced else [text]
    decoder = json.JSONDecoder()
    for candidate in candidates:
        for start in (m.start() for m in re.finditer(r'[\[{]', candidate)):
            try:
                return decoder.raw_decode(candidate[start:])[0]
            except ValueError:
                # Keep looking only when the reply starts with prose; an inner fragment is not the answer.
                if not candidate[:start].strip():
                    break
    raise ModelError(f'The model did not reply with JSON: {text[:300] or "(empty reply)"}')


def to_base64(image: Image.Image) -> tuple[str, str]:
    """(media type, base64 data)"""
    buffer = io.BytesIO()
    image.save(buffer, 'JPEG', quality=92)
    return 'image/jpeg', base64.b64encode(buffer.getvalue()).decode()
