"""Reads a Label Studio labeling config and works out what an AI model should produce for it.

Beyond the standard tags, three optional attributes steer the models:

    ai_prompt     on a control: instructions for it. On a Label or Choice: how to describe it to the
                  model. For detectors, separate synonyms with commas ("car, truck, van").
    ai_threshold  on a control or Label: minimum confidence, overriding the model's own.
    ai="off"      on a control: never pre-fill it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from defusedxml import ElementTree

SPATIAL = {'RectangleLabels', 'PolygonLabels', 'BrushLabels'}
SMART_INPUT = SPATIAL | {'KeyPointLabels', 'EllipseLabels'}
SEMANTIC = {'Choices', 'TextArea', 'Rating', 'Number', 'Taxonomy'}
OBJECTS = {'Image', 'Text'}


class ConfigError(ValueError):
    """The labeling config cannot be served; the message says what to change."""


@dataclass
class Label:
    value: str  # what is written to the annotation (the alias, when there is one)
    prompt: str  # what the model is told
    threshold: float | None = None

    @property
    def synonyms(self) -> list[str]:
        return [part.strip() for part in self.prompt.split(',') if part.strip()] or [self.value]


@dataclass
class Control:
    tag: str
    name: str
    to_name: str
    object_tag: str
    data_key: str
    attrs: dict[str, str]
    labels: list[Label] = field(default_factory=list)
    paths: list[list[str]] = field(default_factory=list)

    @property
    def prompt(self) -> str:
        return self.attrs.get('ai_prompt', '')

    @property
    def threshold(self) -> float | None:
        return _number(self.attrs.get('ai_threshold'))

    @property
    def multiple(self) -> bool:
        return self.attrs.get('choice', 'single').startswith('multiple')

    @property
    def in_scope(self) -> bool:
        """False for controls a whole-task prediction cannot fill in."""
        per_region = self.attrs.get('perRegion', '').lower() == 'true'
        return self.attrs.get('ai', '').lower() != 'off' and not per_region

    def labels_for(self, data: dict) -> list[Label]:
        """Labels of the control, including those a task provides through value="$field"."""
        dynamic = self.attrs.get('value', '')
        if self.labels or not dynamic.startswith('$'):
            return self.labels
        found = []
        for item in lookup(data, dynamic[1:]) or []:
            if isinstance(item, dict):
                value = str(item.get('alias') or item.get('value', ''))
                found.append(Label(value, str(item.get('value', value))))
            else:
                found.append(Label(str(item), str(item)))
        return found


@dataclass
class LabelConfig:
    controls: list[Control]
    context: str  # text of the Header tags, often the question the annotators see

    @property
    def spatial(self) -> list[Control]:
        return [c for c in self.controls if c.in_scope and c.tag in SPATIAL and c.object_tag == 'Image']

    @property
    def semantic(self) -> list[Control]:
        return [c for c in self.controls if c.in_scope and (c.tag in SEMANTIC or is_text_spans(c))]


def is_text_spans(control: Control) -> bool:
    return control.tag == 'Labels' and control.object_tag == 'Text'


def lookup(data: dict, path: str):
    """Value of a task field; `path` may be nested, as in "$meta.image"."""
    if path in data:
        return data[path]
    current = data
    for part in path.split('.'):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _number(raw: str | None) -> float | None:
    try:
        return float(raw) if raw not in (None, '') else None
    except ValueError:
        raise ConfigError(f'ai_threshold must be a number, got "{raw}"') from None


def _taxonomy_paths(element, prefix=()) -> list[list[str]]:
    paths = []
    for child in element.findall('Choice'):
        path = [*prefix, child.get('alias') or child.get('value', '')]
        paths.append(path)
        paths.extend(_taxonomy_paths(child, path))
    return paths


def parse(xml: str) -> LabelConfig:
    try:
        root = ElementTree.fromstring(xml.strip())
    except ElementTree.ParseError as exc:
        raise ConfigError(f'The labeling config is not valid XML: {exc}') from None

    elements = list(root.iter())
    objects = {e.get('name'): e for e in elements if e.get('name') and e.get('value') and not e.get('toName')}
    controls = []
    for element in elements:
        to_name = (element.get('toName') or '').split(',')[0]
        target = objects.get(to_name)
        if not element.get('name') or target is None:
            continue
        labels = [
            Label(
                value=item.get('alias') or item.get('value', ''),
                prompt=item.get('ai_prompt') or item.get('value', ''),
                threshold=_number(item.get('ai_threshold')),
            )
            for item in element.iter()
            if item.tag in ('Label', 'Choice') and item.get('value')
        ]
        controls.append(
            Control(
                tag=element.tag,
                name=element.get('name'),
                to_name=to_name,
                object_tag=target.tag,
                data_key=target.get('value').lstrip('$'),
                attrs=dict(element.attrib),
                labels=labels,
                paths=_taxonomy_paths(element) if element.tag == 'Taxonomy' else [],
            )
        )
    headers = [e.get('value', '') for e in elements if e.tag == 'Header']
    return LabelConfig(controls, ' '.join(h for h in headers if h and not h.startswith('$')))
