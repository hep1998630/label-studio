"""Backend tests with stand-in models: no weights, keys or network needed."""

import base64
import io
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from ls_ai import registry as registry_module
from ls_ai.engine import Engine
from ls_ai.labelconfig import parse
from ls_ai.media import LabelStudioClient, MediaError
from ls_ai.providers.base import Model, ModelError
from ls_ai.providers.claude import resized_size
from ls_ai.providers.hf_detector import match_phrase
from ls_ai.providers.openai_compat import OpenAICompatible
from ls_ai.providers.vlm import VisionLanguageModel, parse_json
from ls_ai.registry import Registry, expand
from ls_ai.results import Detection, encode_rle, mask_polygon, suppress_duplicates
from ls_ai.server import create_app
from PIL import Image

BOXES = """<View><Image name="img" value="$image"/>
<RectangleLabels name="box" toName="img"><Label value="Car" ai_prompt="car, truck"/>
<Label value="Person" alias="P" ai_threshold="0.9"/></RectangleLabels></View>"""


def picture(width=200, height=100, orientation=None):
    image, buffer = Image.new('RGB', (width, height), 'blue'), io.BytesIO()
    image.paste((255, 0, 0), (20, 10, 60, 50))
    exif = Image.Exif()
    if orientation:
        exif[0x0112] = orientation
    image.save(buffer, 'JPEG', quality=95, exif=exif)
    return 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()


class FakeDetector(Model):
    capabilities = frozenset({'detect'})
    found: list = []

    def detect(self, image, prompts, threshold, hint):
        self.asked = SimpleNamespace(size=image.size, prompts=prompts, threshold=threshold, hint=hint)
        return [Detection(*d) for d in self.found]


class FakeSegmenter(Model):
    capabilities = frozenset({'segment'})

    def segment(self, image, boxes=None, points=None):
        self.asked = SimpleNamespace(boxes=boxes, points=points)
        masks = []
        for box in boxes or [(points[0][0] - 5, points[0][1] - 5, points[0][0] + 5, points[0][1] + 5)]:
            mask = np.zeros((image.height, image.width), dtype=bool)
            x1, y1, x2, y2 = (int(v) for v in box)
            mask[y1:y2, x1:x2] = True
            masks.append((mask, 0.8))
        return masks


class FakeVLM(VisionLanguageModel):
    reply = '{}'

    def request(self, prompt, image, schema):
        self.asked = SimpleNamespace(prompt=prompt, size=image and image.size, schema=schema)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """(engine, HTTP client) with three stand-in models."""
    classes = {'det': FakeDetector, 'seg': FakeSegmenter, 'vlm': FakeVLM}
    monkeypatch.setattr(registry_module, 'resolve', lambda spec: classes[spec['provider']])
    path = tmp_path / 'models.yaml'
    path.write_text(
        'segmenter: seg\nmodels:\n  det: {provider: det, model: a, threshold: 0.3}\n'
        '  seg: {provider: seg, model: b}\n  vlm: {provider: vlm, model: c, box_format: norm1000_yx}\n'
    )
    engine = Engine(Registry(path))
    return engine, TestClient(create_app(engine))


def predict(client, model, config, *tasks, context=None):
    tasks = [{'id': i, 'data': data} for i, data in enumerate(tasks, 1)]
    body = {'tasks': tasks, 'label_config': config, 'params': {'context': context}}
    return client.post(f'/m/{model}/predict', json=body)


def test_detection_applies_synonyms_aliases_thresholds_and_duplicates(setup):
    engine, client = setup
    model = engine.registry.get('det')
    model.found = [
        (0, (20, 10, 60, 50), 0.8),  # car
        (1, (21, 10, 60, 50), 0.7),  # the same object, called a truck
        (2, (100, 10, 140, 60), 0.85),  # a person, below the 0.9 set on that label
        (2, (150, -20, 250, 60), 0.95),  # a person, partly outside the image
    ]
    result = predict(client, 'det', BOXES, {'image': picture()}).json()['results'][0]['result']
    assert model.asked.prompts == ['car', 'truck', 'Person']
    assert model.asked.threshold == 0.3
    assert [r['value']['rectanglelabels'] for r in result] == [['P'], ['Car']]
    person, car = (r['value'] for r in result)
    assert (car['x'], car['y'], car['width'], car['height']) == (10, 10, 20, 40)
    assert (person['x'], person['y'], person['width'], person['height']) == (75, 0, 25, 60)
    assert result[0]['original_width'] == 200 and result[0]['score'] == 0.95


def test_exif_rotation_matches_what_browsers_show(setup):
    engine, client = setup
    model = engine.registry.get('det')
    model.found = []
    assert predict(client, 'det', BOXES, {'image': picture(orientation=6)}).status_code == 200
    assert model.asked.size == (100, 200)


@pytest.mark.parametrize('tag', ['PolygonLabels', 'BrushLabels'])
def test_boxes_become_outlines(setup, tag):
    engine, client = setup
    engine.registry.get('det').found = [(0, (20, 10, 60, 50), 0.8)]
    result = predict(client, 'det', BOXES.replace('RectangleLabels', tag), {'image': picture()}).json()
    (region,) = result['results'][0]['result']
    assert region['type'] == tag.lower()
    if tag == 'PolygonLabels':
        pytest.importorskip('cv2')
        assert sorted(region['value']['points'])[0] == [10, 10]
    else:
        assert region['value']['format'] == 'rle'


def test_smart_click_and_smart_box(setup):
    engine, client = setup
    config = """<View><Image name="img" value="$image"/>
    <BrushLabels name="mask" toName="img"><Label value="Car"/></BrushLabels>
    <KeyPointLabels name="click" toName="img" smart="true" ai="off"><Label value="Car"/></KeyPointLabels>
    <RectangleLabels name="area" toName="img" smart="true" ai="off"><Label value="Car"/></RectangleLabels></View>"""
    click = {'type': 'keypointlabels', 'from_name': 'click', 'value': {'x': 50, 'y': 50, 'keypointlabels': ['Car']}}
    box = {
        'type': 'rectanglelabels',
        'from_name': 'area',
        'value': {'x': 10, 'y': 10, 'width': 20, 'height': 40, 'rectanglelabels': ['Car']},
    }
    # Asked without a click, as Label Studio does when a task is opened: nothing to store.
    assert predict(client, 'seg', config, {'image': picture()}).json()['results'] == [[]]

    segmenter = engine.registry.get('seg')
    reply = predict(client, 'seg', config, {'image': picture()}, context={'result': [click]}).json()
    assert segmenter.asked.points == [(100, 50, True)]
    (region,) = reply['results'][0]['result']
    assert (region['from_name'], region['value']['brushlabels']) == ('mask', ['Car'])

    predict(client, 'seg', config, {'image': picture()}, context={'result': [box]})
    assert segmenter.asked.boxes == [(20, 10, 60, 50)]

    # A detector searches inside the drawn box, and its answer is moved back to the whole image.
    config = BOXES.replace('name="box"', 'name="box" smart="true"')
    detector = engine.registry.get('det')
    detector.found = [(0, (5, 5, 15, 15), 0.8)]
    box['from_name'] = 'box'
    reply = predict(client, 'det', config, {'image': picture()}, context={'result': [box]}).json()
    assert detector.asked.size == (40, 40)
    value = reply['results'][0]['result'][0]['value']
    assert (value['x'], value['y'], value['width'], value['height']) == (12.5, 15, 5, 10)


def test_vlm_boxes_in_gemini_order(setup):
    engine, client = setup
    engine.registry.get('vlm').reply = (
        'Sure!\n```json\n{"objects": [{"label": "CAR", "box_2d": [100, 200, 500, 400]}, {"label": "dog", '
        '"box_2d": [1, 2, 3, 4]}]}\n```'
    )
    (region,) = predict(client, 'vlm', BOXES, {'image': picture()}).json()['results'][0]['result']
    value = region['value']
    assert (value['x'], value['y'], value['width'], value['height']) == (20, 10, 20, 40)
    assert 'score' not in region


def test_vlm_keeps_complete_boxes_of_a_truncated_reply():
    model = FakeVLM('x', 'x', {'box_format': 'pixel'})
    reply = '{"objects": [{"label": "car", "bbox_2d": [1, 2, 30, 40]}, {"label": "car", "bbox_2d": [5'
    (det,) = model.read_boxes(reply, ['car'], (200, 200), (100, 100))
    assert det.box == (2, 4, 60, 80)


def test_vlm_fills_in_every_other_control(setup):
    engine, client = setup
    config = """<View><Header value="Is it safe?"/><Image name="img" value="$image"/>
    <Choices name="kind" toName="img"><Choice value="Indoor" alias="in"/><Choice value="Outdoor" alias="out"/></Choices>
    <Choices name="tags" toName="img" choice="multiple"><Choice value="a"/><Choice value="b"/></Choices>
    <TextArea name="note" toName="img" ai_prompt="Name the color."/>
    <TextArea name="skipped" toName="img" perRegion="true"/>
    <Rating name="stars" toName="img" maxRating="4"/><Number name="n" toName="img" max="10"/>
    <Taxonomy name="tax" toName="img"><Choice value="Animal"><Choice value="Cat"/></Choice></Taxonomy></View>"""
    model = engine.registry.get('vlm')
    model.reply = json.dumps(
        {'kind': 'IN', 'tags': ['b', 'zzz'], 'note': 'blue', 'stars': 9, 'n': 3.5, 'tax': ['Animal > Cat', 'Plant']}
    )
    result = predict(client, 'vlm', config, {'image': picture()}).json()['results'][0]['result']
    assert {r['from_name']: r['value'] for r in result} == {
        'kind': {'choices': ['in']},
        'tags': {'choices': ['b']},
        'note': {'text': ['blue']},
        'stars': {'rating': 4},
        'n': {'number': 3.5},
        'tax': {'taxonomy': [['Animal', 'Cat']]},
    }
    assert 'Is it safe?' in model.asked.prompt and 'Name the color.' in model.asked.prompt
    assert 'skipped' not in model.asked.schema['properties']


def test_text_entities_get_exact_offsets(setup):
    engine, client = setup
    config = (
        """<View><Labels name="ner" toName="t"><Label value="PER"/></Labels><Text name="t" value="$text"/></View>"""
    )
    engine.registry.get('vlm').reply = json.dumps(
        {'ner': [{'text': 'Ann', 'label': 'PER'}, {'text': 'Ann', 'label': 'PER'}, {'text': 'Bob', 'label': 'PER'}]}
    )
    result = predict(client, 'vlm', config, {'text': 'Ann met Ann.'}).json()['results'][0]['result']
    assert [(r['value']['start'], r['value']['end']) for r in result] == [(0, 3), (8, 11)]


def test_one_bad_task_does_not_spoil_the_batch(setup):
    engine, client = setup
    engine.registry.get('det').found = []
    reply = predict(client, 'det', BOXES, {'image': picture()}, {'image': 'data:image/png;base64,AAAA'}).json()
    assert reply['results'][0]['result'] == [] and reply['results'][1] == []
    assert [e['task'] for e in reply['errors']] == [2]
    engine.registry.get('vlm').reply = ModelError('no credit left')
    failed = predict(client, 'vlm', BOXES, {'image': picture()})
    assert failed.status_code == 502 and failed.json()['detail'] == 'no credit left'


def test_setup_explains_an_unsuitable_config(setup):
    _, client = setup
    text = '<View><Text name="t" value="$text"/><Choices name="c" toName="t"><Choice value="a"/></Choices></View>'
    reply = client.post('/m/det/setup', json={'schema': text})
    assert reply.status_code == 400 and 'RectangleLabels' in reply.json()['detail']
    assert client.post('/m/vlm/setup', json={'schema': text}).status_code == 200
    assert client.get('/m/nope/health').status_code == 404
    first = client.post('/m/det/setup', json={'schema': BOXES}).json()['model_version']
    second = client.post('/m/det/setup', json={'schema': BOXES.replace('truck', 'van')}).json()['model_version']
    assert first != second


def test_models_file_is_reloaded_and_unused_models_are_unloaded(setup, monkeypatch):
    engine, _ = setup
    registry = engine.registry
    model = registry.get('det')
    with model.session():
        pass
    registry.max_loaded = 1
    registry.get('seg')
    assert not model._loaded
    registry.path.write_text('models:\n  det: {provider: det, model: a, threshold: 0.7}\n')
    os.utime(registry.path, ns=(1, 1))
    assert registry.names() == ['det'] and registry.get('det').options == {'threshold': 0.7}


def test_backend_password(setup, monkeypatch):
    engine, _ = setup
    monkeypatch.setenv('AI_BACKEND_USER', 'u')
    monkeypatch.setenv('AI_BACKEND_PASSWORD', 'p')
    client = TestClient(create_app(engine))
    assert client.get('/models').status_code == 401
    assert client.get('/models', auth=('u', 'p')).status_code == 200


def test_token_is_only_sent_to_label_studio(monkeypatch):
    monkeypatch.setenv('LABEL_STUDIO_URL', 'http://label-studio:8080')
    monkeypatch.setenv('LABEL_STUDIO_PUBLIC_URL', 'http://localhost:8080')
    client = LabelStudioClient()
    assert client._target('/data/upload/1/a.jpg', 1) == ('http://label-studio:8080/data/upload/1/a.jpg', True)
    assert client._target('http://localhost:8080/data/a.jpg?x=1', 1) == (
        'http://label-studio:8080/data/a.jpg?x=1',
        True,
    )
    assert client._target('http://label-studio:8080.evil.com/a.jpg', 1)[1] is False
    assert client._target('http://label-studio:8080@evil.com/a.jpg', 1)[1] is False
    assert client._target('s3://bucket/a.jpg', 7)[0].startswith('http://label-studio:8080/tasks/7/resolve/?fileuri=')
    with pytest.raises(MediaError):
        client._target('file:///etc/passwd', 1)


def decode_rle(rle):
    """Reference decoder, written from the format description (github.com/thi-ng/umbrella, rle-pack)."""
    bits = ''.join(f'{byte:08b}' for byte in rle)
    position = 0

    def read(count):
        nonlocal position
        position += count
        return int(bits[position - count : position], 2)

    total, word = read(32), read(5) + 1
    sizes, values = [read(4) + 1 for _ in range(4)], []
    while len(values) < total:
        repeated, length = read(1), read(sizes[read(2)]) + 1
        values += [read(word)] * length if repeated else [read(word) for _ in range(length)]
    return np.array(values)


@pytest.mark.parametrize('seed', range(3))
def test_rle_round_trip(seed):
    mask = np.random.default_rng(seed).random((37, 53)) > 0.8
    mask[10:20] = True
    decoded = decode_rle(encode_rle(mask)).reshape(37, 53, 4)
    assert ((decoded == 255) == mask[..., None]).all()
    big = np.zeros((300, 300), dtype=bool)
    assert not decode_rle(encode_rle(big)).any() and len(decode_rle(encode_rle(big))) == 300 * 300 * 4


def test_polygon_of_largest_part():
    pytest.importorskip('cv2')
    mask = np.zeros((50, 50), dtype=bool)
    mask[5:30, 5:30] = mask[40:42, 40:42] = True
    assert sorted(mask_polygon(mask)) == [[5, 5], [5, 29], [29, 5], [29, 29]]
    assert mask_polygon(np.zeros((5, 5), dtype=bool)) is None


def test_match_phrase():
    prompts = ['person', 'traffic light', 'red car', 'car']
    assert match_phrase('traffic', prompts) == 1
    assert match_phrase('red car', prompts) == 2
    assert match_phrase('car', prompts) == 3
    assert match_phrase('persons', prompts) == 0
    assert match_phrase('', prompts) is None and match_phrase('zebra', prompts) is None


@pytest.mark.parametrize(
    'text, expected',
    [
        ('{"a": 1}', {'a': 1}),
        ('<think>{"a": 0}</think>[1, 2]', [1, 2]),
        ('Here [as asked]: {"a": {"b": 2}} done', {'a': {'b': 2}}),
    ],
)
def test_parse_json(text, expected):
    assert parse_json(text) == expected


def test_parse_json_rejects_prose():
    with pytest.raises(ModelError):
        parse_json('I cannot do that')


def test_expand(monkeypatch):
    monkeypatch.setenv('SET', 'x')
    monkeypatch.setenv('EMPTY', '')
    assert expand({'a': ['${SET}', '${EMPTY:-y}', '${UNSET_VAR}']}) == {'a': ['x', 'y', '']}


def test_claude_image_size_follows_the_documented_examples():
    assert resized_size(1920, 1080, 1568, 1568) == (1456, 819)
    assert resized_size(1075, 1520, 1568, 1568) == (924, 1307)
    assert resized_size(800, 600, 2576, 4784) == (800, 600)


def test_openai_falls_back_when_structured_output_is_unsupported():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            unsupported = 'response_format' in calls[-1]
            message = {'role': 'assistant', 'content': '{"a": 1}'}
            reply = {'id': '1', 'object': 'chat.completion', 'created': 1, 'model': 'm'}
            reply['choices'] = [{'index': 0, 'finish_reason': 'stop', 'message': message}]
            body = json.dumps({'error': {'message': 'unsupported'}} if unsupported else reply).encode()
            self.send_response(400 if unsupported else 200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = HTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    options = {'base_url': f'http://127.0.0.1:{server.server_port}/v1', 'params': {'temperature': 0}}
    try:
        with OpenAICompatible('x', 'm', options).session() as model:
            assert model.generate('hi', Image.new('RGB', (4000, 10)), {}) == {'a': 1}
            assert model.generate('hi', None, {}) == {'a': 1}
    finally:
        server.shutdown()
    assert ['response_format' in c for c in calls] == [True, False, False]
    assert calls[0]['temperature'] == 0
    image = calls[0]['messages'][0]['content'][0]['image_url']['url']
    assert Image.open(io.BytesIO(base64.b64decode(image.split(',')[1]))).size == (1536, 4)


def test_suppression_keeps_other_labels():
    a, b, c = (Detection(label, (0, 0, 10, 10), s) for label, s in ((0, 0.9), (0, 0.8), (1, 0.7)))
    assert suppress_duplicates([b, c, a], lambda d: d.label, 0.5) == [a, c]


def test_shipped_models_file_is_valid(monkeypatch):
    from conftest import ROOT

    registry = Registry(ROOT / 'models.yaml')
    for name in registry.names():
        assert registry.get(name).capabilities


def test_example_plugin():
    from example_plugin import RedObjects

    image = Image.new('RGB', (50, 50), 'blue')
    image.paste((255, 0, 0), (10, 20, 30, 40))
    with RedObjects('red', '', {}).session() as model:
        assert model.detect(image, ['red'], None, '')[0].box == (10, 20, 30, 40)


def test_dynamic_labels():
    xml = '<View><Image name="i" value="$image"/><RectangleLabels name="r" toName="i" value="$options"/></View>'
    control = parse(xml).spatial[0]
    assert [x.value for x in control.labels_for({'options': ['a', {'value': 'b'}]})] == ['a', 'b']
