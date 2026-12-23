#!/usr/bin/env python3
"""Set up and run Label Studio with AI models. Needs only Python 3.9+; see README.md, or run with --help."""

import argparse
import base64
import concurrent.futures
import csv
import getpass
import hashlib
import html
import json
import mimetypes
import os
import platform
import secrets
import shutil
import signal
import string
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from xml.sax.saxutils import quoteattr

ROOT = Path(__file__).resolve().parent
ENV_FILE = ROOT / '.env'
LABEL_STUDIO_VERSION = '1.23.2'
IMAGE_TYPES = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif'}
API_KEYS = {
    'ANTHROPIC_API_KEY': 'Anthropic (Claude)',
    'OPENAI_API_KEY': 'OpenAI',
    'GEMINI_API_KEY': 'Google Gemini',
    'OPENROUTER_API_KEY': 'OpenRouter',
    'HF_TOKEN': 'Hugging Face (only for gated models such as SAM 3)',
}
COLORS = ['#e6194b', '#3cb44b', '#4363d8', '#f58231', '#911eb4', '#008080', '#9a6324', '#808000', '#f032e6', '#000075']
DEMO_IMAGES = ['000000039769', '000000000139', '000000000785', '000000037777']


class Failure(Exception):
    """An expected problem; its message is shown without a traceback."""


# ---------------------------------------------------------------------------------------------- .env


def read_env():
    if not ENV_FILE.exists():
        return {}
    pairs = (line.split('=', 1) for line in ENV_FILE.read_text(encoding='utf-8').splitlines() if '=' in line)
    return {k.strip(): v.strip().strip('"\'') for k, v in pairs if not k.lstrip().startswith('#')}


def write_env(changes):
    """Set values in .env, keeping its comments and everything else."""
    source = ENV_FILE if ENV_FILE.exists() else ROOT / '.env.example'
    lines, pending = source.read_text(encoding='utf-8').splitlines(), dict(changes)
    for i, line in enumerate(lines):
        name = line.split('=', 1)[0].strip()
        if '=' in line and name in pending:
            lines[i] = f'{name}={pending.pop(name)}'
    lines += [f'{k}={v}' for k, v in pending.items()]
    ENV_FILE.touch(mode=0o600)
    ENV_FILE.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def load_env():
    env = read_env()
    if not env.get('LABEL_STUDIO_API_KEY'):
        raise Failure('Not set up yet. Run: python lsai.py setup')
    return env


# --------------------------------------------------------------------------------------------- HTTP


class Api:
    def __init__(self, url, headers=None):
        self.url = url.rstrip('/')
        self.headers = headers or {}

    def call(self, method, path, body=None, timeout=60, raw=None, content_type='application/json'):
        data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
        headers = dict(self.headers)
        if data is not None:
            headers['Content-Type'] = content_type
        request = urllib.request.Request(self.url + path, data, headers, method=method)
        # These servers are local, so a proxy configured for the internet must not get in between.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({} if is_local(self.url) else None))
        try:
            with opener.open(request, timeout=timeout) as response:
                content = response.read()
        except urllib.error.HTTPError as exc:
            raise Failure(f'{method} {self.url}{path}: HTTP {exc.code}. {explain(exc.read())}') from None
        except (urllib.error.URLError, OSError) as exc:
            raise Failure(f'Cannot reach {self.url} ({getattr(exc, "reason", exc)}). Is it running?') from None
        try:
            return json.loads(content) if content else {}
        except ValueError:
            return {'text': content.decode(errors='replace')}


def is_local(url):
    return urllib.parse.urlsplit(url).hostname in ('localhost', '127.0.0.1', '::1')


def explain(content):
    try:
        data = json.loads(content)
    except ValueError:
        return content.decode(errors='replace')[:300]
    if isinstance(data, dict):
        extra = data.get('validation_errors')
        return f'{data.get("detail", data)}{" " + json.dumps(extra) if extra else ""}'[:1500]
    return str(data)[:1500]


def backend_api(env):
    url = env.get('AI_BACKEND_URL') or f'http://localhost:{env.get("AI_BACKEND_PORT") or 9090}'
    headers = {}
    if env.get('AI_BACKEND_PASSWORD'):
        pair = f'{env.get("AI_BACKEND_USER", "")}:{env["AI_BACKEND_PASSWORD"]}'
        headers['Authorization'] = 'Basic ' + base64.b64encode(pair.encode()).decode()
    return Api(url, headers)


def studio_url(env):
    return env.get('LABEL_STUDIO_URL') or f'http://localhost:{env.get("LABEL_STUDIO_PORT") or 8080}'


def studio_api(env):
    api, token = Api(studio_url(env)), env['LABEL_STUDIO_API_KEY']
    if token.count('.') == 2:  # personal access token
        token = api.call('POST', '/api/token/refresh', {'refresh': token})['access']
        api.headers['Authorization'] = f'Bearer {token}'
    else:
        api.headers['Authorization'] = f'Token {token}'
    return api


def backend_url_for_studio(env):
    """Address at which Label Studio, not this script, reaches the backend."""
    if env.get('AI_BACKEND_URL'):
        return env['AI_BACKEND_URL'].rstrip('/')
    if env.get('AI_MODE') == 'docker' and not env.get('LABEL_STUDIO_URL'):
        return 'http://ai-backend:9090'
    return f'http://localhost:{env.get("AI_BACKEND_PORT") or 9090}'


# -------------------------------------------------------------------------------------------- setup


def succeeds(*command):
    try:
        return (
            subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30).returncode == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


def ask(question, options, default):
    """Let the user pick from (value, description) pairs."""
    print(f'\n{question}')
    for number, (value, text) in enumerate(options, 1):
        print(f'  {number}) {text}{"  [default]" if value == default else ""}')
    while True:
        answer = input('> ').strip()
        if not answer:
            return default
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1][0]
        print(f'Type a number from 1 to {len(options)}, or press Enter for the default.')


def cmd_setup(args):
    current = read_env()
    interactive = sys.stdin.isatty() and not args.yes
    docker = succeeds('docker', 'compose', 'version') and succeeds('docker', 'info')
    nvidia = succeeds('nvidia-smi')
    apple = platform.system() == 'Darwin' and platform.machine() == 'arm64'
    print(f'Docker: {"running" if docker else "not running or not installed"}')
    gpu_name = 'NVIDIA' if nvidia else 'Apple' if apple else 'none found'
    print(f'GPU:    {gpu_name}')

    kept = current if ENV_FILE.exists() else {}
    mode = args.mode or kept.get('AI_MODE') or ('native' if apple or not docker else 'docker')
    install = args.install or kept.get('AI_INSTALL') or 'local'
    if interactive:
        if not args.mode:
            options = [
                ('docker', 'Docker: everything in containers'),
                ('native', 'Native: Python environments, no Docker. Needed to use the GPU of a Mac'),
            ]
            mode = ask('How should it run?', options, mode)
        if not args.install:
            options = [
                ('cloud', 'Cloud: APIs, Ollama and other model servers only. Small download'),
                ('local', 'Local: also zero-shot detectors and SAM from Hugging Face. Several GB'),
                ('full', 'Full: also Ultralytics YOLOE and YOLO-World (AGPL-3.0 license)'),
            ]
            install = ask('Which models do you want to run?', options, install)
    if mode == 'docker' and not docker:
        print('\nWarning: Docker is not running. Start or install it before "up", or choose --mode native.')

    changes = {'AI_MODE': mode, 'AI_INSTALL': install}
    if args.gpu is not None:
        changes['AI_GPU'] = str(int(args.gpu))
    elif not kept.get('AI_GPU'):
        changes['AI_GPU'] = str(int(nvidia and install != 'cloud'))
    if args.ollama is not None:
        if args.ollama and mode == 'native':
            raise Failure(
                '--ollama runs Ollama in Docker. In native mode, install it from https://ollama.com/download'
            )
        changes['AI_OLLAMA'] = str(int(args.ollama))
    ollama = changes.get('AI_OLLAMA', kept.get('AI_OLLAMA')) == '1'
    if ollama:
        changes['OLLAMA_BASE_URL'] = 'http://ollama:11434/v1'
    elif kept.get('OLLAMA_BASE_URL') == 'http://ollama:11434/v1':
        changes['OLLAMA_BASE_URL'] = ''

    letters = string.ascii_letters + string.digits
    for name, make in {
        'LABEL_STUDIO_PASSWORD': lambda: ''.join(secrets.choice(letters) for _ in range(16)),
        'LABEL_STUDIO_API_KEY': lambda: secrets.token_hex(20),
    }.items():
        if not kept.get(name):
            changes[name] = make()
    if interactive:
        print('\nAPI keys for cloud models. Typing is hidden. Press Enter to skip one; you can edit .env later.')
        for name, title in API_KEYS.items():
            state = ' (already set, Enter keeps it)' if current.get(name) else ''
            if value := getpass.getpass(f'  {title}{state}: ').strip():
                changes[name] = value
    write_env(changes)
    print(f'\nSaved {ENV_FILE}\nNext: python lsai.py up')


# --------------------------------------------------------------------------------------- run: Docker


def compose(env, *arguments, check=True):
    files = ['-f', str(ROOT / 'compose.yml')]
    if env.get('AI_GPU') == '1':
        files += ['-f', str(ROOT / 'compose.gpu.yml')]
    profile = ['--profile', 'ollama'] if env.get('AI_OLLAMA') == '1' else []
    command = ['docker', 'compose', '--project-directory', str(ROOT), *files, *profile, *arguments]
    try:
        result = subprocess.run(command)
    except OSError:
        raise Failure('Docker is not installed. Install it, or run: python lsai.py setup --mode native') from None
    if check and result.returncode:
        raise Failure('Docker reported an error, shown above. "python lsai.py doctor" may help.')
    return result.returncode


def wait_for(name, api, path, seconds, alive=lambda: True):
    print(f'Waiting for {name} ', end='', flush=True)
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and alive():
        try:
            api.call('GET', path, timeout=5)
            print('ready')
            return
        except Failure:
            print('.', end='', flush=True)
            time.sleep(2)
    print()
    raise Failure(f'{name} did not start. Look at its log: python lsai.py logs')


def announce(env):
    print(f'\nLabel Studio: {studio_url(env)}')
    if not env.get('LABEL_STUDIO_URL'):
        print(f'  user      {env.get("LABEL_STUDIO_USERNAME")}\n  password  {env.get("LABEL_STUDIO_PASSWORD")}')
    print(f'AI backend:   {backend_api(env).url}')
    print(
        '\nNext: python lsai.py models      which models are ready\n      python lsai.py demo        a project to try them on'
    )


def cmd_up(args):
    env = load_env()
    if env.get('AI_MODE') == 'native':
        return up_native(env)
    external = bool(env.get('LABEL_STUDIO_URL'))
    services = ['ai-backend', *(['ollama'] if env.get('AI_OLLAMA') == '1' else [])] if external else []
    print('Building and starting. The first time downloads several GB and can take a while.')
    compose(env, 'up', '-d', '--build', *services)
    wait_for('the AI backend', backend_api(env), '/health', 120)
    if not external:
        wait_for('Label Studio', Api(studio_url(env)), '/health', 300)
    if env.get('AI_OLLAMA') == '1':
        compose(env, 'exec', '-T', 'ollama', 'ollama', 'pull', env.get('OLLAMA_MODEL') or 'qwen3-vl:4b')
    announce(env)


def cmd_down(args):
    env = load_env()
    if env.get('AI_MODE') == 'native':
        raise Failure('In native mode, press Ctrl+C where "up" is running.')
    compose(env, 'down')
    print('Stopped. Projects and downloaded models are kept.')


def cmd_logs(args):
    env = load_env()
    if env.get('AI_MODE') == 'native':
        for path in sorted((ROOT / 'data' / 'logs').glob('*.log')):
            print(f'==> {path}\n{tail(path, 60)}\n')
        return
    compose(env, 'logs', '--tail', '100', *(['-f'] if args.follow else []), *args.service, check=False)


# --------------------------------------------------------------------------------------- run: native


def tail(path, lines):
    return '\n'.join(path.read_text(encoding='utf-8', errors='replace').splitlines()[-lines:])


def environment_python(folder):
    return folder / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def prepare_environment(name, requirements, fingerprint):
    """Create or update a virtual environment; does nothing when it is up to date."""
    folder = ROOT / f'.venv-{name}'
    python, stamp = environment_python(folder), folder / 'installed.txt'
    if stamp.exists() and stamp.read_text() == fingerprint:
        return python
    print(f'Installing {name}. This can take a while the first time.')
    uv = shutil.which('uv')
    if not python.exists():
        if uv:
            # --no-config: the settings of the repository around this folder are not meant for these environments.
            command = [uv, '--no-config', 'venv', '--python', '3.12', str(folder)]
        elif sys.version_info >= (3, 10):
            command = [sys.executable, '-m', 'venv', str(folder)]
        else:
            raise Failure('Native mode needs Python 3.10 or newer, or uv (https://docs.astral.sh/uv/).')
        if subprocess.run(command).returncode:
            raise Failure(f'Could not create {folder}; see above.')
    installer = (
        [uv, '--no-config', 'pip', 'install', '--python', str(python)] if uv else [str(python), '-m', 'pip', 'install']
    )
    for group in requirements:
        if subprocess.run([*installer, *group]).returncode:
            raise Failure(f'Installing {name} failed; see above.')
    stamp.write_text(fingerprint)
    return python


def up_native(env):
    data, external = ROOT / 'data', bool(env.get('LABEL_STUDIO_URL'))
    (data / 'logs').mkdir(parents=True, exist_ok=True)
    install = env.get('AI_INSTALL') or 'local'
    files = [ROOT / 'backend' / f'requirements-{n}.txt' for n in ('cloud', 'local', 'full')]
    groups = [['-r', str(ROOT / 'backend' / f'requirements-{install}.txt')]]
    plugin_file = ROOT / 'plugins' / 'requirements.txt'
    if plugin_file.exists():
        files.append(plugin_file)
        groups.append(['-r', str(plugin_file)])
    contents = b''.join(f.read_bytes() for f in files)
    fingerprint = f'{install} {hashlib.sha256(contents).hexdigest()}'
    backend = prepare_environment('backend', groups, fingerprint)

    bind, port = env.get('BIND_ADDRESS') or '127.0.0.1', env.get('AI_BACKEND_PORT') or '9090'
    common = {**os.environ, **{k: v for k, v in env.items() if v or k.endswith('SENTRY_DSN')}, 'PYTHONUNBUFFERED': '1'}
    jobs = {
        'ai-backend': (
            [str(backend), '-m', 'uvicorn', '--factory', 'ls_ai.server:build', '--host', bind, '--port', port],
            {
                'PYTHONPATH': os.pathsep.join([str(ROOT / 'backend'), str(ROOT / 'plugins')]),
                'AI_MODELS_FILE': str(ROOT / 'models.yaml'),
                'AI_WEIGHTS_DIR': str(data / 'weights'),
                'YOLO_AUTOINSTALL': 'false',
                'LABEL_STUDIO_URL': studio_url(env),
                'PYTORCH_ENABLE_MPS_FALLBACK': '1',
            },
        )
    }
    if not external:
        package = f'label-studio=={LABEL_STUDIO_VERSION}'
        constraints = ROOT / 'backend' / 'constraints-label-studio.txt'
        fingerprint = f'{package} {hashlib.sha256(constraints.read_bytes()).hexdigest()}'
        studio = prepare_environment('label-studio', [[package, '-c', str(constraints)]], fingerprint)
        timeout = env.get('AI_TIMEOUT') or '900'
        jobs['label-studio'] = (
            [str(studio), '-m', 'label_studio.server', 'start', '--no-browser', '--internal-host', bind]
            + ['--port', env.get('LABEL_STUDIO_PORT') or '8080', '--enable-legacy-api-token'],
            {
                'LABEL_STUDIO_BASE_DATA_DIR': str(data / 'label-studio'),
                'LABEL_STUDIO_USER_TOKEN': env['LABEL_STUDIO_API_KEY'],
                'LABEL_STUDIO_ENABLE_LEGACY_API_TOKEN': 'true',
                'LABEL_STUDIO_ML_BLOCK_LOCAL_IP': 'false',
                'LABEL_STUDIO_ML_CONNECTION_TIMEOUT': '10',
                'LABEL_STUDIO_ML_TIMEOUT_HEALTH': '10',
                'LABEL_STUDIO_ML_TIMEOUT_SETUP': '30',
                'LABEL_STUDIO_ML_TIMEOUT_PREDICT': timeout,
                'LABEL_STUDIO_ML_TIMEOUT_DEFAULT': timeout,
            },
        )
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    running = {}
    try:
        for name, (command, extra) in jobs.items():
            with open(data / 'logs' / f'{name}.log', 'w', encoding='utf-8') as log:
                running[name] = subprocess.Popen(
                    command, env={**common, **extra}, stdout=log, stderr=log, stdin=subprocess.DEVNULL, cwd=data
                )
        targets = {'ai-backend': backend_api(env), 'label-studio': Api(studio_url(env))}
        for name, process in running.items():
            wait_for(name, targets[name], '/health', 300, lambda p=process: p.poll() is None)
        announce(env)
        print('\nPress Ctrl+C to stop. Use another terminal for other commands.')
        while all(p.poll() is None for p in running.values()):
            time.sleep(1)
        stopped = next(n for n, p in running.items() if p.poll() is not None)
        raise Failure(f'{stopped} stopped:\n{tail(data / "logs" / f"{stopped}.log", 20)}')
    except KeyboardInterrupt:
        print('\nStopping.')
    finally:
        for process in running.values():
            if process.poll() is None:
                process.terminate()
        for process in running.values():
            try:
                process.wait(20)
            except subprocess.TimeoutExpired:
                process.kill()


# --------------------------------------------------------------------------------- models and doctor


def cmd_models(args):
    for model in backend_api(load_env()).call('GET', '/models')['models']:
        uses = {'detect': 'boxes', 'segment': 'click-to-segment', 'generate': 'classes, captions, text'}
        print(f'{"ready    " if not model["problem"] else "not ready"} {model["name"]:<16} {model["model"]}')
        print(f'          {model["description"]} [{", ".join(uses[c] for c in model["capabilities"])}]')
        if model['problem']:
            print(f'          -> {model["problem"]}')


def cmd_doctor(args):
    env, failed = read_env(), []

    def check(title, action, advice):
        try:
            detail = action()
            print(f'ok    {title}{": " + detail if isinstance(detail, str) else ""}')
        except Failure as exc:
            failed.append(title)
            print(f'FAIL  {title}: {exc}\n      -> {advice}')

    def require(condition, message):
        if not condition:
            raise Failure(message)

    check('Setup', lambda: require(env.get('LABEL_STUDIO_API_KEY'), 'no usable .env'), 'python lsai.py setup')
    if failed:
        return 1
    docker = env.get('AI_MODE') == 'docker'
    if docker:
        check('Docker', lambda: require(succeeds('docker', 'info'), 'not running'), 'start Docker')
    check('AI backend', lambda: backend_api(env).call('GET', '/health') and None, 'python lsai.py up, then logs')
    check('Label Studio', lambda: Api(studio_url(env)).call('GET', '/health') and None, 'python lsai.py up, then logs')
    if 'Label Studio' not in failed:
        check(
            'Label Studio API key',
            lambda: studio_api(env).call('GET', '/api/current-user/whoami')['email'],
            'the key in .env does not match. Copy yours from Account & Settings into LABEL_STUDIO_API_KEY',
        )
    if docker and not failed and not env.get('LABEL_STUDIO_URL'):
        command = ['docker', 'compose', '--project-directory', str(ROOT), '-f', str(ROOT / 'compose.yml')]
        # Any reply will do, so that a backend with a password passes too.
        command += ['exec', '-T', 'label-studio', 'curl', '-s', '-m', '5', 'http://ai-backend:9090/health']
        check(
            'Label Studio can reach the backend',
            lambda: require(succeeds(*command), 'no connection between the containers'),
            'python lsai.py down, then up',
        )
    try:
        models = backend_api(env).call('GET', '/models')['models']
        ready = [m['name'] for m in models if not m['problem']]
        print(f'      Models ready: {", ".join(ready) or "none"} ({len(models) - len(ready)} not configured)')
    except Failure:
        pass
    print('\nEverything works.' if not failed else f'\n{len(failed)} problem(s) found.')
    return 1 if failed else 0


# ----------------------------------------------------------------------------------- labeling configs


def split_labels(text):
    labels = [part.strip() for part in (text or '').split(',') if part.strip()]
    return list(dict.fromkeys(labels))


def build_config(kind, labels, question='', smart=False):
    """Labeling config for a kind of project. `smart` adds the tools for click-to-segment."""
    if kind in ('boxes', 'polygons', 'masks', 'classes', 'entities') and not labels:
        raise Failure(f'--labels is required for {kind}, for example: --labels "cat,dog"')

    def tag(name, items, item='Label', extra=''):
        rows = ''.join(
            f'    <{item} value={quoteattr(label)}'
            + (f' background="{COLORS[i % len(COLORS)]}"' if item == 'Label' else '')
            + '/>\n'
            for i, label in enumerate(items)
        )
        return f'  <{name} toName="{target}"{extra}>\n{rows}  </{name.split()[0]}>\n'

    target = 'text' if kind == 'entities' else 'image'
    body = '  <Text name="text" value="$text"/>\n' if kind == 'entities' else ''
    if kind != 'entities':
        body = '  <Image name="image" value="$image" zoom="true"/>\n'
    prompt = f' ai_prompt={quoteattr(question)}' if question else ''
    shapes = {'boxes': 'RectangleLabels', 'polygons': 'PolygonLabels', 'masks': 'BrushLabels'}
    if kind in shapes:
        # Without its own smart variants, the first press of M selects the click tool.
        tools = ' smart="false"' if smart else ''
        body += tag(f'{shapes[kind]} name="label"', labels, extra=tools + prompt)
        if smart:
            # Only the input for the smart tool: the backend returns the shape in the control above.
            # Not smartOnly="true": Label Studio then leaves the tool out altogether. And no smart box next to it:
            # after a label is picked, M always goes to the first smart tool.
            how = 'AI: turn on Auto-Annotation below, pick a label here, press M, click the object'
            body += f'  <Header size="5" value="{how}"/>\n'
            body += tag('KeyPointLabels name="click"', labels, extra=' smart="true" ai="off"')
    elif kind == 'classes':
        body += tag('Choices name="class"', labels, 'Choice', f' choice="single" showInLine="true"{prompt}')
    elif kind == 'entities':
        body = tag('Labels name="label"', labels, extra=prompt) + body
    else:
        rows = ' rows="4" editable="true" maxSubmissions="1"'
        body += f'  <TextArea name="caption" toName="image"{rows}{prompt}/>\n'
    return f'<View>\n{body}</View>'


KINDS = ('boxes', 'polygons', 'masks', 'classes', 'caption', 'entities')


# ------------------------------------------------------------------------------------- test on images


def cmd_test(args):
    env = load_env()
    path = Path(args.image)
    if not path.is_file():
        raise Failure(f'No such file: {path}')
    labels = split_labels(args.labels)
    kind = args.type or ('boxes' if labels else 'caption')
    media = mimetypes.guess_type(path.name)[0] or 'image/jpeg'
    uri = f'data:{media};base64,{base64.b64encode(path.read_bytes()).decode()}'
    body = {
        'tasks': [{'id': 1, 'data': {'image': uri}}],
        'label_config': build_config(kind, labels, args.ask or ''),
    }
    print(f'Running {args.model}. The first run of a local model also downloads its weights.')
    started = time.monotonic()
    answer = backend_api(env).call('POST', f'/m/{args.model}/predict', body, timeout=1800)
    regions = answer['results'][0]['result']
    print(f'{len(regions)} result(s) in {time.monotonic() - started:.1f} s')
    for region in regions:
        value = region['value']
        name = next((v for k, v in value.items() if k == region['type'] or k in ('choices', 'text')), '')
        name = ', '.join(name) if isinstance(name, list) else name
        where = ''
        if 'width' in value:
            where = '  x={x:.1f}% y={y:.1f}% w={width:.1f}% h={height:.1f}%'.format(**value)
        score = f'  {region["score"]:.2f}' if 'score' in region else ''
        print(f'  {name}{score}{where}')
    if kind in ('boxes', 'polygons') and regions:
        out = Path(args.out)
        out.write_text(preview(uri, regions), encoding='utf-8')
        print(f'Open {out.resolve()} to see them drawn on the image.')


def preview(uri, regions):
    """HTML page showing regions over the image."""
    width, height = regions[0]['original_width'], regions[0]['original_height']
    names = list(dict.fromkeys(r['value'][r['type']][0] for r in regions))
    size, shapes = max(width, height) / 45, []
    for region in regions:
        value, label = region['value'], region['value'][region['type']][0]
        color = COLORS[names.index(label) % len(COLORS)]
        points = value.get('points') or [
            [value['x'], value['y']],
            [value['x'] + value['width'], value['y']],
            [value['x'] + value['width'], value['y'] + value['height']],
            [value['x'], value['y'] + value['height']],
        ]
        points = [(x * width / 100, y * height / 100) for x, y in points]
        outline = ' '.join(f'{x:.1f},{y:.1f}' for x, y in points)
        top = min(points, key=lambda p: (p[1], p[0]))
        text = html.escape(label + (f' {region["score"]:.2f}' if 'score' in region else ''))
        shapes.append(
            f'<polygon points="{outline}" fill="{color}" fill-opacity=".15" stroke="{color}" stroke-width="{size / 8}"/>'
            f'<text x="{top[0]:.1f}" y="{max(top[1], size):.1f}" font-size="{size:.1f}" font-family="sans-serif" '
            f'fill="#fff" stroke="{color}" stroke-width="{size / 5:.1f}" paint-order="stroke">{text}</text>'
        )
    return (
        '<!doctype html><meta charset="utf-8"><title>AI test result</title><body style="margin:0">'
        f'<svg viewBox="0 0 {width} {height}" style="width:100%;max-height:100vh">'
        f'<image href="{uri}" width="{width}" height="{height}"/>{"".join(shapes)}</svg>'
    )


# ------------------------------------------------------------------------------------------ projects


def find_files(paths):
    files = []
    for path in map(Path, paths):
        if path.is_dir():
            files += sorted(p for p in path.rglob('*') if p.suffix.lower() in IMAGE_TYPES)
        elif path.is_file():
            files.append(path)
        else:
            raise Failure(f'No such file or folder: {path}')
    if not files:
        raise Failure('No images found. Give text as a file, not as a folder: --data notes.txt')
    return files


def upload(api, project, files):
    """Import images as uploads; .json, .csv and .txt files as tasks."""
    texts = [f for f in files if f.suffix.lower() == '.txt']
    if texts:
        tasks = [{'text': line} for f in texts for line in f.read_text(encoding='utf-8').splitlines() if line.strip()]
        api.call('POST', f'/api/projects/{project}/import', tasks, timeout=600)
    tables = [f for f in files if f.suffix.lower() in ('.csv', '.json')]
    for path in tables:
        with open(path, encoding='utf-8-sig', newline='') as stream:
            tasks = list(csv.DictReader(stream)) if path.suffix.lower() == '.csv' else json.load(stream)
        api.call('POST', f'/api/projects/{project}/import', tasks, timeout=600)
    images = [f for f in files if f not in texts and f not in tables]
    for start in range(0, len(images), 20):
        batch, boundary, body = images[start : start + 20], uuid.uuid4().hex, bytearray()
        for i, path in enumerate(batch):
            name = path.name.replace('"', '_')
            media = mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
            body += f'--{boundary}\r\nContent-Disposition: form-data; name="file{i}"; filename="{name}"\r\n'.encode()
            body += f'Content-Type: {media}\r\n\r\n'.encode() + path.read_bytes() + b'\r\n'
        body += f'--{boundary}--\r\n'.encode()
        kind = f'multipart/form-data; boundary={boundary}'
        api.call('POST', f'/api/projects/{project}/import', raw=bytes(body), content_type=kind, timeout=600)
        print(f'  uploaded {min(start + 20, len(images))} of {len(images)}')


def connect(env, api, project, model, interactive, auto):
    details = api.call('GET', f'/api/projects/{project}')
    # Ask the backend directly first: Label Studio does not pass on the reason of a failure.
    backend_api(env).call('POST', f'/m/{model}/setup', {'schema': details['label_config']}, timeout=60)
    url = f'{backend_url_for_studio(env)}/m/{model}'
    body = {
        'project': project,
        'title': f'{model} (interactive)' if interactive else model,
        'url': url,
        'is_interactive': interactive,
        'timeout': float(env.get('AI_TIMEOUT') or 900),
    }
    if env.get('AI_BACKEND_PASSWORD'):
        body['auth_method'] = 'BASIC_AUTH'
        body['basic_auth_user'] = env.get('AI_BACKEND_USER', '')
        body['basic_auth_pass'] = env['AI_BACKEND_PASSWORD']
    existing = api.call('GET', f'/api/ml?project={project}')
    if any(b['url'] == url and b['is_interactive'] == interactive for b in existing):
        print(f'{model} is already connected to project {project}')
    else:
        if interactive and (other := next((b for b in existing if b['is_interactive']), None)):
            raise Failure(f'Label Studio uses one interactive model per project. Remove "{other["title"]}" first.')
        try:
            api.call('POST', '/api/ml', body, timeout=120)
        except Failure:
            # Label Studio saves the connection and then registers a training webhook, which it always
            # refuses for local addresses. This backend needs no webhook, so only the connection counts.
            saved = api.call('GET', f'/api/ml?project={project}')
            if not any(b['url'] == url and b['is_interactive'] == interactive for b in saved):
                raise
        print(f'Connected {body["title"]} to project {project}')
    if auto:
        api.call('PATCH', f'/api/projects/{project}', {'evaluate_predictions_automatically': True})
        print('Tasks without predictions will get them when opened')


def is_interactive(env, model):
    """Click-to-segment models only work interactively."""
    known = {m['name']: m for m in backend_api(env).call('GET', '/models')['models']}
    if model not in known:
        raise Failure(f'No model "{model}" in models.yaml. Known: {", ".join(known)}')
    return known[model]['capabilities'] == ['segment']


def cmd_connect(args):
    env = load_env()
    interactive = args.interactive or is_interactive(env, args.model)
    connect(env, studio_api(env), args.project, args.model, interactive, args.auto)


def cmd_new(args):
    env = load_env()
    api = studio_api(env)
    smart = [m for m in args.model if is_interactive(env, m)]
    if len(smart) > 1:
        raise Failure('Label Studio uses one interactive model per project')
    if args.config:
        config = Path(args.config).read_text(encoding='utf-8')
    else:
        config = build_config(args.type, split_labels(args.labels), args.ask or '', bool(smart))
    files = find_files(args.data) if args.data else []
    project = api.call('POST', '/api/projects', {'title': args.title, 'label_config': config})['id']
    print(f'Created project {project}: {args.title}')
    if files:
        upload(api, project, files)
    for model in args.model:
        connect(env, api, project, model, model in smart, False)
    if args.predict:
        for model in args.model:
            if model not in smart:
                predict(env, api, project, model, None, args.workers)
    print(f'\nOpen {studio_url(env)}/projects/{project}/data')


def cmd_demo(args):
    folder = ROOT / 'data' / 'demo'
    folder.mkdir(parents=True, exist_ok=True)
    for name in DEMO_IMAGES:
        target = folder / f'{name}.jpg'
        if not target.exists():
            url = f'https://s3.amazonaws.com/images.cocodataset.org/val2017/{name}.jpg'
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    target.write_bytes(response.read())
            except OSError as exc:
                raise Failure(f'Cannot download the sample images: {exc}') from None
    env = load_env()
    ready = {m['name'] for m in backend_api(env).call('GET', '/models')['models'] if not m['problem']}
    models = (
        [args.model] if args.model else [m for m in ('grounding-dino', 'claude', 'gemini', 'openai') if m in ready][:1]
    )
    if not models:
        raise Failure('No model is ready. See: python lsai.py models')
    if 'sam2' in ready and 'sam2' not in models:
        models.append('sam2')
    args.title, args.type, args.config, args.ask = 'AI demo', 'boxes', None, None
    args.labels, args.data = 'cat,person,remote control,chair,tv', [str(folder)]
    args.model, args.predict, args.workers = models, True, 2
    cmd_new(args)


def all_tasks(api, project):
    page = 1
    while True:
        query = f'/api/tasks?project={project}&page={page}&page_size=100&fields=all'
        answer = api.call('GET', query, timeout=300)
        yield from answer['tasks']
        if not answer['tasks'] or page * 100 >= answer['total']:
            return
        page += 1


def predict(env, api, project, model, limit, workers):
    backend = backend_api(env)
    config = api.call('GET', f'/api/projects/{project}')['label_config']
    version = backend.call('POST', f'/m/{model}/setup', {'schema': config}, timeout=60)['model_version']
    todo = []
    for task in all_tasks(api, project):
        if version not in {p.get('model_version') for p in task.get('predictions', []) if isinstance(p, dict)}:
            todo.append({'id': task['id'], 'data': task['data']})
    todo = todo[:limit] if limit else todo
    print(f'{len(todo)} task(s) need predictions from {version}')

    def run(task):
        body = {'tasks': [task], 'label_config': config}
        result = backend.call('POST', f'/m/{model}/predict', body, timeout=1800)['results'][0]
        api.call('POST', '/api/predictions/', {'task': task['id'], **result})
        return len(result['result'])

    done, failures = 0, []
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(run, task): task['id'] for task in todo}
        for job in concurrent.futures.as_completed(jobs):
            try:
                count = job.result()
                done += 1
                print(f'  task {jobs[job]}: {count} result(s)  [{done + len(failures)}/{len(todo)}]')
            except Failure as exc:
                failures.append(exc)
                print(f'  task {jobs[job]}: failed. {exc}')
                if len(failures) >= 5 and not done:
                    for other in jobs:
                        other.cancel()
                    raise Failure('Stopped: the first tasks all failed, for the reason above') from None
    if failures:
        raise Failure(f'{done} done, {len(failures)} failed. Run the same command again to retry those.')


def cmd_predict(args):
    env = load_env()
    if is_interactive(env, args.model):
        raise Failure(f'{args.model} works from clicks, not on whole projects. Pick a detector or a VLM.')
    predict(env, studio_api(env), args.project, args.model, args.limit, args.workers)


# --------------------------------------------------------------------------------------- command line


def main():
    parser = argparse.ArgumentParser(description='Label Studio with AI models')
    commands = parser.add_subparsers(dest='command', required=True, metavar='command')

    def command(name, function, text):
        sub = commands.add_parser(name, help=text, description=text)
        sub.set_defaults(function=function)
        return sub

    sub = command('setup', cmd_setup, 'Choose how to run it and enter API keys; safe to repeat')
    sub.add_argument('--mode', choices=['docker', 'native'])
    sub.add_argument('--install', choices=['cloud', 'local', 'full'])
    sub.add_argument('--gpu', action=argparse.BooleanOptionalAction, help='use an NVIDIA GPU (default: detect)')
    sub.add_argument('--ollama', action=argparse.BooleanOptionalAction, help='also run Ollama in Docker')
    sub.add_argument('--yes', action='store_true', help='ask nothing, use the defaults')
    command('up', cmd_up, 'Install or update, then start')
    command('down', cmd_down, 'Stop, keeping all data')
    sub = command('logs', cmd_logs, 'Show the logs')
    sub.add_argument('service', nargs='*', metavar='service', help='label-studio, ai-backend or ollama')
    sub.add_argument('-f', '--follow', action='store_true')
    command('doctor', cmd_doctor, 'Find out what is wrong')
    command('models', cmd_models, 'List the models and what each still needs')

    sub = command('test', cmd_test, 'Try a model on an image, without a project')
    sub.add_argument('model')
    sub.add_argument('image')
    sub.add_argument('--labels', help='what to find, for example "cat,remote control"')
    sub.add_argument('--type', choices=[k for k in KINDS if k != 'entities'], help='default: boxes, or caption')
    sub.add_argument('--ask', help='question or instructions for a vision-language model')
    sub.add_argument('--out', default='ai-test.html', help='where to write the preview (default: %(default)s)')

    sub = command('demo', cmd_demo, 'Create a sample project with predictions')
    sub.add_argument('--model')

    sub = command('new', cmd_new, 'Create a project, import data and connect models')
    sub.add_argument('title')
    sub.add_argument('--type', choices=KINDS, default='boxes')
    sub.add_argument('--labels', help='for example "car,person,traffic light"')
    sub.add_argument('--ask', help='instructions for the model')
    sub.add_argument('--config', help='your own labeling config (XML file) instead of --type and --labels')
    sub.add_argument('--data', nargs='+', help='image folders or files; or .txt, .csv, .json files')
    sub.add_argument('--model', action='append', default=[], help='model to connect; repeat for several')
    sub.add_argument('--predict', action='store_true', help='pre-label everything now')
    sub.add_argument('--workers', type=int, default=2)

    sub = command('connect', cmd_connect, 'Connect a model to an existing project')
    sub.add_argument('project', type=int)
    sub.add_argument('model')
    sub.add_argument('--interactive', action='store_true', help='use it from the smart tools')
    sub.add_argument('--auto', action='store_true', help='predict when a task without predictions is opened')

    sub = command('predict', cmd_predict, 'Pre-label a project; tasks already done are skipped')
    sub.add_argument('project', type=int)
    sub.add_argument('model')
    sub.add_argument('--limit', type=int, help='only this many tasks')
    sub.add_argument('--workers', type=int, default=2, help='tasks at a time (default: 2)')

    args = parser.parse_args()
    try:
        return args.function(args) or 0
    except Failure as exc:
        print(f'\nError: {exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    sys.exit(main())
