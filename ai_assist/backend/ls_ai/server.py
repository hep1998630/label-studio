"""HTTP server that speaks the Label Studio ML backend protocol.

Every model in models.yaml is a backend of its own at /m/<name>, so one service offers them all.
"""

from __future__ import annotations

import base64
import logging
import os
import secrets
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from .engine import Engine
from .labelconfig import ConfigError
from .media import MediaError
from .providers.base import Model, ModelError
from .registry import Registry

logging.basicConfig(level=os.getenv('AI_LOG_LEVEL', 'INFO'), format='%(asctime)s %(levelname)s %(message)s')
logging.getLogger('httpx').setLevel(logging.WARNING)
logger = logging.getLogger('ls_ai')
EXPECTED = (ConfigError, ModelError, MediaError)


def create_app(engine: Engine) -> FastAPI:
    app = FastAPI(title='Label Studio AI backend')
    registry = engine.registry
    user, password = os.getenv('AI_BACKEND_USER', ''), os.getenv('AI_BACKEND_PASSWORD', '')
    credentials = base64.b64encode(f'{user}:{password}'.encode()).decode() if password else ''

    @app.middleware('http')
    async def authenticate(request: Request, call_next):
        given = request.headers.get('authorization', '')
        if credentials and not secrets.compare_digest(given.encode(), f'Basic {credentials}'.encode()):
            return JSONResponse({'detail': 'Wrong user or password'}, 401, {'WWW-Authenticate': 'Basic'})
        return await call_next(request)

    @app.exception_handler(ConfigError)
    @app.exception_handler(ModelError)
    @app.exception_handler(MediaError)
    async def explain(request: Request, exc: Exception):
        logger.error('%s: %s', request.url.path, exc)
        return JSONResponse({'detail': str(exc)}, 400 if isinstance(exc, ConfigError) else 502)

    def find(name: str) -> Model:
        try:
            return registry.get(name)
        except KeyError:
            raise HTTPException(404, f'No model "{name}" in models.yaml') from None

    @app.get('/health')
    def health():
        return {'status': 'UP'}

    @app.get('/')
    @app.get('/models')
    def models():
        listing = []
        for name in registry.names():
            spec = registry.spec(name)
            entry = {'name': name, 'url': f'/m/{name}', 'provider': spec['provider'], 'model': spec.get('model', '')}
            try:
                model = registry.get(name)
                entry |= {'problem': model.problem(), 'capabilities': sorted(model.capabilities)}
            except ModelError as exc:
                entry |= {'problem': str(exc), 'capabilities': []}
            listing.append(entry | {'description': spec.get('description', '')})
        return {'models': listing}

    @app.get('/m/{name}')
    @app.get('/m/{name}/health')
    def model_health(name: str):
        if name not in registry.names():
            raise HTTPException(404, f'No model "{name}" in models.yaml')
        return {'status': 'UP', 'model_class': name}

    @app.post('/m/{name}/setup')
    def setup(name: str, body: dict):
        model = find(name)
        if problem := model.problem():
            raise ModelError(problem)
        schema = body.get('schema') or ''
        engine.check(model, schema)
        return {'model_version': engine.version(model, schema)}

    @app.post('/m/{name}/validate')
    def validate(name: str, body: dict):
        engine.check(find(name), body.get('config') or '')
        return {'status': 'ok'}

    @app.get('/m/{name}/versions')
    def versions(name: str):
        return {'versions': [find(name).name]}

    @app.post('/m/{name}/predict')
    def predict(name: str, body: dict):
        model = find(name)
        tasks, xml = body.get('tasks') or [], body.get('label_config') or ''
        context = (body.get('params') or {}).get('context') or {}
        if context.get('result'):
            return {'results': [engine.interactive(model, tasks[0], xml, context)]}

        engine.check(model, xml)
        errors = []

        def run(task: dict):
            try:
                return engine.predict(model, task, xml)
            except Exception as exc:
                if not isinstance(exc, EXPECTED):
                    logger.exception('Task %s', task.get('id'))
                else:
                    logger.error('%s, task %s: %s', name, task.get('id'), exc)
                errors.append({'task': task.get('id'), 'error': str(exc) or type(exc).__name__})
                # An empty list stores no prediction, so the task can be retried. Its neighbours are not affected.
                return []

        workers = int(model.options.get('concurrency', 4)) if model.remote else 1
        with ThreadPoolExecutor(max(workers, 1)) as pool:
            results = list(pool.map(run, tasks))
        if tasks and len(errors) == len(tasks):
            return JSONResponse({'detail': errors[0]['error'], 'errors': errors}, 502)
        return {'results': results, 'errors': errors}

    # Label Studio also announces events. These models do not train, so there is nothing to do.
    @app.post('/m/{name}/webhook')
    @app.post('/m/{name}/train')
    @app.post('/m/{name}/delete')
    @app.post('/m/{name}/duplicate_model')
    def ignore(name: str):
        return {}

    return app


def build() -> FastAPI:
    """Entry point: uvicorn --factory ls_ai.server:build"""
    return create_app(Engine(Registry(os.getenv('AI_MODELS_FILE', 'models.yaml'))))
