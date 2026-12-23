"""Downloads the images that tasks point to, whether public, uploaded or in connected cloud storage."""

from __future__ import annotations

import base64
import io
import os
import threading
import time
from collections import OrderedDict
from urllib.parse import urljoin, urlsplit

import httpx
from PIL import Image, ImageOps

MAX_BYTES = int(os.getenv('AI_MAX_IMAGE_MB', '100')) * 1024 * 1024
CLOUD_SCHEMES = ('s3', 's3s', 'gs', 'azure-blob', 'azure-spi', 'redis')


class MediaError(RuntimeError):
    """An image could not be read; the message says why."""


class LabelStudioClient:
    """Resolves task data to images, authenticating only against Label Studio itself."""

    def __init__(self):
        self.url = os.getenv('LABEL_STUDIO_URL', 'http://localhost:8080').rstrip('/')
        self.token = os.getenv('LABEL_STUDIO_API_KEY', '')
        # Task data can hold the address users browse to, which may not be reachable from a container.
        public = os.getenv('LABEL_STUDIO_PUBLIC_URL', '').rstrip('/')
        self._own = {_origin(u) for u in (self.url, public) if u}
        self._http = httpx.Client(follow_redirects=True, timeout=60)
        self._access: tuple[str, float] = ('', 0.0)
        self._cache: OrderedDict[str, Image.Image] = OrderedDict()
        self._lock = threading.Lock()

    def _auth(self) -> dict[str, str]:
        if not self.token:
            return {}
        if self.token.count('.') != 2:
            return {'Authorization': f'Token {self.token}'}
        # A personal access token is exchanged for a short-lived one.
        access, expires = self._access
        if time.monotonic() > expires:
            response = self._http.post(f'{self.url}/api/token/refresh', json={'refresh': self.token})
            response.raise_for_status()
            access = response.json()['access']
            self._access = (access, time.monotonic() + 180)
        return {'Authorization': f'Bearer {access}'}

    def _target(self, uri: str, task_id) -> tuple[str, bool]:
        """Address to download, and whether it is Label Studio's own."""
        parts = urlsplit(uri)
        if parts.scheme in CLOUD_SCHEMES:
            if task_id is None:
                raise MediaError(f'Cloud storage link without a task to resolve it: {uri}')
            encoded = base64.urlsafe_b64encode(uri.encode()).decode()
            return f'{self.url}/tasks/{task_id}/resolve/?fileuri={encoded}', True
        if not parts.scheme and uri.startswith('/'):
            return urljoin(self.url + '/', uri.lstrip('/')), True
        if parts.scheme in ('http', 'https'):
            if _origin(uri) in self._own:
                return self.url + parts.path + (f'?{parts.query}' if parts.query else ''), True
            return uri, False
        raise MediaError(f'Unsupported image location: {uri[:200]}')

    def _download(self, uri: str, task_id) -> bytes:
        if uri.startswith('data:'):
            return base64.b64decode(uri.partition(',')[2])
        url, own = self._target(uri, task_id)
        try:
            with self._http.stream('GET', url, headers=self._auth() if own else {}) as response:
                response.raise_for_status()
                content = bytearray()
                for chunk in response.iter_bytes():
                    content += chunk
                    if len(content) > MAX_BYTES:
                        raise MediaError(f'Image is larger than AI_MAX_IMAGE_MB: {uri[:200]}')
                return bytes(content)
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            hint = ' Check LABEL_STUDIO_API_KEY.' if own and status in (401, 403, 404) else ''
            raise MediaError(f'HTTP {status} for image {uri[:200]}.{hint}') from None
        except httpx.HTTPError as exc:
            raise MediaError(f'Cannot download image {uri[:200]}: {exc}') from None

    def image(self, uri: str, task_id=None) -> Image.Image:
        key = f'{task_id}|{uri}'
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        try:
            image = Image.open(io.BytesIO(self._download(uri, task_id)))
            # Browsers apply the EXIF rotation, so region coordinates refer to the rotated image.
            image = ImageOps.exif_transpose(image).convert('RGB')
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise MediaError(f'Not a readable image: {uri[:200]} ({exc})') from None
        with self._lock:
            self._cache[key] = image
            while len(self._cache) > 8:
                self._cache.popitem(last=False)
        return image


def _origin(url: str) -> tuple[str, str]:
    parts = urlsplit(url)
    return parts.scheme, parts.netloc.lower()
