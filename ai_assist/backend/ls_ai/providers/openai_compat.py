"""Any server that speaks the OpenAI chat completions API: OpenAI, Gemini, Azure, OpenRouter, Groq, Together,
Mistral, and local ones such as Ollama, vLLM, LM Studio and llama.cpp."""

from __future__ import annotations

import os
import socket
from urllib.parse import urlsplit

from .base import ModelError, missing_package
from .vlm import VisionLanguageModel, to_base64


def unreachable(url: str) -> str | None:
    """Whether a server of your own is up; hosted ones are only contacted when used."""
    parts = urlsplit(url)
    try:
        socket.create_connection((parts.hostname, parts.port or (443 if parts.scheme == 'https' else 80)), 1).close()
    except OSError:
        return f'Nothing answers at {url}. Start that server, or correct its address.'
    return None


class OpenAICompatible(VisionLanguageModel):
    def problem(self):
        if missing := missing_package('openai'):
            return missing
        key = self.options.get('api_key_env')
        if key and not os.getenv(key):
            return f'{key} is not set. Add it to ai_assist/.env, then run "python lsai.py up" again.'
        if 'base_url' not in self.options:
            return None
        url = self.options['base_url']
        if not url:
            return 'Its address (base_url) is not set. See models.yaml.'
        return None if key else unreachable(url)

    def load(self):
        from openai import OpenAI

        key = self.options.get('api_key_env')
        self.client = OpenAI(
            api_key=os.environ[key] if key else 'not-needed',
            base_url=self.options.get('base_url') or None,
            timeout=float(self.options.get('timeout', 300)),
            max_retries=3,
        )
        self.structured = self.options.get('structured', 'json_schema')

    def request(self, prompt, image, schema):
        import openai

        content = [{'type': 'text', 'text': prompt}]
        if image is not None:
            media_type, data = to_base64(image)
            content.insert(0, {'type': 'image_url', 'image_url': {'url': f'data:{media_type};base64,{data}'}})
        arguments = {'model': self.model, 'messages': [{'role': 'user', 'content': content}]}
        if params := self.options.get('params'):
            arguments['extra_body'] = params

        try:
            try:
                response = self.client.chat.completions.create(**arguments, **self._format(schema))
            except (openai.BadRequestError, openai.UnprocessableEntityError):
                if self.structured == 'none':
                    raise
                # Not every server supports structured output. The prompt asks for JSON anyway.
                response = self.client.chat.completions.create(**arguments)
                self.structured = 'none'
        except openai.AuthenticationError:
            raise ModelError(f'{self.name}: the API key was rejected') from None
        except openai.NotFoundError as exc:
            raise ModelError(f'{self.name}: model "{self.model}" not found ({exc.message})') from None
        except openai.APITimeoutError:
            raise ModelError(f'{self.name}: no reply in time; raise "timeout" in models.yaml') from None
        except openai.APIConnectionError:
            raise ModelError(f'{self.name}: cannot reach {self.client.base_url}. Is the server running?') from None
        except openai.APIStatusError as exc:
            raise ModelError(f'{self.name}: {exc.message}') from None
        if not response.choices:
            raise ModelError(f'{self.name}: empty response')
        message = response.choices[0].message
        if getattr(message, 'refusal', None):
            raise ModelError(f'{self.name} refused: {message.refusal}')
        return message.content or ''

    def _format(self, schema: dict) -> dict:
        if self.structured == 'none':
            return {}
        if self.structured == 'json_object':
            return {'response_format': {'type': 'json_object'}}
        return {
            'response_format': {
                'type': 'json_schema',
                'json_schema': {'name': 'annotation', 'strict': True, 'schema': schema},
            }
        }
