"""Tests of the command line tool that need no running services."""

import lsai
import pytest
from ls_ai.labelconfig import parse


@pytest.fixture
def env_file(tmp_path, monkeypatch):
    (tmp_path / '.env.example').write_text((lsai.ROOT / '.env.example').read_text())
    monkeypatch.setattr(lsai, 'ROOT', tmp_path)
    monkeypatch.setattr(lsai, 'ENV_FILE', tmp_path / '.env')
    return tmp_path / '.env'


def run_setup(monkeypatch, *arguments):
    monkeypatch.setattr('sys.argv', ['lsai.py', 'setup', '--yes', *arguments])
    assert lsai.main() == 0


def test_setup_keeps_what_is_there(env_file, monkeypatch):
    run_setup(monkeypatch, '--mode', 'docker', '--install', 'cloud', '--ollama')
    first = lsai.read_env()
    assert len(first['LABEL_STUDIO_PASSWORD']) == 16 and first['AI_INSTALL'] == 'cloud'
    assert first['OLLAMA_BASE_URL'] == 'http://ollama:11434/v1'
    lsai.write_env({'OPENAI_API_KEY': 'sk-1=2'})
    run_setup(monkeypatch, '--no-ollama')
    second = lsai.read_env()
    assert second == {**first, 'OPENAI_API_KEY': 'sk-1=2', 'AI_OLLAMA': '0', 'OLLAMA_BASE_URL': ''}
    assert '# ---- API keys' in env_file.read_text()


@pytest.mark.parametrize('kind', lsai.KINDS)
def test_generated_configs_are_understood_by_the_backend(kind):
    labels = [] if kind == 'caption' else ['a "b" & <c>', 'd']
    config = parse(lsai.build_config(kind, labels, 'Look & see', smart=True))
    usable = config.spatial + config.semantic
    assert len(usable) == 1 and usable[0].prompt == 'Look & see'
    assert [x.value for x in usable[0].labels] == labels


def test_backend_address_depends_on_who_asks():
    assert lsai.backend_url_for_studio({'AI_MODE': 'docker'}) == 'http://ai-backend:9090'
    assert lsai.backend_url_for_studio({'AI_MODE': 'native', 'AI_BACKEND_PORT': '9191'}) == 'http://localhost:9191'
    remote = {'AI_MODE': 'docker', 'AI_BACKEND_URL': 'http://gpu:9090/'}
    assert lsai.backend_url_for_studio(remote) == 'http://gpu:9090'


class FakeStudio:
    """Answers like Label Studio, which can save a connection and still report an error."""

    def __init__(self, saves):
        self.saves, self.backends = saves, []

    def call(self, method, path, body=None, **_):
        if method == 'POST' and path == '/api/ml':
            if self.saves:
                self.backends.append(body)
            raise lsai.Failure('HTTP 403. URL resolves to a reserved network address')
        return self.backends if path.startswith('/api/ml') else {'label_config': '<View/>'}


@pytest.mark.parametrize('saves', [True, False])
def test_connect_trusts_what_was_saved(monkeypatch, capsys, saves):
    studio = FakeStudio(saves)
    monkeypatch.setattr(lsai, 'backend_api', lambda env: studio)
    if saves:
        lsai.connect({'AI_MODE': 'native'}, studio, 1, 'claude', False, False)
        assert 'Connected claude' in capsys.readouterr().out
    else:
        with pytest.raises(lsai.Failure, match='403'):
            lsai.connect({'AI_MODE': 'native'}, studio, 1, 'claude', False, False)


@pytest.mark.parametrize('kind', ['boxes', 'polygons', 'masks'])
def test_click_tool_is_the_only_smart_tool(kind):
    """After a label is picked, M selects the first smart tool; with smartOnly the editor shows none at all."""
    xml = lsai.build_config(kind, ['cat'], smart=True)
    assert xml.count('smart="true"') == 1 and '<KeyPointLabels name="click" toName="image" smart="true"' in xml
    assert 'name="label" toName="image" smart="false"' in xml and 'smartOnly' not in xml
