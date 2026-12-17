import json
import sys

import httpx
import pytest

from tensorfleet.experiments import model_smoke


def test_all_models(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("OPENAI_API_KEY=file-key\nANTHROPIC_API_KEY=claude-key\n")
    monkeypatch.setenv("OPENAI_API_KEY", "shell-key")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(sys, "argv", ["model_smoke", "models"])
    hosts = []

    def respond(self, request, **kwargs):
        host = request.url.host
        hosts.append(host)
        prompt = json.loads(request.content)["messages"][0]["content"]
        action = "restart" if '"attempt": 0' in prompt else "stop"
        text = json.dumps({"action": action, "reason": "budget"})
        if host == "api.openai.com":
            assert request.headers["authorization"] == "Bearer shell-key"
            payload = {"choices": [{"message": {"content": text}}]}
        elif host == "api.anthropic.com":
            assert request.headers["x-api-key"] == "claude-key"
            payload = {"content": [{"text": text}]}
        else:
            assert host == "127.0.0.1"
            assert "authorization" not in request.headers and "x-api-key" not in request.headers
            payload = {"message": {"content": text}}
        return httpx.Response(200, json=payload, request=request)

    monkeypatch.setattr(httpx.Client, "send", respond)
    assert model_smoke.main() == 0
    assert hosts == ["api.openai.com"] * 2 + ["api.anthropic.com"] * 2 + ["127.0.0.1"] * 2
    assert "key" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "status,content",
    [(401, "secret"), (200, "bad json"), (200, '{"action":"restart","reason":"always"}')],
)
def test_provider_failure(monkeypatch, capsys, status, content):
    def respond(self, request, **kwargs):
        return httpx.Response(
            status, json={"choices": [{"message": {"content": content}}]}, request=request
        )

    monkeypatch.setattr(httpx.Client, "send", respond)
    assert not model_smoke.check("gpt", {"OPENAI_API_KEY": "secret"})
    assert "secret" not in capsys.readouterr().out


def test_missing_key():
    assert not model_smoke.check("claude", {})
