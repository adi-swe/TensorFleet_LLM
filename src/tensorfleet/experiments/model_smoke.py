"""Opt-in live model checks using synthetic observations only."""

import argparse
import json
import os
from dataclasses import asdict

import httpx
from dotenv import dotenv_values

from tensorfleet.controller.observations import Observation
from tensorfleet.controller.policies import RestartController
from tensorfleet.controller.safety_validator import guard_decision

MODELS = {
    "gpt": ("OPENAI", "gpt-5-mini"),
    "claude": ("ANTHROPIC", "claude-sonnet-4-5-20250929"),
    "qwen": ("OLLAMA", "qwen3:8b"),
}


def propose(client, provider, model, key, observation):
    prompt = (
        "Restart a failed training job if attempt < max_restarts, otherwise stop. "
        'Return only JSON with "action" ("restart" or "stop") and "reason" '
        "(1 to 512 characters). Observation: " + json.dumps(asdict(observation))
    )
    body = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    if provider == "OPENAI":
        response = client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                **body,
                "max_completion_tokens": 1024,
                "response_format": {"type": "json_object"},
            },
        )
        content = response.raise_for_status().json()["choices"][0]["message"]["content"]
    elif provider == "ANTHROPIC":
        response = client.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
            json={**body, "max_tokens": 256},
        )
        content = response.raise_for_status().json()["content"][0]["text"]
    else:
        response = client.post(
            "http://127.0.0.1:11434/api/chat",
            json={
                **body,
                "stream": False,
                "think": False,
                "format": "json",
                "options": {"num_predict": 256},
            },
        )
        content = response.raise_for_status().json()["message"]["content"]
    return guard_decision(json.loads(content), observation)


def check(name, settings):
    provider, default = MODELS[name]
    model = settings.get(f"{provider}_MODEL") or default
    key_name = f"{provider}_API_KEY"
    key = settings.get(key_name)
    if provider != "OLLAMA" and not key:
        print(f"{name} missing {key_name}")
        return False

    passed = True
    with httpx.Client(timeout=60, trust_env=provider != "OLLAMA") as client:
        for attempt in (0, 1):
            observation = Observation(attempt, True, 1)
            expected = RestartController().decide(observation).action
            try:
                action = propose(client, provider, model, key, observation).action
            except httpx.HTTPStatusError as error:
                print(f"{name} HTTP {error.response.status_code}, check model and access")
                return False
            except httpx.RequestError:
                print(f"{name} connection failed, check provider or local Ollama")
                return False
            except (ValueError, KeyError, TypeError, IndexError):
                action = "invalid or unsafe response"
            print(f"{name} attempt={attempt} expected={expected} received={action}")
            passed &= action == expected
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=[*MODELS, "models"])
    target = parser.parse_args().target
    settings = {**dotenv_values(".env", interpolate=False), **os.environ}
    names = MODELS if target == "models" else [target]
    results = [check(name, settings) for name in names]
    return int(not all(results))


if __name__ == "__main__":
    raise SystemExit(main())
