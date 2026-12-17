import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from tensorfleet.dashboard import create_app


def test_artifact_boundaries(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    client = TestClient(create_app(root))
    outside = tmp_path / "private"
    outside.mkdir()
    (outside / "run.json").write_text("{}")
    (root / "link").symlink_to(outside, target_is_directory=True)
    (root / "run.json").symlink_to(outside / "run.json")
    (root / ".env").write_text("private")
    assert client.get("/api/experiments").json() == []
    for url in ["/api/experiments/unknown", "/api/experiments/%2e%2e%2f.env", "/.env"]:
        assert client.get(url).status_code == 404
    assert client.post("/api/experiments").status_code == 405


def test_replay_and_partial_files(tmp_path):
    client = TestClient(create_app(tmp_path))
    (tmp_path / "contention.json").write_text("{")
    (tmp_path / "run.json").write_text('{"execution":{"backend":"gloo"}}')
    for attempt in [0, 1]:
        step = dict(attempt=attempt, step=5, loss=0.1, secret="hidden")
        (tmp_path / f"metrics-attempt-{attempt}.jsonl").write_text(json.dumps(step) + "\n{")
    (tmp_path / "events.jsonl").write_text(
        '{"attempt":0,"failed":true,"elapsed_seconds":2,"decision":{"action":"restart","reason":"hidden"}}\n'
    )
    broken, run = client.get("/api/experiments").json()
    assert broken["status"] == "Unreadable"
    assert client.get("/api/experiments/" + broken["id"]).status_code == 422
    assert run["status"] == "Incomplete"
    path = "/api/experiments/" + run["id"]
    response = client.get(path, params={"limit": 1, "offset": 1})
    data = response.json()
    assert "hidden" not in response.text
    assert data["total"] == 2 and data["skipped"] == 2
    assert len(data["steps"]) == 1 and data["steps"][0]["attempt"] == 1
    assert data["events"][0]["decision"] == {"action": "restart"}
    assert client.get(path + "?limit=5000").status_code == 422
