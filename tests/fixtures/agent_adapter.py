"""Deterministic command adapter for controller integration tests."""

import json
import sys

observation = json.load(sys.stdin)
restart = observation["failed"] and observation["attempt"] < observation["max_restarts"]
print(json.dumps({"action": "restart" if restart else "stop", "reason": "bounded adapter policy"}))
