# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-task workspace scoping for the synth_env terminal profile."""

from __future__ import annotations

import io
import json
import zipfile
from typing import Any
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from nemo_gym.server_utils import ServerClient
from resources_servers.synth_env.app import SynthEnvServer, SynthEnvServerConfig
from resources_servers.synth_env.package_loader import compute_fingerprint, load_package_zip


TASK_A = "task-a"
TASK_B = "task-b"
README_PATH = "/README.md"
README_CONTENT = "readme"
OWN_EVIDENCE_PATH = f"/data/evidence/{TASK_A}/logs/x.txt"
OWN_EVIDENCE_CONTENT = "task-a evidence"
OTHER_EVIDENCE_PATH = f"/data/evidence/{TASK_B}/logs/x.txt"
OTHER_EVIDENCE_CONTENT = "task-b evidence"
CATALOG_PATH = "/data/tools/catalog.json"
CATALOG_CONTENT = json.dumps(
    {"evidence": {TASK_A: [OWN_EVIDENCE_PATH], TASK_B: [OTHER_EVIDENCE_PATH]}},
    sort_keys=True,
    separators=(",", ":"),
)

BASH_ACTION = {
    "name": "bash",
    "parameters": {
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    },
}


def _jsonl(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def _snapshot_rows(snapshot: dict[str, str]) -> list[dict[str, str]]:
    return [{"path": path, "content": content} for path, content in snapshot.items()]


def _zip_package(
    ref_id: str,
    version: str,
    profile: str,
    files: dict[str, str],
    tasks: list[dict[str, Any]],
) -> bytes:
    fingerprint = compute_fingerprint(ref_id, version, profile, files)
    manifest = {
        "ref_id": ref_id,
        "version": version,
        "fingerprint": fingerprint,
        "profile": profile,
        "description": "workspace scoping test",
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        for name, content in files.items():
            archive.writestr(name, content)
        archive.writestr("tasks.jsonl", _jsonl(tasks))
    return buffer.getvalue()


def _task_row(ref_id: str, version: str, fingerprint: str, task_id: str) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "env_release": {
            "ref_id": ref_id,
            "version": version,
            "fingerprint": fingerprint,
        },
        "goal": "Use the task evidence.",
        "success_check": {
            "verifier_spec": {
                "kind": "artifact_compare",
                "payload": {"expect_files": {"/out/diagnosis.txt": "pending"}},
            }
        },
        "max_steps": 8,
        "seed": 42,
    }


def _terminal_package(
    snapshot: dict[str, str],
    replay: list[dict[str, Any]],
    *,
    ref_id: str = "terminal-scoping-test",
) -> bytes:
    env_spec = {
        "action_schema": BASH_ACTION,
        "command_max_length": 2000,
        "danger_patterns": [],
        "state_schema": {},
        "dynamics": "replay",
    }
    files = {
        "env_spec.json": json.dumps(env_spec),
        "replay/replay.jsonl": _jsonl(replay),
        "fs/snapshot.jsonl": _jsonl(_snapshot_rows(snapshot)),
    }
    fingerprint = compute_fingerprint(ref_id, "1", "terminal", files)
    task = _task_row(ref_id, "1", fingerprint, TASK_A)
    return _zip_package(ref_id, "1", "terminal", files, [task])


def _office_package(snapshot: dict[str, str]) -> bytes:
    env_spec = {
        "action_schema": {"name": "office", "parameters": {"type": "object", "properties": {}}},
        "command_max_length": 2000,
        "danger_patterns": [],
        "state_schema": {
            "items": {
                "key": "id",
                "fields": {"id": {"type": "string", "required": True}},
            }
        },
        "actions": [
            {"name": "noop", "parameters": {"type": "object", "properties": {}}},
        ],
    }
    files = {
        "env_spec.json": json.dumps(env_spec),
        "fs/snapshot.jsonl": _jsonl(_snapshot_rows(snapshot)),
    }
    fingerprint = compute_fingerprint("office-scoping-test", "1", "office", files)
    task = {
        "task_id": "office-task",
        "env_release": {
            "ref_id": "office-scoping-test",
            "version": "1",
            "fingerprint": fingerprint,
        },
        "goal": "Use the office workspace.",
        "success_check": {
            "verifier_spec": {
                "kind": "artifact_compare",
                "payload": {"expect_files": snapshot},
            }
        },
        "max_steps": 8,
        "seed": 42,
    }
    return _zip_package("office-scoping-test", "1", "office", files, [task])


def _server(package: bytes) -> SynthEnvServer:
    server_client = MagicMock(spec=ServerClient)
    server_client.global_config_dict = {}
    config = SynthEnvServerConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="app.py",
        name="synth_env",
        package_paths=[],
    )
    server = SynthEnvServer(config=config, server_client=server_client)
    server._store.load(load_package_zip(package))
    return server


def _client(server: SynthEnvServer) -> TestClient:
    return TestClient(server.setup_webserver())


def _seed(client: TestClient, package: bytes, task_id: str = TASK_A) -> dict[str, Any]:
    pin = load_package_zip(package).pin
    response = client.post(
        "/seed_session",
        json={
            "task_id": task_id,
            "env_release": pin.model_dump(),
            "seed": 0,
            "fidelity": {},
            "budgets": {},
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


def _bash(command: str) -> dict[str, str | dict[str, str]]:
    return {"name": "bash", "args": {"command": command}}


def _step(client: TestClient, command: str) -> dict[str, Any]:
    response = client.post("/step", json={"action": _bash(command)})
    assert response.status_code == 200, response.text
    return response.json()


def _evidence_dirs(files: dict[str, str]) -> set[str]:
    prefix = "/data/evidence/"
    return {
        path[len(prefix):].split("/", 1)[0]
        for path in files
        if path.startswith(prefix)
    }


class TestSynthEnvWorkspaceScoping:
    def _scoped_terminal_package(self) -> bytes:
        snapshot = {
            README_PATH: README_CONTENT,
            CATALOG_PATH: CATALOG_CONTENT,
            OWN_EVIDENCE_PATH: OWN_EVIDENCE_CONTENT,
            OTHER_EVIDENCE_PATH: OTHER_EVIDENCE_CONTENT,
        }
        replay = [
            {"cwd": "/", "cmd": f"cat {OWN_EVIDENCE_PATH}", "stdout": OWN_EVIDENCE_CONTENT},
            {"cwd": "/", "cmd": f"cat {CATALOG_PATH}", "stdout": CATALOG_CONTENT},
            {"cwd": "/", "cmd": "ls /data/evidence/", "stdout": TASK_A},
        ]
        return _terminal_package(snapshot, replay)

    def test_cross_task_evidence_is_not_materialized(self):
        package = self._scoped_terminal_package()
        server = _server(package)
        with _client(server) as client:
            seed = _seed(client, package)
            state = server._sessions[seed["session_id"]]

            assert OWN_EVIDENCE_PATH in state.fs.files
            assert OTHER_EVIDENCE_PATH not in state.fs.files
            assert _evidence_dirs(state.fs.files) == {TASK_A}

            sibling = _step(client, f"cat {OTHER_EVIDENCE_PATH}")
            assert "[exit_code=127]" in sibling["obs"]["text"]
            assert OTHER_EVIDENCE_CONTENT not in sibling["obs"]["text"]

            reset = client.post("/reset", json={})
            assert reset.status_code == 200, reset.text
            assert _evidence_dirs(state.fs.files) == {TASK_A}

    def test_current_task_evidence_and_catalog_are_readable(self):
        package = self._scoped_terminal_package()
        server = _server(package)
        with _client(server) as client:
            _seed(client, package)

            own = _step(client, f"cat {OWN_EVIDENCE_PATH}")
            assert own["obs"]["text"] == OWN_EVIDENCE_CONTENT
            assert "[exit_code" not in own["obs"]["text"]

            catalog = _step(client, f"cat {CATALOG_PATH}")
            assert catalog["obs"]["text"] == CATALOG_CONTENT
            assert "[exit_code" not in catalog["obs"]["text"]

    def test_evidence_tree_contains_only_the_current_task(self):
        package = self._scoped_terminal_package()
        server = _server(package)
        with _client(server) as client:
            seed = _seed(client, package)
            state = server._sessions[seed["session_id"]]

            assert _evidence_dirs(state.fs.files) == {TASK_A}
            listing = _step(client, "ls /data/evidence/")
            assert listing["obs"]["text"] == TASK_A
            assert TASK_B not in listing["obs"]["text"]

    def test_non_evidence_snapshot_files_are_retained(self):
        package = self._scoped_terminal_package()
        server = _server(package)
        with _client(server) as client:
            seed = _seed(client, package)
            state = server._sessions[seed["session_id"]]

            assert state.fs.files[README_PATH] == README_CONTENT
            assert state.fs.files[CATALOG_PATH] == CATALOG_CONTENT

    def test_office_profile_is_not_scoped(self):
        snapshot = {
            README_PATH: README_CONTENT,
            OTHER_EVIDENCE_PATH: OTHER_EVIDENCE_CONTENT,
        }
        package = _office_package(snapshot)
        server = _server(package)
        with _client(server) as client:
            seed = _seed(client, package, task_id="office-task")
            state = server._sessions[seed["session_id"]]

            assert state.profile.root_files == snapshot

    def test_terminal_package_without_evidence_entries_is_unchanged(self):
        snapshot = {
            README_PATH: README_CONTENT,
            CATALOG_PATH: CATALOG_CONTENT,
        }
        package = _terminal_package(snapshot, [])
        server = _server(package)
        with _client(server) as client:
            seed = _seed(client, package)
            state = server._sessions[seed["session_id"]]

            assert state.profile.root_files == snapshot
