# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed boundary tests for synth environment package loading."""

import hashlib
import io
import json
import zipfile

import pytest

from resources_servers.synth_env.package_loader import (
    SynthEnvPackageError,
    compute_fingerprint,
    load_package_zip,
)


REF_ID = "boundary-package"
VERSION = "1"
ENV_SPEC = {
    "action_schema": {
        "name": "bash",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
    "command_max_length": 2000,
    "danger_patterns": [r"rm\s+-rf\s+/"],
    "state_schema": {},
}
BASE_FILES = {
    "env_spec.json": json.dumps(ENV_SPEC),
    "replay/replay.jsonl": json.dumps({"cwd": "/", "cmd": "cat /README.md", "stdout": "hello"}) + "\n",
    "fs/snapshot.jsonl": json.dumps({"path": "/README.md", "content": "hello"}) + "\n",
}


def _task_rows(fingerprint: str) -> list[dict]:
    return [
        {
            "task_id": "task-1",
            "env_release": {"ref_id": REF_ID, "version": int(VERSION), "fingerprint": fingerprint},
            "goal": "Read the workspace README.",
            "success_check": {
                "verifier_spec": {
                    "kind": "artifact_compare",
                    "payload": {"expect_files": {"/README.md": "hello"}},
                }
            },
            "max_steps": 4,
            "seed": 7,
        }
    ]


def _package(
    files: dict[str, str] | None = None,
    *,
    tasks: list[dict] | None = None,
    snapshot_rows: list[dict] | None = None,
    tasks_sha256: str | None = None,
    tasks_raw: str | None = None,
) -> bytes:
    package_files = dict(BASE_FILES if files is None else files)
    if snapshot_rows is not None:
        package_files["fs/snapshot.jsonl"] = "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in snapshot_rows
        )
    fingerprint = compute_fingerprint(REF_ID, VERSION, "terminal", package_files)
    task_rows = _task_rows(fingerprint) if tasks is None else tasks
    manifest = {
        "ref_id": REF_ID,
        "version": VERSION,
        "fingerprint": fingerprint,
        "profile": "terminal",
        "description": "boundary test package",
    }
    if tasks_sha256 is not None:
        manifest["tasks_sha256"] = tasks_sha256
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        for name, content in package_files.items():
            archive.writestr(name, content)
        archive.writestr(
            "tasks.jsonl",
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in task_rows)
            if tasks_raw is None
            else tasks_raw,
        )
    return buffer.getvalue()


def _with_binary_member(package: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(package), "r") as source, zipfile.ZipFile(
        buffer, "w", compression=zipfile.ZIP_DEFLATED
    ) as target:
        for name in source.namelist():
            target.writestr(name, source.read(name))
        target.writestr("binary.bin", b"\xff\xfe\x00not-utf8")
    return buffer.getvalue()


class TestPackageLoaderBoundaries:
    def test_missing_required_file_is_rejected(self):
        files = {name: content for name, content in BASE_FILES.items() if name != "fs/snapshot.jsonl"}
        with pytest.raises(SynthEnvPackageError, match="missing required file 'fs/snapshot.jsonl'"):
            load_package_zip(_package(files))

    def test_bad_zip_is_rejected(self):
        with pytest.raises(SynthEnvPackageError, match="not a valid zip"):
            load_package_zip(b"not a zip")

    def test_binary_member_is_rejected_as_package_error(self):
        with pytest.raises(SynthEnvPackageError, match="binary.bin"):
            load_package_zip(_with_binary_member(_package()))

    def test_duplicate_task_id_is_rejected(self):
        fingerprint = compute_fingerprint(REF_ID, VERSION, "terminal", BASE_FILES)
        tasks = _task_rows(fingerprint)
        with pytest.raises(SynthEnvPackageError, match="duplicate task_id: task-1"):
            load_package_zip(_package(BASE_FILES, tasks=tasks + [dict(tasks[0])]))

    def test_empty_tasks_file_is_rejected(self):
        with pytest.raises(SynthEnvPackageError, match="tasks.jsonl contains no tasks"):
            load_package_zip(_package(BASE_FILES, tasks=[]))

    def test_duplicate_snapshot_path_is_rejected(self):
        snapshot_rows = [
            {"path": "/README.md", "content": "one"},
            {"path": "/README.md", "content": "two"},
        ]
        with pytest.raises(SynthEnvPackageError, match="duplicate snapshot path: /README.md"):
            load_package_zip(_package(BASE_FILES, snapshot_rows=snapshot_rows))

    def test_snapshot_row_missing_path_has_explicit_error(self):
        snapshot_rows = [{"content": "missing path"}]
        with pytest.raises(
            SynthEnvPackageError,
            match=r"fs/snapshot\.jsonl row 0 is missing required field 'path'",
        ):
            load_package_zip(_package(BASE_FILES, snapshot_rows=snapshot_rows))


def _tasks_text(rows: list[dict], **dumps_kwargs) -> str:
    return "".join(
        json.dumps(row, ensure_ascii=False, **dumps_kwargs) + "\n" for row in rows
    )


class TestTasksSha256Binding:
    """M7: optional manifest tasks_sha256 binds the exact public tasks.jsonl bytes."""

    def test_matching_hash_loads(self):
        fingerprint = compute_fingerprint(REF_ID, VERSION, "terminal", BASE_FILES)
        raw = _tasks_text(_task_rows(fingerprint))
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        loaded = load_package_zip(_package(tasks_raw=raw, tasks_sha256=digest))
        assert loaded.manifest.tasks_sha256 == digest
        assert "task-1" in loaded.tasks

    def test_mismatched_hash_fails_closed_naming_both_hashes(self):
        fingerprint = compute_fingerprint(REF_ID, VERSION, "terminal", BASE_FILES)
        raw = _tasks_text(_task_rows(fingerprint))
        actual = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        declared = "0" * 64
        with pytest.raises(SynthEnvPackageError) as excinfo:
            load_package_zip(_package(tasks_raw=raw, tasks_sha256=declared))
        message = str(excinfo.value)
        assert "tasks.jsonl" in message
        assert declared in message
        assert actual in message

    def test_byte_drift_with_intact_pins_rejected_when_hash_present(self):
        # tasks.jsonl is fingerprint-excluded: re-serialized bytes with the same
        # rows/pins pass every legacy check, so only the new hash pin can catch it.
        fingerprint = compute_fingerprint(REF_ID, VERSION, "terminal", BASE_FILES)
        rows = _task_rows(fingerprint)
        compact = _tasks_text(rows, separators=(",", ":"))
        drifted = _tasks_text(rows)
        assert drifted != compact
        digest = hashlib.sha256(compact.encode("utf-8")).hexdigest()
        with pytest.raises(SynthEnvPackageError, match=r"tasks\.jsonl sha256 mismatch"):
            load_package_zip(_package(tasks_raw=drifted, tasks_sha256=digest))

    def test_absent_field_keeps_legacy_loading(self):
        loaded = load_package_zip(_package())
        assert loaded.manifest.tasks_sha256 is None
        assert "task-1" in loaded.tasks

    def test_empty_string_hash_fails_closed(self):
        # A present-but-empty pin must be verified, not treated as absent.
        fingerprint = compute_fingerprint(REF_ID, VERSION, "terminal", BASE_FILES)
        raw = _tasks_text(_task_rows(fingerprint))
        actual = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        with pytest.raises(SynthEnvPackageError) as excinfo:
            load_package_zip(_package(tasks_raw=raw, tasks_sha256=""))
        message = str(excinfo.value)
        assert "tasks.jsonl" in message
        assert actual in message

    def test_absent_field_does_not_enforce_task_bytes(self):
        fingerprint = compute_fingerprint(REF_ID, VERSION, "terminal", BASE_FILES)
        compact = _tasks_text(_task_rows(fingerprint), separators=(",", ":"))
        loaded = load_package_zip(_package(tasks_raw=compact))
        assert "task-1" in loaded.tasks
