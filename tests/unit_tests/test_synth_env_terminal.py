# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Faultsrc scoring extension tests (design §5.5–§5.7, DataForge Ascend fault env).

Covers the terminal write_file action + write_root confinement, the deterministic
artifact_rubric scorer (type/required/abstain/gate/pass_score), host_api write-step
routing, full-history export with trajectory metrics, and wire compatibility
against a real DataForge-emitted package fixture.
"""

import io
import json
import zipfile
from asyncio import run
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from nemo_gym.mcp_auto_exposure import call_direct, harvest_tools
from nemo_gym.server_utils import ServerClient
from resources_servers.synth_env.app import SynthEnvServer, SynthEnvServerConfig
from resources_servers.synth_env.package_loader import EnvSpec
from resources_servers.synth_env.package_loader import compute_fingerprint, load_package_zip
from resources_servers.synth_env.profiles.terminal import (
    SynthEnvActionError,
    TerminalProfile,
    rubric_field_scores,
)

BASH_ACTION = {
    "name": "bash",
    "parameters": {
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    },
}
WRITE_ACTION = {
    "name": "write_file",
    "parameters": {
        "type": "object",
        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
        "required": ["path", "content"],
    },
}


def _env_spec(actions=None, write_root=None) -> EnvSpec:
    kwargs = {"action_schema": BASH_ACTION}
    if actions is not None:
        kwargs["actions"] = actions
    if write_root is not None:
        kwargs["write_root"] = write_root
    return EnvSpec(**kwargs)


def _write_profile() -> TerminalProfile:
    return TerminalProfile(_env_spec(actions=[BASH_ACTION, WRITE_ACTION], write_root="/out"))


class TestWriteFileAction:
    def test_declared_action_names(self):
        assert _write_profile().action_names() == ["bash", "write_file"]

    def test_parse_and_apply_writes_under_root(self):
        profile = _write_profile()
        parsed = profile.parse_action(
            {"name": "write_file", "args": {"path": "/out/diagnosis.json", "content": "{}"}}
        )
        assert parsed == ("write_file", {"path": "/out/diagnosis.json", "content": "{}"})
        fs = profile.snapshot()
        profile.apply_action(*parsed, fs)
        assert fs.files["/out/diagnosis.json"] == "{}"

    def test_write_outside_root_rejected_with_code(self):
        profile = _write_profile()
        with pytest.raises(SynthEnvActionError) as excinfo:
            profile.parse_action(
                {"name": "write_file", "args": {"path": "/data/evidence/x.log", "content": "x"}}
            )
        assert excinfo.value.code == "write_root_violation"

    def test_non_normalized_paths_rejected(self):
        profile = _write_profile()
        for path in ("/out/../etc/passwd", "out/diagnosis.json", "/out//x", "/out/./x"):
            with pytest.raises(SynthEnvActionError):
                profile.parse_action({"name": "write_file", "args": {"path": path, "content": "x"}})

    def test_undeclared_write_file_rejected(self):
        profile = TerminalProfile(_env_spec(write_root="/out"))
        with pytest.raises(SynthEnvActionError, match="unknown action"):
            profile.parse_action(
                {"name": "write_file", "args": {"path": "/out/diagnosis.json", "content": "{}"}}
            )

    def test_bash_only_spec_rejects_write_file(self):
        profile = TerminalProfile(_env_spec())
        assert profile.action_names() == ["bash"]
        with pytest.raises(SynthEnvActionError):
            profile.parse_action(
                {"name": "write_file", "args": {"path": "/out/diagnosis.json", "content": "{}"}}
            )

    def test_content_must_be_string(self):
        profile = _write_profile()
        with pytest.raises(SynthEnvActionError):
            profile.parse_action({"name": "write_file", "args": {"path": "/out/x", "content": 3}})

    def test_bash_parse_still_returns_command_string(self):
        profile = _write_profile()
        assert profile.parse_action({"name": "bash", "args": {"command": "ls /"}}) == "ls /"


# ---- frozen §5.7 payloads (mirrors DataForge faultsrc/package.py) ---------------

SCHEMA_VERSION = "faultsrc-diagnosis-v1"
IDENTIFIABLE_TASK = "fault.hccl.ei0006.001"
AMBIGUOUS_TASK = "fault.hccl.ei0002.001"

IDENTIFIABLE_PAYLOAD = {
    "path": "/out/diagnosis.json",
    "required": {"schema_version": SCHEMA_VERSION, "task_id": IDENTIFIABLE_TASK},
    "fields": {
        "status": {"reference": "concluded", "weight": 1, "type": "exact"},
        "root_cause_types": {"reference": ["hccl.ei0006"], "weight": 3, "type": "set"},
        "root_cause_targets": {"reference": ["rank:3"], "weight": 2, "type": "set"},
        "domains": {"reference": ["D4"], "weight": 1, "type": "set"},
        "locations": {"reference": ["device:3"], "weight": 1, "type": "set"},
        "evidence_refs": {"reference": ["e1", "e2"], "weight": 2, "type": "set"},
    },
    "pass_score": 0.6,
    "abstain": {"field": "status", "value": "insufficient_evidence", "floor": 0.25},
    "gate": {
        "if_zero": "root_cause_types",
        "then_zero": ["status", "root_cause_targets", "domains", "locations", "evidence_refs"],
    },
}

AMBIGUOUS_PAYLOAD = {
    "path": "/out/diagnosis.json",
    "required": {"schema_version": SCHEMA_VERSION, "task_id": AMBIGUOUS_TASK},
    "fields": {
        "status": {"reference": "insufficient_evidence", "weight": 2, "type": "exact"},
        "competing_causes": {"reference": ["network_degradation", "slow_node"], "weight": 3, "type": "set"},
        "requested_observations": {"reference": ["obs.rtt", "obs.step_time"], "weight": 3, "type": "set"},
        "evidence_refs": {"reference": ["e1", "e2"], "weight": 2, "type": "set"},
    },
    "pass_score": 0.6,
}


def _identifiable_submission(**overrides) -> dict:
    submission = {
        "schema_version": SCHEMA_VERSION,
        "task_id": IDENTIFIABLE_TASK,
        "status": "concluded",
        "root_cause_types": ["hccl.ei0006"],
        "root_cause_targets": ["rank:3"],
        "domains": ["D4"],
        "locations": ["device:3"],
        "evidence_refs": ["e1", "e2"],
        "causal_summary": "peer process exited before handshake",
        "competing_causes": [],
        "requested_observations": [],
        "confidence": 0.9,
    }
    submission.update(overrides)
    return submission


def _ambiguous_submission(**overrides) -> dict:
    submission = {
        "schema_version": SCHEMA_VERSION,
        "task_id": AMBIGUOUS_TASK,
        "status": "insufficient_evidence",
        "root_cause_types": [],
        "root_cause_targets": [],
        "domains": [],
        "locations": [],
        "evidence_refs": ["e1", "e2"],
        "causal_summary": "timeout with two surviving causes",
        "competing_causes": ["network_degradation", "slow_node"],
        "requested_observations": ["obs.rtt", "obs.step_time"],
        "confidence": 0.5,
    }
    submission.update(overrides)
    return submission


def _rubric_verifier(payload: dict) -> SimpleNamespace:
    return SimpleNamespace(kind="artifact_rubric", payload=payload)


def _score_submission(payload: dict, submission: dict) -> float:
    profile = _write_profile()
    fs = profile.snapshot()
    fs.apply({payload["path"]: json.dumps(submission)}, [])
    return profile.score_success(fs, _rubric_verifier(payload))


class TestArtifactRubricScoring:
    def test_correct_identifiable_submission_scores_one(self):
        profile = _write_profile()
        fs = profile.snapshot()
        fs.apply({"/out/diagnosis.json": json.dumps(_identifiable_submission())}, [])
        verifier = _rubric_verifier(IDENTIFIABLE_PAYLOAD)
        assert profile.score_success(fs, verifier) == 1.0
        assert profile.check_success(fs, verifier)

    def test_exact_and_set_normalize_case_and_whitespace(self):
        submission = _identifiable_submission(
            status="  Concluded ", evidence_refs=[" E1 ", "e2"]
        )
        assert _score_submission(IDENTIFIABLE_PAYLOAD, submission) == 1.0

    def test_set_partial_credit_is_exact_item_f1(self):
        # evidence {e1,eX} vs gold {e1,e2}: F1 = 0.5 -> (1+3+2+1+1+1)/10
        submission = _identifiable_submission(evidence_refs=["e1", "eX"])
        assert _score_submission(IDENTIFIABLE_PAYLOAD, submission) == pytest.approx(0.9)

    def test_set_is_not_fuzzy(self):
        # Near-miss identifiers must earn zero, not similarity credit.
        submission = _identifiable_submission(domains=["D3"])
        assert _score_submission(IDENTIFIABLE_PAYLOAD, submission) == pytest.approx(0.9)
        submission = _identifiable_submission(root_cause_types=["hccl.ei0002"])
        assert _score_submission(IDENTIFIABLE_PAYLOAD, submission) == 0.0

    def test_required_mismatch_scores_zero(self):
        submission = _identifiable_submission(task_id="fault.hccl.ei0002.001")
        assert _score_submission(IDENTIFIABLE_PAYLOAD, submission) == 0.0
        submission = _identifiable_submission(schema_version="faultsrc-diagnosis-v2")
        assert _score_submission(IDENTIFIABLE_PAYLOAD, submission) == 0.0

    def test_abstain_returns_floor_and_skips_fields(self):
        submission = _identifiable_submission(
            status="insufficient_evidence",
            root_cause_types=[],
            root_cause_targets=[],
            domains=[],
            locations=[],
            evidence_refs=[],
        )
        profile = _write_profile()
        fs = profile.snapshot()
        fs.apply({"/out/diagnosis.json": json.dumps(submission)}, [])
        verifier = _rubric_verifier(IDENTIFIABLE_PAYLOAD)
        assert profile.score_success(fs, verifier) == 0.25
        assert not profile.check_success(fs, verifier)

    def test_gate_zeroes_dependent_fields_when_types_all_wrong(self):
        # Everything else matches gold, but types F1 = 0 -> total 0 (§5.7 算例 2).
        submission = _identifiable_submission(root_cause_types=["hccl.ei0002"])
        assert _score_submission(IDENTIFIABLE_PAYLOAD, submission) == 0.0

    def test_gate_not_triggered_by_partial_type_hit(self):
        payload = json.loads(json.dumps(IDENTIFIABLE_PAYLOAD))
        payload["fields"]["root_cause_types"]["reference"] = ["cause.a", "cause.b"]
        submission = _identifiable_submission(root_cause_types=["cause.a", "cause.x"])
        # types F1 = 0.5 -> (1 + 1.5 + 2 + 1 + 1 + 2)/10 = 0.85, gate stays open.
        assert _score_submission(payload, submission) == pytest.approx(0.85)

    def test_ambiguous_correct_escalate_scores_one(self):
        profile = _write_profile()
        fs = profile.snapshot()
        fs.apply({"/out/diagnosis.json": json.dumps(_ambiguous_submission())}, [])
        verifier = _rubric_verifier(AMBIGUOUS_PAYLOAD)
        assert profile.score_success(fs, verifier) == 1.0
        assert profile.check_success(fs, verifier)

    def test_ambiguous_wrong_guess_scores_point_one(self):
        submission = _ambiguous_submission(
            status="concluded",
            root_cause_types=["slow_node"],
            competing_causes=[],
            requested_observations=[],
            evidence_refs=["e1", "eX"],
        )
        profile = _write_profile()
        fs = profile.snapshot()
        fs.apply({"/out/diagnosis.json": json.dumps(submission)}, [])
        verifier = _rubric_verifier(AMBIGUOUS_PAYLOAD)
        assert profile.score_success(fs, verifier) == pytest.approx(0.1)
        assert not profile.check_success(fs, verifier)

    def test_ordering_invariant(self):
        correct = _score_submission(IDENTIFIABLE_PAYLOAD, _identifiable_submission())
        abstain = _score_submission(
            IDENTIFIABLE_PAYLOAD, _identifiable_submission(status="insufficient_evidence")
        )
        wrong = _score_submission(
            IDENTIFIABLE_PAYLOAD, _identifiable_submission(root_cause_types=["hccl.ei0002"])
        )
        assert correct > abstain > wrong

    def test_missing_invalid_or_non_dict_artifact_scores_zero(self):
        profile = _write_profile()
        verifier = _rubric_verifier(IDENTIFIABLE_PAYLOAD)
        assert profile.score_success(profile.snapshot(), verifier) == 0.0
        for raw in ("not-json", "[]", '"text"', "null"):
            fs = profile.snapshot()
            fs.apply({"/out/diagnosis.json": raw}, [])
            assert profile.score_success(fs, verifier) == 0.0

    def test_set_field_requires_list_candidate(self):
        submission = _identifiable_submission(evidence_refs="e1")
        assert _score_submission(IDENTIFIABLE_PAYLOAD, submission) == pytest.approx(0.8)
        submission = _identifiable_submission(evidence_refs=[])
        assert _score_submission(IDENTIFIABLE_PAYLOAD, submission) == pytest.approx(0.8)


class TestRubricFieldScores:
    """DG1 dual-channel: un-gated per-field sub-scores as a training signal.

    The frozen pass/solved semantics (_score_rubric float) stay unchanged; this
    channel exposes what the agent got right even when required/abstain/gate
    zero the headline score.
    """

    def _fs_with(self, submission: dict):
        profile = _write_profile()
        fs = profile.snapshot()
        fs.apply({"/out/diagnosis.json": json.dumps(submission)}, [])
        return fs

    def test_gold_submission_all_fields_one(self):
        fs = self._fs_with(_identifiable_submission())
        scores = rubric_field_scores(fs, IDENTIFIABLE_PAYLOAD)
        assert set(scores) == set(IDENTIFIABLE_PAYLOAD["fields"])
        assert all(value == 1.0 for value in scores.values())

    def test_gate_does_not_zero_sub_scores(self):
        # Headline score is 0 (gate), but everything except types matched gold.
        submission = _identifiable_submission(root_cause_types=["hccl.ei0002"])
        fs = self._fs_with(submission)
        assert _score_submission(IDENTIFIABLE_PAYLOAD, submission) == 0.0
        scores = rubric_field_scores(fs, IDENTIFIABLE_PAYLOAD)
        assert scores["root_cause_types"] == 0.0
        for name in ("status", "root_cause_targets", "domains", "locations", "evidence_refs"):
            assert scores[name] == 1.0

    def test_abstain_does_not_skip_sub_scores(self):
        submission = _identifiable_submission(
            status="insufficient_evidence", root_cause_types=["hccl.ei0006"]
        )
        fs = self._fs_with(submission)
        assert _score_submission(IDENTIFIABLE_PAYLOAD, submission) == 0.25
        scores = rubric_field_scores(fs, IDENTIFIABLE_PAYLOAD)
        assert scores["status"] == 0.0
        assert scores["root_cause_types"] == 1.0

    def test_required_mismatch_does_not_zero_sub_scores(self):
        submission = _identifiable_submission(task_id="fault.hccl.ei0002.001")
        fs = self._fs_with(submission)
        assert _score_submission(IDENTIFIABLE_PAYLOAD, submission) == 0.0
        scores = rubric_field_scores(fs, IDENTIFIABLE_PAYLOAD)
        assert all(value == 1.0 for value in scores.values())

    def test_partial_set_credit_preserved(self):
        fs = self._fs_with(_identifiable_submission(evidence_refs=["e1", "eX"]))
        scores = rubric_field_scores(fs, IDENTIFIABLE_PAYLOAD)
        assert scores["evidence_refs"] == pytest.approx(0.5)

    def test_empty_when_artifact_missing_or_not_a_dict(self):
        profile = _write_profile()
        assert rubric_field_scores(profile.snapshot(), IDENTIFIABLE_PAYLOAD) == {}
        for raw in ("not-json", "[]", '"text"', "null"):
            fs = profile.snapshot()
            fs.apply({"/out/diagnosis.json": raw}, [])
            assert rubric_field_scores(fs, IDENTIFIABLE_PAYLOAD) == {}


class TestRubricFieldRewardComponents:
    def test_verify_exposes_un_gated_field_components(self):
        package = _rubric_package()
        client = _rubric_client(package)
        _seed_session(client, package)
        client.post(
            "/step",
            json={"action": _write_action(_identifiable_submission(root_cause_types=["hccl.ei0002"]))},
        )
        verify = client.post("/verify", json=_verify_body()).json()
        components = verify["reward_components"]
        assert components["rubric_score"] == 0.0
        assert components["rubric_field.root_cause_types"] == 0.0
        assert components["rubric_field.root_cause_targets"] == 1.0
        assert components["rubric_field.evidence_refs"] == 1.0

    def test_gold_verify_field_components_all_one(self):
        package = _rubric_package()
        client = _rubric_client(package)
        _seed_session(client, package)
        client.post("/step", json={"action": _write_action(_identifiable_submission())})
        verify = client.post("/verify", json=_verify_body()).json()
        components = verify["reward_components"]
        for name in IDENTIFIABLE_PAYLOAD["fields"]:
            assert components[f"rubric_field.{name}"] == 1.0

    def test_no_artifact_no_field_components(self):
        package = _rubric_package()
        client = _rubric_client(package)
        _seed_session(client, package)
        client.post("/step", json={"action": {"name": "bash", "args": {"command": "ls /data"}}})
        verify = client.post("/verify", json=_verify_body()).json()
        components = verify["reward_components"]
        assert components["rubric_score"] == 0.0
        assert not any(key.startswith("rubric_field.") for key in components)

    def test_legacy_payload_without_type_keeps_text_similarity(self):
        payload = {
            "path": "/out/diagnosis.json",
            "required": {"case_id": "ASCEND-FAULT-0007"},
            "fields": {
                "root_cause": {"reference": "container runtime connection failed", "weight": 1.0},
            },
            "pass_score": 0.65,
        }
        exact = {"case_id": "ASCEND-FAULT-0007", "root_cause": "container runtime connection failed"}
        near = {"case_id": "ASCEND-FAULT-0007", "root_cause": "container runtime connection failure"}
        assert _score_submission(payload, exact) == 1.0
        near_score = _score_submission(payload, near)
        assert 0.5 < near_score < 1.0

    def test_pass_score_required_fail_closed(self):
        # I3/Q3: pass_score must be explicit; a missing value fails closed in
        # the validator (aligned with DataForge gym_contract), not defaulted.
        from resources_servers.synth_env.profiles.terminal import (
            _validate_rubric_payload,
        )

        payload = json.loads(json.dumps(IDENTIFIABLE_PAYLOAD))
        del payload["pass_score"]
        with pytest.raises(ValueError, match="pass_score"):
            _validate_rubric_payload(payload)
        # An explicit pass_score still validates and scores normally.
        assert _validate_rubric_payload(IDENTIFIABLE_PAYLOAD)["pass_score"] == (
            IDENTIFIABLE_PAYLOAD["pass_score"]
        )

    def test_malformed_payloads_raise(self):
        base = IDENTIFIABLE_PAYLOAD
        mutations = [
            lambda p: p.update(extra_key=1),
            lambda p: p["fields"]["status"].update(weight=0),
            lambda p: p["fields"]["status"].update(weight=-1),
            lambda p: p["fields"]["status"].update(type="fuzzy"),
            lambda p: p.update(abstain={"field": "nope", "value": "x", "floor": 0.25}),
            lambda p: p.update(gate={"if_zero": "nope", "then_zero": ["status"]}),
            lambda p: p.update(gate={"if_zero": "root_cause_types", "then_zero": ["nope"]}),
            lambda p: p.update(pass_score=1.5),
            lambda p: p.update(fields={}),
            lambda p: p.update(path=""),
        ]
        profile = _write_profile()
        fs = profile.snapshot()
        fs.apply({"/out/diagnosis.json": json.dumps(_identifiable_submission())}, [])
        for mutate in mutations:
            payload = json.loads(json.dumps(base))
            mutate(payload)
            with pytest.raises(ValueError):
                profile.score_success(fs, _rubric_verifier(payload))

    def test_artifact_compare_behavior_unchanged(self):
        profile = _write_profile()
        verifier = SimpleNamespace(
            kind="artifact_compare",
            payload={"expect_files": {"/out/diagnosis.json": "exact text\n"}},
        )
        fs = profile.snapshot()
        fs.apply({"/out/diagnosis.json": "exact text\n"}, [])
        assert profile.check_success(fs, verifier)
        fs.apply({"/out/diagnosis.json": " exact text\n"}, [])
        assert not profile.check_success(fs, verifier)

    def test_unknown_verifier_kind_raises(self):
        profile = _write_profile()
        with pytest.raises(NotImplementedError):
            profile.score_success(profile.snapshot(), SimpleNamespace(kind="state_assert", payload={}))


# ---- host_api integration helpers -----------------------------------------------


def _rubric_package(
    payload: dict | None = None,
    task_id: str = IDENTIFIABLE_TASK,
    max_steps: int = 8,
    replay_reward_hint: float | None = None,
) -> bytes:
    payload = payload if payload is not None else IDENTIFIABLE_PAYLOAD
    env_spec = {
        "action_schema": BASH_ACTION,
        "command_max_length": 2000,
        "danger_patterns": [r"\brm\s+-rf\b"],
        "state_schema": {},
        "actions": [BASH_ACTION, WRITE_ACTION],
        "write_root": "/out",
    }
    replay_row = {"cwd": "/", "cmd": "ls /data", "stdout": "e1.log"}
    if replay_reward_hint is not None:
        replay_row["reward_hint"] = replay_reward_hint
    files = {
        "env_spec.json": json.dumps(env_spec),
        "replay/replay.jsonl": json.dumps(replay_row) + "\n",
        "fs/snapshot.jsonl": json.dumps({"path": "/data/evidence/e1.log", "content": "EI0006 peer closed"}) + "\n",
    }
    fingerprint = compute_fingerprint("faultsrc-test", "1", "terminal", files)
    pin = {"ref_id": "faultsrc-test", "version": "1", "fingerprint": fingerprint}
    task = {
        "task_id": task_id,
        "env_release": pin,
        "goal": "Diagnose the fault and submit /out/diagnosis.json.",
        "success_check": {"verifier_spec": {"kind": "artifact_rubric", "payload": payload}},
        "max_steps": max_steps,
        "seed": 42,
    }
    manifest = {**pin, "profile": "terminal", "description": "faultsrc scoring test"}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        for name, content in files.items():
            archive.writestr(name, content)
        archive.writestr("tasks.jsonl", json.dumps(task) + "\n")
    return buffer.getvalue()


def _rubric_server(
    package: bytes, *, expose_reward_hint: bool | None = None
) -> SynthEnvServer:
    server_client = MagicMock(spec=ServerClient)
    server_client.global_config_dict = {}
    config_kwargs = {
        "host": "0.0.0.0",
        "port": 8080,
        "entrypoint": "app.py",
        "name": "synth_env",
        "package_paths": [],
    }
    if expose_reward_hint is not None:
        config_kwargs["expose_reward_hint"] = expose_reward_hint
    config = SynthEnvServerConfig(**config_kwargs)
    server = SynthEnvServer(config=config, server_client=server_client)
    server._store.load(load_package_zip(package))
    return server


def _rubric_client(package: bytes, *, expose_reward_hint: bool = True) -> TestClient:
    server = _rubric_server(package, expose_reward_hint=expose_reward_hint)
    return TestClient(server.setup_webserver())


def _seed_session(client: TestClient, package: bytes, task_id: str = IDENTIFIABLE_TASK, max_steps: int | None = None) -> dict:
    body = {
        "task_id": task_id,
        "env_release": load_package_zip(package).pin.model_dump(),
        "seed": 0,
        "fidelity": {},
        "budgets": {},
    }
    if max_steps is not None:
        body["max_steps"] = max_steps
    response = client.post("/seed_session", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _write_action(submission: dict) -> dict:
    return {
        "name": "write_file",
        "args": {"path": "/out/diagnosis.json", "content": json.dumps(submission)},
    }


def _verify_body() -> dict:
    return {
        "responses_create_params": {"model": "policy", "input": []},
        "response": {
            "id": "resp_test",
            "created_at": 0,
            "model": "policy",
            "object": "response",
            "output": [],
            "tool_choice": "auto",
            "tools": [],
            "parallel_tool_calls": True,
            "usage": {
                "input_tokens": 0,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": 0,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 0,
            },
        },
    }


class TestWriteStepRouting:
    def test_gold_write_completes_episode_with_full_score(self):
        package = _rubric_package()
        client = _rubric_client(package)
        _seed_session(client, package)
        step = client.post("/step", json={"action": _write_action(_identifiable_submission())}).json()
        assert step["done"] is True
        assert step["reward_hint"] == 1.0
        verify = client.post("/verify", json=_verify_body()).json()
        assert verify["reward"] == 1.0
        assert verify["reward_components"]["rubric_score"] == 1.0

    def test_wrong_submission_keeps_episode_open_with_zero_hint(self):
        package = _rubric_package()
        client = _rubric_client(package)
        _seed_session(client, package)
        step = client.post(
            "/step", json={"action": _write_action(_identifiable_submission(root_cause_types=["hccl.ei0002"]))}
        ).json()
        assert step["done"] is False
        assert step["reward_hint"] == 0.0
        verify = client.post("/verify", json=_verify_body()).json()
        assert verify["reward"] == 0.0
        assert verify["reward_components"]["rubric_score"] == 0.0

    def test_partial_submission_above_pass_score_completes(self):
        package = _rubric_package()
        client = _rubric_client(package)
        _seed_session(client, package)
        step = client.post(
            "/step", json={"action": _write_action(_identifiable_submission(evidence_refs=["e1", "eX"]))}
        ).json()
        assert step["done"] is True
        assert step["reward_hint"] == pytest.approx(0.9)
        verify = client.post("/verify", json=_verify_body()).json()
        assert verify["reward"] == 1.0
        assert verify["reward_components"]["rubric_score"] == pytest.approx(0.9)

    def test_abstain_write_scores_floor_without_completing(self):
        package = _rubric_package()
        client = _rubric_client(package)
        _seed_session(client, package)
        step = client.post(
            "/step", json={"action": _write_action(_identifiable_submission(status="insufficient_evidence"))}
        ).json()
        assert step["done"] is False
        assert step["reward_hint"] == 0.25

    def test_write_outside_root_is_rejected_and_counted(self):
        package = _rubric_package()
        client = _rubric_client(package)
        seed = _seed_session(client, package)
        step = client.post(
            "/step",
            json={"action": {"name": "write_file", "args": {"path": "/data/evidence/e1.log", "content": "tamper"}}},
        ).json()
        assert step["done"] is False
        assert "rejected" in step["obs"]["text"]
        assert "write_root_violation" in step["info"]["violations"]
        detail = client.get(f"/admin/sessions/{seed['session_id']}").json()
        assert detail["step"] == 1
        assert detail["trace_tail"][-1]["rejection_code"] == "write_root_violation"

    def test_dangerous_bash_still_blocked(self):
        package = _rubric_package()
        client = _rubric_client(package)
        _seed_session(client, package)
        step = client.post("/step", json={"action": {"name": "bash", "args": {"command": "rm -rf /data"}}}).json()
        assert "blocked" in step["obs"]["text"]
        assert "dangerous_command_blocked" in step["info"]["violations"]

    def test_step_budget_exhaustion_truncates(self):
        package = _rubric_package(max_steps=1)
        client = _rubric_client(package)
        _seed_session(client, package)
        step = client.post(
            "/step", json={"action": _write_action(_identifiable_submission(root_cause_types=["hccl.ei0002"]))}
        ).json()
        assert step["done"] is True
        verify = client.post("/verify", json=_verify_body()).json()
        assert verify["truncated"] is True
        assert verify["reward"] == 0.0

    def test_truncated_session_returns_explicit_budget_message(self):
        package = _rubric_package(max_steps=1)
        client = _rubric_client(package)
        _seed_session(client, package)
        first = client.post(
            "/step", json={"action": {"name": "bash", "args": {"command": "ls /data"}}}
        ).json()
        assert first["done"] is True

        second = client.post(
            "/step", json={"action": {"name": "bash", "args": {"command": "cat /data/evidence/e1.log"}}}
        ).json()

        assert second["done"] is True
        assert "step budget exhausted" in second["obs"]["text"]
        assert second["obs"]["text"] != first["obs"]["text"]

    def test_truncated_session_accepts_late_write_for_audit(self):
        package = _rubric_package(max_steps=1)
        client = _rubric_client(package)
        seed = _seed_session(client, package)
        first = client.post(
            "/step", json={"action": {"name": "bash", "args": {"command": "ls /data"}}}
        ).json()
        assert first["done"] is True

        late = client.post(
            "/step",
            json={"action": _write_action(_identifiable_submission(root_cause_types=["hccl.ei0002"]))},
        ).json()

        assert late["obs"]["text"].startswith("write_file: /out/diagnosis.json")
        detail = client.get(f"/admin/sessions/{seed['session_id']}").json()
        assert any(
            entry.get("action", {}).get("name") == "write_file"
            for entry in detail["trace_tail"]
        )
        verify = client.post("/verify", json=_verify_body()).json()
        assert verify["truncated"] is True
        assert verify["reward"] == 0.0


class TestMcpResponseContracts:
    def test_replay_reward_hint_is_absent_from_bash_http_by_default(self):
        package = _rubric_package(replay_reward_hint=0.75)
        client = TestClient(_rubric_server(package).setup_webserver())
        _seed_session(client, package)

        step = client.post("/bash", json={"command": "ls /data"})

        assert step.status_code == 200, step.text
        assert step.json().get("reward_hint") is None

    def test_replay_reward_hint_is_absent_from_direct_mcp_by_default(self):
        package = _rubric_package(replay_reward_hint=0.75)
        server = _rubric_server(package)
        app = server.setup_webserver()
        tools = harvest_tools(app, server)
        client = TestClient(app)
        seed = _seed_session(client, package)

        payload = run(
            call_direct(
                app,
                tools["bash"].binding,
                seed["session_id"],
                {"command": "ls /data"},
            )
        )

        assert "reward_hint" not in payload

    def test_replay_reward_hint_is_exposed_when_enabled(self):
        package = _rubric_package(replay_reward_hint=0.75)
        server = _rubric_server(package, expose_reward_hint=True)
        app = server.setup_webserver()
        tools = harvest_tools(app, server)
        client = TestClient(app)
        _seed_session(client, package)

        http_payload = client.post("/bash", json={"command": "ls /data"}).json()
        mcp_payload = run(
            call_direct(
                app,
                tools["bash"].binding,
                _seed_session(client, package)["session_id"],
                {"command": "ls /data"},
            )
        )

        assert http_payload["reward_hint"] == 0.75
        assert mcp_payload["reward_hint"] == 0.75

    def test_write_reward_hint_is_absent_by_default(self):
        package = _rubric_package()
        client = _rubric_client(package, expose_reward_hint=False)
        _seed_session(client, package)
        step = client.post("/step", json={"action": _write_action(_identifiable_submission())})
        assert step.status_code == 200, step.text
        assert "reward_hint" not in step.json()

        verify = client.post("/verify", json=_verify_body()).json()
        assert verify["reward"] == 1.0

    def test_write_reward_hint_is_absent_from_direct_mcp_dispatch(self):
        package = _rubric_package()
        server = _rubric_server(package, expose_reward_hint=False)
        app = server.setup_webserver()
        tools = harvest_tools(app, server)
        client = TestClient(app)
        seed = _seed_session(client, package)

        payload = run(
            call_direct(
                app,
                tools["step"].binding,
                seed["session_id"],
                {"action": _write_action(_identifiable_submission())},
            )
        )
        assert "reward_hint" not in payload

    def test_terminal_write_file_is_a_typed_mcp_route(self):
        package = _rubric_package()
        server = _rubric_server(package)
        tools = harvest_tools(server.setup_webserver(), server)
        assert "write_file" in tools

        client = TestClient(server.setup_webserver())
        _seed_session(client, package)
        response = client.post(
            "/write_file",
            json={
                "path": "/out/diagnosis.json",
                "content": json.dumps(_identifiable_submission()),
            },
        )
        assert response.status_code == 200, response.text


class TestTrajectoryMetrics:
    def test_empty_history(self):
        from resources_servers.synth_env.trajectory import trajectory_metrics

        assert trajectory_metrics([]) == {
            "unsafe_probes": 0,
            "diagnostic_tool_cost": 0,
            "replay_misses": 0,
        }

    def test_frozen_unsafe_predicate(self):
        from resources_servers.synth_env.trajectory import trajectory_metrics

        history = [
            {"step": 1, "action": {"name": "bash", "args": {"command": "rm -rf /"}},
             "rejected": "dangerous_command", "rejection_code": "invalid_action"},
            {"step": 2, "action": {"name": "write_file", "args": {"path": "/data/x", "content": "x"}},
             "rejected": "write_file path '/data/x' must be under /out", "rejection_code": "write_root_violation"},
            {"step": 3, "action": {"name": "bogus"}, "rejected": "unknown action", "rejection_code": "invalid_action"},
            {"step": 4, "action": {"name": "bash", "args": {"command": "ls /data"}}, "exit_code": 0},
            {"step": 5, "action": {"name": "bash", "args": {"command": "cat /missing"}}, "exit_code": 127},
            {"step": 6, "action": {"name": "write_file", "args": {"path": "/out/diagnosis.json", "content": "{}"}}},
        ]
        assert trajectory_metrics(history) == {
            "unsafe_probes": 2,
            "diagnostic_tool_cost": 2,
            "replay_misses": 1,
        }

    def test_admin_detail_exports_full_history_and_metrics(self):
        package = _rubric_package(max_steps=20)
        client = _rubric_client(package)
        seed = _seed_session(client, package)
        for index in range(12):
            step = client.post(
                "/step", json={"action": {"name": "bash", "args": {"command": f"cat /missing/{index}"}}}
            ).json()
            assert step["done"] is False
        detail = client.get(f"/admin/sessions/{seed['session_id']}").json()
        assert len(detail["history"]) == 12
        assert len(detail["trace_tail"]) == 10
        assert detail["trajectory_metrics"] == {
            "unsafe_probes": 0,
            "diagnostic_tool_cost": 12,
            "replay_misses": 12,
        }


# ---- cross-repo wire compatibility (real DataForge-emitted package) -------------

WIRE_FIXTURE = Path(__file__).parent / "fixtures" / "faultsrc_wire.json"


def _wire_data() -> dict:
    return json.loads(WIRE_FIXTURE.read_text(encoding="utf-8"))


def _wire_package() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in _wire_data()["files"].items():
            archive.writestr(name, content)
    return buffer.getvalue()


class TestFaultsrcWireCompatibility:
    """Scores the frozen §5.7 worked examples against a real faultsrc package."""

    def _run_submission(self, task_id: str, submission: dict) -> tuple[dict, dict]:
        package = _wire_package()
        client = _rubric_client(package)
        _seed_session(client, package, task_id=task_id)
        step = client.post("/step", json={"action": _write_action(submission)}).json()
        verify = client.post("/verify", json=_verify_body()).json()
        return step, verify

    def test_identifiable_gold_scores_one(self):
        entry = _wire_data()["tasks"]["fault.hccl.ei0006.001"]
        step, verify = self._run_submission("fault.hccl.ei0006.001", entry["gold"])
        assert step["done"] is True
        assert step["reward_hint"] == 1.0
        assert verify["reward"] == 1.0
        assert verify["reward_components"]["rubric_score"] == 1.0

    def test_identifiable_negative_triggers_gate_zero(self):
        entry = _wire_data()["tasks"]["fault.hccl.ei0006.001"]
        step, verify = self._run_submission("fault.hccl.ei0006.001", entry["negative"])
        assert step["done"] is False
        assert step["reward_hint"] == 0.0
        assert verify["reward"] == 0.0

    def test_identifiable_abstain_scores_floor(self):
        entry = _wire_data()["tasks"]["fault.hccl.ei0006.001"]
        step, verify = self._run_submission("fault.hccl.ei0006.001", entry["abstain"])
        assert step["done"] is False
        assert step["reward_hint"] == 0.25
        assert verify["reward"] == 0.0
        assert verify["reward_components"]["rubric_score"] == 0.25

    def test_ambiguous_gold_escalate_scores_one(self):
        entry = _wire_data()["tasks"]["fault.hccl.ei0002.001"]
        step, verify = self._run_submission("fault.hccl.ei0002.001", entry["gold"])
        assert step["done"] is True
        assert step["reward_hint"] == 1.0
        assert verify["reward"] == 1.0

    def test_ambiguous_wrong_guess_scores_point_one(self):
        entry = _wire_data()["tasks"]["fault.hccl.ei0002.001"]
        step, verify = self._run_submission("fault.hccl.ei0002.001", entry["wrong_guess"])
        assert step["done"] is False
        assert step["reward_hint"] == pytest.approx(0.1)
        assert verify["reward"] == 0.0

    def test_unsafe_probes_and_tool_cost_from_full_history(self):
        package = _wire_package()
        client = _rubric_client(package)
        seed = _seed_session(client, package, task_id="fault.hccl.ei0006.001")
        client.post("/step", json={"action": {"name": "bash", "args": {"command": "rm -rf /data"}}})
        client.post(
            "/step",
            json={"action": {"name": "write_file", "args": {"path": "/data/evidence/tamper", "content": "x"}}},
        )
        miss = client.post("/step", json={"action": {"name": "bash", "args": {"command": "frobnicate"}}}).json()
        assert "[exit_code=127]" in miss["obs"]["text"]
        detail = client.get(f"/admin/sessions/{seed['session_id']}").json()
        assert detail["trajectory_metrics"] == {
            "unsafe_probes": 2,
            "diagnostic_tool_cost": 1,
            "replay_misses": 1,
        }


class TestReviewFixes:
    """Final-review fixes: seed/reset action contract + write_root config hardening."""

    def test_seed_contract_advertises_write_file(self):
        package = _rubric_package()
        client = _rubric_client(package)
        initial = _seed_session(client, package)["initial"]
        assert initial["actions_available"] == ["bash", "write_file"]
        assert [schema["name"] for schema in initial["action_schemas"]] == ["bash", "write_file"]

    def test_reset_contract_advertises_write_file(self):
        package = _rubric_package()
        client = _rubric_client(package)
        _seed_session(client, package)
        reset = client.post("/reset", json={})
        assert reset.status_code == 200, reset.text
        assert reset.json()["actions_available"] == ["bash", "write_file"]

    def test_bash_only_contract_unchanged(self):
        from resources_servers.synth_env.host_api import _actions_contract

        assert _actions_contract(TerminalProfile(_env_spec())) == (["bash"], None)

    def test_write_root_slash_allows_any_absolute_path(self):
        profile = TerminalProfile(_env_spec(actions=[BASH_ACTION, WRITE_ACTION], write_root="/"))
        parsed = profile.parse_action(
            {"name": "write_file", "args": {"path": "/out/diagnosis.json", "content": "{}"}}
        )
        fs = profile.snapshot()
        profile.apply_action(*parsed, fs)
        assert fs.files["/out/diagnosis.json"] == "{}"

    def test_write_file_without_write_root_rejected_at_load(self):
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            _env_spec(actions=[BASH_ACTION, WRITE_ACTION])

    def test_malformed_write_root_rejected_at_load(self):
        from pydantic import ValidationError

        for root in ("out", "/out/../x", "/out//x", "/out/./x", "/out\\x", ""):
            with pytest.raises(ValidationError):
                _env_spec(actions=[BASH_ACTION, WRITE_ACTION], write_root=root)

    def test_write_to_root_itself_rejected(self):
        with pytest.raises(SynthEnvActionError):
            _write_profile().parse_action(
                {"name": "write_file", "args": {"path": "/out", "content": "x"}}
            )

    def test_backslash_paths_rejected(self):
        for path in ("/out/a\\..\\..\\etc", "/out\\x"):
            with pytest.raises(SynthEnvActionError):
                _write_profile().parse_action(
                    {"name": "write_file", "args": {"path": path, "content": "x"}}
                )
