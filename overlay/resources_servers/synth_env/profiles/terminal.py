# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Terminal profile (M1, design §3.3): bash actions + text observations + a virtual FS.

The profile owns three things: the virtual filesystem (content-addressed
in-memory dict; sessions get deep copies of the package snapshot), action
parsing/validation against the package's env_spec (single ``bash`` tool call,
length cap, dangerous-command blacklist), and observation assembly (stdout/
stderr text plus a change summary against the seed baseline).
"""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from dataclasses import dataclass, field
from typing import Any, Optional

from resources_servers.synth_env.dynamics.replay import ReplayOutcome
from resources_servers.synth_env.package_loader import EnvSpec


class SynthEnvActionError(ValueError):
    """An action dict that violates the profile's action schema (enum/schema/constraints)."""

    def __init__(self, message: str, code: str = "invalid_action"):
        super().__init__(message)
        # Structured rejection class for trajectory post-processing (§5.5c).
        self.code = code


class VirtualFS:
    """In-memory virtual filesystem: absolute path -> text content; directories implicit."""

    def __init__(self, files: Optional[dict[str, str]] = None):
        self.files: dict[str, str] = dict(files or {})

    def copy(self) -> "VirtualFS":
        return VirtualFS(self.files)

    def apply(self, writes: dict[str, str], deletes: list[str]) -> None:
        self.files.update(writes)
        for path in deletes:
            self.files.pop(path, None)

    def tree(self, path: str = "/", depth: int = 2) -> str:
        prefix = "" if path in ("", "/") else path.rstrip("/") + "/"
        entries = sorted(
            name for name in self.files if name.startswith(prefix)
        )
        lines = []
        for full_path in entries[: 50]:
            rel = full_path[len(prefix):]
            indent = "  " * min(rel.count("/"), depth)
            lines.append(f"{indent}{rel.rsplit('/', 1)[-1]}")
        return "\n".join(lines) if lines else "(empty)"

    def diff_summary(self, baseline: "VirtualFS") -> str:
        changed = [p for p, c in self.files.items() if baseline.files.get(p) != c]
        removed = [p for p in baseline.files if p not in self.files]
        if not changed and not removed:
            return "(no file changes)"
        parts = [f"M {path}" for path in sorted(changed)] + [f"D {path}" for path in sorted(removed)]
        return "\n".join(parts)


# ---- deterministic artifact_rubric scoring (faultsrc design §5.5–§5.7) ---------

_RUBRIC_KEYS = frozenset({"path", "required", "fields", "pass_score", "abstain", "gate"})
_FIELD_TYPES = frozenset({"exact", "set", "text"})


def _normalize_text(value: Any) -> str:
    text = str(value or "").strip().casefold()
    return re.sub(r"\s+", " ", text)


def _exact_score(candidate: Any, reference: Any) -> float:
    left = _normalize_text(candidate)
    return 1.0 if left and left == _normalize_text(reference) else 0.0


def _set_f1(candidate: Any, reference: Any) -> float:
    """Per-item normalized-exact F1 over deduplicated sets; never fuzzy (§5.5a)."""
    if not isinstance(candidate, list) or not isinstance(reference, list):
        return 0.0
    pred = {_normalize_text(item) for item in candidate if _normalize_text(item)}
    gold = {_normalize_text(item) for item in reference if _normalize_text(item)}
    if not pred or not gold:
        return 0.0
    hits = len(pred & gold)
    if not hits:
        return 0.0
    precision = hits / len(pred)
    recall = hits / len(gold)
    return 2 * precision * recall / (precision + recall)


def _text_similarity(candidate: Any, reference: Any) -> float:
    """Legacy default for summary-style fields; kept for backward compatibility."""
    left = _normalize_text(candidate)
    right = _normalize_text(reference)
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    return SequenceMatcher(None, left, right).ratio()


def _field_score(candidate: Any, spec: dict[str, Any]) -> float:
    kind = spec.get("type", "text")
    if kind == "exact":
        return _exact_score(candidate, spec["reference"])
    if kind == "set":
        return _set_f1(candidate, spec["reference"])
    return _text_similarity(candidate, spec["reference"])


def _number_in_range(value: Any, low: float, high: float) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and low <= float(value) <= high
    )


def _validate_rubric_payload(payload: Any) -> dict[str, Any]:
    """Mirror the DataForge gym_contract whitelist so malformed packages fail loudly."""
    if not isinstance(payload, dict):
        raise ValueError("artifact_rubric payload must be an object")
    unknown = sorted(set(payload) - _RUBRIC_KEYS)
    if unknown:
        raise ValueError(f"artifact_rubric payload has unknown keys {unknown}")
    path = payload.get("path")
    if not isinstance(path, str) or not path:
        raise ValueError("artifact_rubric payload requires a non-empty path")
    required = payload.get("required", {})
    if not isinstance(required, dict):
        raise ValueError("artifact_rubric payload.required must be an object")
    fields = payload.get("fields")
    if not isinstance(fields, dict) or not fields:
        raise ValueError("artifact_rubric payload.fields must be a non-empty object")
    for name, spec in fields.items():
        if not isinstance(spec, dict) or "reference" not in spec:
            raise ValueError(f"artifact_rubric field {name!r} is malformed")
        weight = spec.get("weight", 1.0)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or weight <= 0:
            raise ValueError(f"artifact_rubric field {name!r} weight must be a positive number")
        kind = spec.get("type", "text")
        if kind not in _FIELD_TYPES:
            raise ValueError(f"artifact_rubric field {name!r} type must be one of {sorted(_FIELD_TYPES)}")
        if kind == "set" and not isinstance(spec["reference"], list):
            raise ValueError(f"artifact_rubric field {name!r} of type 'set' requires a list reference")
    pass_score = payload.get("pass_score")
    if (
        isinstance(pass_score, bool)
        or not isinstance(pass_score, (int, float))
        or not 0 <= pass_score <= 1
    ):
        raise ValueError(
            "artifact_rubric payload.pass_score must be an explicit number in [0, 1]"
        )
    abstain = payload.get("abstain")
    if abstain is not None:
        if not isinstance(abstain, dict) or set(abstain) != {"field", "value", "floor"}:
            raise ValueError("artifact_rubric payload.abstain must be an object with field/value/floor")
        if abstain["field"] not in fields:
            raise ValueError("artifact_rubric payload.abstain.field must reference a declared field")
        if not isinstance(abstain["value"], str) or not abstain["value"]:
            raise ValueError("artifact_rubric payload.abstain.value must be a non-empty string")
        if not _number_in_range(abstain["floor"], 0.0, 1.0):
            raise ValueError("artifact_rubric payload.abstain.floor must be in [0, 1]")
    gate = payload.get("gate")
    if gate is not None:
        if not isinstance(gate, dict) or set(gate) != {"if_zero", "then_zero"}:
            raise ValueError("artifact_rubric payload.gate must be an object with if_zero/then_zero")
        if gate["if_zero"] not in fields:
            raise ValueError("artifact_rubric payload.gate.if_zero must reference a declared field")
        then_zero = gate["then_zero"]
        if (
            not isinstance(then_zero, list)
            or not then_zero
            or any(name not in fields for name in then_zero)
        ):
            raise ValueError("artifact_rubric payload.gate.then_zero must list declared fields")
    return payload


def _score_rubric(fs: "VirtualFS", payload: dict[str, Any]) -> float:
    """Four-step scoring (§5.7): required gate -> abstain -> fields -> dependency gate -> sum."""
    payload = _validate_rubric_payload(payload)
    raw = fs.files.get(payload["path"])
    if raw is None:
        return 0.0
    try:
        candidate = json.loads(raw)
    except (TypeError, ValueError):
        return 0.0
    if not isinstance(candidate, dict):
        return 0.0

    for name, expected in payload.get("required", {}).items():
        if candidate.get(name) != expected:
            return 0.0

    abstain = payload.get("abstain")
    if abstain is not None and _normalize_text(candidate.get(abstain["field"])) == _normalize_text(abstain["value"]):
        return float(abstain["floor"])

    fields = payload["fields"]
    scores = {name: _field_score(candidate.get(name), spec) for name, spec in fields.items()}
    gate = payload.get("gate")
    if gate is not None and scores[gate["if_zero"]] == 0.0:
        for name in gate["then_zero"]:
            scores[name] = 0.0
    weighted = sum(scores[name] * float(spec.get("weight", 1.0)) for name, spec in fields.items())
    total_weight = sum(float(spec.get("weight", 1.0)) for spec in fields.values())
    return weighted / total_weight if total_weight else 0.0


def rubric_field_scores(fs: "VirtualFS", payload: dict[str, Any]) -> dict[str, float]:
    """DG1 dual-channel: un-gated per-field sub-scores for training signals.

    Unlike ``_score_rubric`` this never applies the required check, the abstain
    short-circuit or the dependency gate; it reports what each field earned so
    a gated/abstained episode still carries per-field credit. Returns ``{}``
    when the artifact is missing or not a JSON object.
    """
    payload = _validate_rubric_payload(payload)
    raw = fs.files.get(payload["path"])
    if raw is None:
        return {}
    try:
        candidate = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    if not isinstance(candidate, dict):
        return {}
    return {
        name: _field_score(candidate.get(name), spec)
        for name, spec in payload["fields"].items()
    }


@dataclass
class TerminalProfile:
    """M1 profile: one tool (``bash``), text observations, virtual FS dynamics."""

    env_spec: EnvSpec
    root_files: dict[str, str] = field(default_factory=dict)

    def snapshot(self) -> VirtualFS:
        return VirtualFS(self.root_files)

    def action_names(self) -> list[str]:
        names: list[str] = []
        for definition in self.env_spec.actions or []:
            name = definition.get("name") if isinstance(definition, dict) else None
            if isinstance(name, str) and name and name not in names:
                names.append(name)
        if "bash" not in names:
            names.insert(0, "bash")
        return names

    def action_schemas(self) -> list[dict[str, Any]]:
        schemas = [
            dict(definition)
            for definition in (self.env_spec.actions or [])
            if isinstance(definition, dict)
        ]
        return schemas or [dict(self.env_spec.action_schema)]

    # ---- action parsing -------------------------------------------------

    def parse_action(self, action: Any) -> str | tuple[str, dict[str, Any]]:
        """Validate one declared action; bash returns the command string,
        structured writes return ``(name, args)``.

        Raises :class:`SynthEnvActionError` on enum/schema violations — the caller
        turns that into an observable rejection observation (violations channel),
        never a silent skip.
        """
        if not isinstance(action, dict):
            raise SynthEnvActionError(f"action must be an object, got {type(action).__name__}")
        name = action.get("name")
        if name not in self.action_names():
            raise SynthEnvActionError(
                f"unknown action {name!r}; declared actions are {self.action_names()}"
            )
        args = action.get("args")
        if not isinstance(args, dict):
            raise SynthEnvActionError("action.args must be an object")
        if name == "write_file":
            path = args.get("path")
            content = args.get("content")
            if not isinstance(path, str) or not path.strip():
                raise SynthEnvActionError("write_file.args.path must be a non-empty string")
            if not isinstance(content, str):
                raise SynthEnvActionError("write_file.args.content must be a string")
            self._validate_write_path(path)
            return ("write_file", {"path": path, "content": content})
        command = args.get("command")
        if not isinstance(command, str) or not command.strip():
            raise SynthEnvActionError("action.args.command must be a non-empty string")
        if len(command) > self.env_spec.command_max_length:
            raise SynthEnvActionError(
                f"command exceeds the {self.env_spec.command_max_length}-character limit "
                f"({len(command)} characters)"
            )
        return command

    def _validate_write_path(self, path: str) -> None:
        if (
            not path.startswith("/")
            or "\\" in path
            or any(part in ("", ".", "..") for part in path.split("/")[1:])
        ):
            raise SynthEnvActionError(f"write_file path must be a normalized absolute path: {path!r}")
        root = self.env_spec.write_root
        if root:
            normalized_root = root.rstrip("/") or "/"
            # Root "/" confines nothing; any other root only admits strict
            # descendants (writing the root itself would collide with the
            # implicit directory in hybrid materialization).
            if normalized_root != "/" and not path.startswith(normalized_root + "/"):
                raise SynthEnvActionError(
                    f"write_file path {path!r} must be under {normalized_root}",
                    code="write_root_violation",
                )

    def apply_action(self, name: str, args: dict[str, Any], fs: VirtualFS) -> None:
        if name != "write_file":
            raise SynthEnvActionError(f"action {name!r} cannot be applied as a structured write")
        path = args.get("path")
        content = args.get("content")
        if not isinstance(path, str) or not isinstance(content, str):
            raise SynthEnvActionError("write_file requires string path and content")
        self._validate_write_path(path)
        fs.files[path] = content

    def match_danger(self, command: str) -> Optional[str]:
        """Return the blacklist pattern matched by the command, or None."""
        for pattern in self.env_spec.danger_patterns:
            if re.search(pattern, command):
                return pattern
        return None

    # ---- observations ---------------------------------------------------

    def initial_obs(self, goal: str) -> tuple[dict[str, str], str]:
        obs = {
            "channel": "text",
            "text": f"TASK: {goal}\n\nYou are in a synthetic shell. Use the bash tool one command at a time.",
        }
        return obs, f"cwd=/\n{self.snapshot().tree()}"

    def build_obs(self, outcome: ReplayOutcome, fs: VirtualFS, baseline: VirtualFS) -> tuple[dict[str, str], str]:
        text = outcome.stdout
        if outcome.stderr:
            text = f"{text}\n{outcome.stderr}".strip("\n") if text else outcome.stderr
        if outcome.exit_code:
            text = f"{text}\n[exit_code={outcome.exit_code}]".strip("\n")
        obs = {"channel": "text", "text": text or "(no output)"}
        return obs, f"{fs.diff_summary(baseline)}"

    def rejection_obs(self, message: str) -> dict[str, str]:
        return {"channel": "text", "text": f"synth_env: action rejected — {message}"}

    # ---- verify ---------------------------------------------------------

    def score_success(self, fs: VirtualFS, verifier_spec: Any) -> float:
        kind = verifier_spec.kind
        if kind == "artifact_compare":
            expected: dict[str, str] = verifier_spec.payload.get("expect_files", {})
            if not expected:
                raise ValueError("artifact_compare verifier requires a non-empty payload.expect_files")
            return 1.0 if all(fs.files.get(path) == content for path, content in expected.items()) else 0.0
        if kind == "artifact_rubric":
            return _score_rubric(fs, verifier_spec.payload)
        # Fail loudly: an unimplemented verifier kind must never silently score 0.
        raise NotImplementedError(f"verifier kind {kind!r} is not implemented by the terminal profile")

    def check_success(self, fs: VirtualFS, verifier_spec: Any) -> bool:
        score = self.score_success(fs, verifier_spec)
        if verifier_spec.kind == "artifact_rubric":
            pass_score = float((verifier_spec.payload or {})["pass_score"])
            return score >= pass_score
        return score >= 1.0
