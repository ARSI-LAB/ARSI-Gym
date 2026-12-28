import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from responses_api_agents.dsh_agent.app import candidate_from_body
from responses_api_agents.dsh_agent.candidate import DshCandidateError, DshCandidateInstaller


DIGEST = "sha256:" + "a" * 64


def _host_home(tmp_path: Path) -> Path:
    home = tmp_path / "host-dsh"
    profile = home / "profiles" / "headless"
    (profile / "node_modules" / "@host").mkdir(parents=True)
    (profile / "node_modules" / "@host" / "base").mkdir()
    (profile / "node_modules" / "plain").mkdir()
    (profile / "settings.yaml").write_text("model:\n  name: host\n", encoding="utf-8")
    (profile / "cordis.patch.yml").write_text(
        yaml.safe_dump([{"id": "host", "config": {"provider": "host"}}]), encoding="utf-8"
    )
    return home


def _candidate(tmp_path: Path, *, kind: str = "dsh-agent-bundle", marker: str = "candidate") -> Path:
    candidate = tmp_path / f"candidate-{marker}"
    plugin = candidate / "plugins" / "fixture"
    plugin.mkdir(parents=True)
    (candidate / "bundle.yaml").write_text(
        f"schemaVersion: 1\nname: fixture\nkind: {kind}\nplugins:\n  - path: plugins/fixture\n",
        encoding="utf-8",
    )
    (plugin / "package.json").write_text(json.dumps({"name": "@candidate/plugin"}), encoding="utf-8")
    (plugin / "cordis.patch.yml").write_text(
        yaml.safe_dump([{"insert": [{"id": marker, "name": "@candidate/plugin"}]}]),
        encoding="utf-8",
    )
    return candidate


def test_candidate_from_body_reads_the_per_evaluation_identity() -> None:
    fields = {
        "candidate_id": "candidate:a",
        "candidate_dir": "/tmp/candidate",
        "candidate_digest": DIGEST,
        "candidate_kind": "dsh-agent-bundle",
    }
    assert candidate_from_body(SimpleNamespace(agent_candidate=fields)) == fields
    assert candidate_from_body(SimpleNamespace()) is None
    with pytest.raises(RuntimeError, match="candidate_dir"):
        candidate_from_body({"agent_candidate": {"candidate_id": "candidate:a"}})


def test_installer_builds_an_isolated_candidate_home(tmp_path: Path) -> None:
    candidate = _candidate(tmp_path)
    installer = DshCandidateInstaller(_host_home(tmp_path), None, tmp_path / "runs", profile="headless")

    home = installer.ensure(
        candidate,
        candidate_id="candidate:a",
        candidate_digest=DIGEST,
        candidate_kind="dsh-agent-bundle",
    )

    profile = home / "profiles" / "headless"
    assert (profile / "settings.yaml").read_text(encoding="utf-8") == "model:\n  name: host\n"
    assert (profile / "node_modules" / "@host" / "base").resolve() == (
        tmp_path / "host-dsh" / "profiles" / "headless" / "node_modules" / "@host" / "base"
    )
    assert (profile / "node_modules" / "plain").resolve() == (
        tmp_path / "host-dsh" / "profiles" / "headless" / "node_modules" / "plain"
    )
    plugin_link = profile / "node_modules" / "@candidate" / "plugin"
    assert plugin_link.resolve() == (tmp_path / "runs" / "candidates" / ("a" * 64) / "plugins" / "fixture").resolve()
    assert yaml.safe_load((profile / "cordis.patch.yml").read_text(encoding="utf-8")) == [
        {"id": "host", "config": {"provider": "host"}},
        {"insert": [{"id": "candidate", "name": "@candidate/plugin"}]},
    ]
    assert json.loads((profile / ".rsi-gym-install.json").read_text(encoding="utf-8")) == {
        "candidate_id": "candidate:a",
        "candidate_digest": DIGEST,
        "bundle_kind": "dsh-agent-bundle",
    }
    assert (
        installer.ensure(
            candidate,
            candidate_id="candidate:a",
            candidate_digest=DIGEST,
            candidate_kind="dsh-agent-bundle",
        )
        == home
    )


def test_installer_rejects_kind_mismatch_and_unsupported_kind(tmp_path: Path) -> None:
    installer = DshCandidateInstaller(_host_home(tmp_path), None, tmp_path / "runs")
    candidate = _candidate(tmp_path, kind="pi-agent-bundle")
    with pytest.raises(DshCandidateError, match="kind mismatch"):
        installer.ensure(
            candidate,
            candidate_id="candidate:a",
            candidate_digest=DIGEST,
            candidate_kind="dsh-agent-bundle",
        )
    with pytest.raises(DshCandidateError, match="unsupported DSH AgentBundle kind"):
        installer.ensure(
            candidate,
            candidate_id="candidate:a",
            candidate_digest=DIGEST,
            candidate_kind="pi-agent-bundle",
        )


def test_installer_separates_candidate_ids_with_the_same_content_digest(tmp_path: Path) -> None:
    candidate = _candidate(tmp_path)
    installer = DshCandidateInstaller(_host_home(tmp_path), None, tmp_path / "runs")
    first = installer.ensure(
        candidate,
        candidate_id="candidate:a",
        candidate_digest=DIGEST,
        candidate_kind="dsh-agent-bundle",
    )
    second = installer.ensure(
        candidate,
        candidate_id="candidate:b",
        candidate_digest=DIGEST,
        candidate_kind="dsh-agent-bundle",
    )
    assert first != second
    assert (
        json.loads((second / "profiles" / "headless" / ".rsi-gym-install.json").read_text(encoding="utf-8"))[
            "candidate_id"
        ]
        == "candidate:b"
    )
