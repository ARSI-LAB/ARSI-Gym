"""Install a materialized DSH AgentBundle into an isolated DSH home."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

import yaml


DSH_AGENT_BUNDLE_KIND = "dsh-agent-bundle"
_PACKAGE_NAME = re.compile(r"^(?:@[A-Za-z0-9._-]+/)?[A-Za-z0-9._-]+$")
_PROFILE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")


class DshCandidateError(RuntimeError):
    """A candidate bundle cannot be installed into DSH."""


class DshCandidateInstaller:
    """Materialize one AgentBundle and build a run-local DSH profile for it."""

    def __init__(
        self,
        host_home: Path,
        base_patch: Optional[Path],
        run_root: Path,
        profile: str = "headless",
    ) -> None:
        if not _PROFILE_NAME.fullmatch(profile):
            raise DshCandidateError(f"invalid DSH profile name: {profile!r}")
        self.host_home = Path(host_home).expanduser().resolve(strict=False)
        self.host_profile = self.host_home / "profiles" / profile
        self.base_patch = Path(base_patch).expanduser().resolve(strict=False) if base_patch is not None else None
        self.run_root = Path(run_root).expanduser().resolve(strict=False)
        self.profile = profile

    def ensure(
        self,
        candidate_dir: Path,
        *,
        candidate_id: str,
        candidate_digest: str,
        candidate_kind: str,
    ) -> Path:
        """Return a run-local DSH home containing exactly this candidate."""
        if candidate_kind != DSH_AGENT_BUNDLE_KIND:
            raise DshCandidateError(f"unsupported DSH AgentBundle kind: {candidate_kind!r}")
        if not candidate_id:
            raise DshCandidateError("candidate_id is required to install a DSH AgentBundle")
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", candidate_digest):
            raise DshCandidateError(f"invalid candidate digest: {candidate_digest!r}")
        if not self.host_profile.is_dir():
            raise DshCandidateError(f"host DSH profile does not exist: {self.host_profile}")

        source = Path(candidate_dir).expanduser().resolve(strict=True)
        if not source.is_dir():
            raise DshCandidateError(f"candidate directory does not exist: {source}")
        self._require_bundle_kind(source, candidate_kind)

        digest_name = candidate_digest.removeprefix("sha256:")
        materialized = self.run_root / "candidates" / digest_name
        self._materialize(source, materialized, candidate_kind)

        identity = hashlib.sha256(f"{candidate_id}\0{candidate_digest}\0{candidate_kind}".encode("utf-8")).hexdigest()[
            :24
        ]
        home = self.run_root / "homes" / identity
        if self._is_ready(home, candidate_id, candidate_digest, candidate_kind):
            return home

        homes_root = home.parent
        homes_root.mkdir(parents=True, exist_ok=True)
        staging = homes_root / f".{identity}.staging-{os.getpid()}-{uuid4().hex[:8]}"
        try:
            self._build_home(
                materialized,
                staging,
                candidate_id=candidate_id,
                candidate_digest=candidate_digest,
                candidate_kind=candidate_kind,
            )
            if home.exists() or home.is_symlink():
                _remove(home)
            os.replace(staging, home)
        except Exception:
            _remove(staging)
            raise
        return home

    def _materialize(self, source: Path, target: Path, candidate_kind: str) -> None:
        if target.is_dir():
            self._require_bundle_kind(target, candidate_kind)
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = target.parent / f".{target.name}.staging-{os.getpid()}-{uuid4().hex[:8]}"
        try:
            shutil.copytree(source, staging)
            if target.exists() or target.is_symlink():
                _remove(target)
            os.replace(staging, target)
        except Exception:
            _remove(staging)
            raise

    def _build_home(
        self,
        materialized: Path,
        staging: Path,
        *,
        candidate_id: str,
        candidate_digest: str,
        candidate_kind: str,
    ) -> None:
        bundle = _read_bundle(materialized)
        profile = staging / "profiles" / self.profile
        profile.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            self.host_profile,
            profile,
            symlinks=True,
            ignore=shutil.ignore_patterns("node_modules", ".rsi-gym-install.json"),
        )

        modules = profile / "node_modules"
        modules.mkdir(parents=True, exist_ok=True)
        _link_entries(self.host_profile / "node_modules", modules)
        for plugin in bundle.plugins:
            name = _package_name(plugin)
            _replace_symlink(plugin, modules.joinpath(*name.split("/")))

        base = self._base_patch()
        patch = [*base, *bundle.patch]
        (profile / "cordis.patch.yml").write_text(
            json.dumps(patch, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        install_record = profile / ".rsi-gym-install.json"
        install_record.write_text(
            json.dumps(
                {
                    "candidate_id": candidate_id,
                    "candidate_digest": candidate_digest,
                    "bundle_kind": candidate_kind,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        install_record.chmod(0o600)
        (staging / ".rsi-gym-candidate-ready").write_text(candidate_digest + "\n", encoding="utf-8")

    def _base_patch(self) -> list[Any]:
        path = self.base_patch
        if path is None:
            default = self.host_profile / "cordis.patch.yml"
            if not default.is_file():
                return []
            path = default
        return _yaml_list(path)

    @staticmethod
    def _require_bundle_kind(root: Path, expected: str) -> None:
        bundle_path = root / "bundle.yaml"
        try:
            raw = yaml.safe_load(bundle_path.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise DshCandidateError(f"candidate is missing bundle.yaml: {bundle_path}") from error
        except (OSError, yaml.YAMLError) as error:
            raise DshCandidateError(f"candidate bundle.yaml is unreadable: {bundle_path}: {error}") from error
        if not isinstance(raw, dict):
            raise DshCandidateError(f"candidate bundle.yaml is not an object: {bundle_path}")
        actual = raw.get("kind")
        if actual != expected:
            raise DshCandidateError(f"candidate bundle kind mismatch: bundle.yaml={actual!r}, request={expected!r}")

    def _is_ready(self, home: Path, candidate_id: str, candidate_digest: str, candidate_kind: str) -> bool:
        if not (home / ".rsi-gym-candidate-ready").is_file():
            return False
        try:
            record = json.loads(
                (home / "profiles" / self.profile / ".rsi-gym-install.json").read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            return False
        return (
            isinstance(record, dict)
            and record.get("candidate_id") == candidate_id
            and record.get("candidate_digest") == candidate_digest
            and record.get("bundle_kind") == candidate_kind
        )


def _read_bundle(root: Path) -> "_Bundle":
    DshCandidateInstaller._require_bundle_kind(root, DSH_AGENT_BUNDLE_KIND)
    raw = yaml.safe_load((root / "bundle.yaml").read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise AssertionError()
    entries = raw.get("plugins", [])
    if not isinstance(entries, list):
        raise DshCandidateError(f"{root / 'bundle.yaml'}.plugins: expected array")
    plugins: list[Path] = []
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise DshCandidateError(f"{root / 'bundle.yaml'}.plugins[]: expected object with path")
        plugins.append(_inside(root, entry["path"]))

    root_patch = root / "cordis.patch.yml"
    if root_patch.is_file():
        patch = _yaml_list(root_patch)
    else:
        patch = []
        for plugin in plugins:
            plugin_patch = plugin / "cordis.patch.yml"
            if plugin_patch.is_file():
                patch.extend(_yaml_list(plugin_patch))
    return _Bundle(plugins=plugins, patch=patch)


class _Bundle:
    def __init__(self, plugins: list[Path], patch: list[Any]) -> None:
        self.plugins = plugins
        self.patch = patch


def _yaml_list(path: Path) -> list[Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise DshCandidateError(f"patch file is unreadable: {path}: {error}") from error
    if value is None:
        return []
    if not isinstance(value, list):
        raise DshCandidateError(f"patch file must contain a list: {path}")
    return value


def _inside(root: Path, relative: str) -> Path:
    candidate = (root / relative).resolve(strict=False)
    if candidate != root and root not in candidate.parents:
        raise DshCandidateError(f"bundle path escapes its root: {relative!r}")
    if not candidate.is_dir():
        raise DshCandidateError(f"bundle plugin directory does not exist: {candidate}")
    return candidate


def _package_name(plugin: Path) -> str:
    manifest_path = plugin / "package.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DshCandidateError(f"plugin package.json is unreadable: {manifest_path}: {error}") from error
    if not isinstance(manifest, dict):
        raise DshCandidateError(f"plugin package.json is not an object: {manifest_path}")
    name = manifest.get("name")
    if not isinstance(name, str) or not _PACKAGE_NAME.fullmatch(name):
        raise DshCandidateError(f"plugin package has an invalid name: {name!r}")
    return name


def _link_entries(source: Path, destination: Path) -> None:
    if not source.is_dir():
        return
    for entry in source.iterdir():
        if entry.name.startswith("@") and entry.is_dir():
            scope = destination / entry.name
            scope.mkdir(parents=True, exist_ok=True)
            for child in entry.iterdir():
                _replace_symlink(child, scope / child.name)
            continue
        _replace_symlink(entry, destination / entry.name)


def _replace_symlink(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        _remove(destination)
    os.symlink(source.resolve(strict=True), destination, target_is_directory=True)


def _remove(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.is_dir():
        shutil.rmtree(path)
