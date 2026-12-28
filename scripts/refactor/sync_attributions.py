#!/usr/bin/env python3
"""Synchronize ATTRIBUTIONS.md package versions with uv.lock.

Package versions are derived from ``uv.lock``. Package inventory, license names,
project URLs, and license texts remain curated because the lock file does not
carry those fields. This script keeps the version-bearing parts deterministic
while preserving the human-reviewed legal text.
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path


SYNC_MARKER = (
    "<!-- ATTRIBUTIONS_VERSIONS: synchronized from uv.lock by "
    "scripts/refactor/sync_attributions.py -->"
)

TABLE_ROW_RE = re.compile(
    r"^(?P<prefix>\| \[(?P<label>[^\]]+)\]\(#[^)]+\) \| )"
    r"(?P<version>[^|]+?)"
    r"(?P<suffix> \| .*)$",
    re.MULTILINE,
)
HEADING_RE = re.compile(r"^### (?P<name>.+?)\s*$")
VERSION_LINE_RE = re.compile(
    r"^(?P<prefix>\s*-\s+\*\*Version:\*\*\s+)"
    r"(?P<version>\S+)"
    r"(?P<suffix>\s*)$"
)


@dataclass(frozen=True)
class VersionChange:
    name: str
    before: str
    after: str
    location: str


def normalize_name(value: str) -> str:
    return re.sub(r"[-_.]+", "-", value).strip().lower()


def load_lock_versions(path: Path) -> dict[str, str]:
    with path.open("rb") as handle:
        lock = tomllib.load(handle)
    versions: dict[str, str] = {}
    for package in lock.get("package", []):
        name = package.get("name")
        version = package.get("version")
        if isinstance(name, str) and isinstance(version, str):
            versions[normalize_name(name)] = version
    return versions


def sync_text(
    text: str, versions: dict[str, str], newline: str
) -> tuple[str, list[VersionChange], list[str]]:
    changes: list[VersionChange] = []
    unknown: list[str] = []

    def replace_table(match: re.Match[str]) -> str:
        name = normalize_name(match.group("label"))
        if name not in versions:
            unknown.append(match.group("label"))
            return match.group(0)
        before = match.group("version").strip()
        after = versions[name]
        if before != after:
            changes.append(VersionChange(name, before, after, "summary table"))
        return f"{match.group('prefix')}{after}{match.group('suffix')}"

    updated = TABLE_ROW_RE.sub(replace_table, text)
    lines = updated.splitlines(keepends=True)
    current_heading: str | None = None

    for index, line in enumerate(lines):
        body = line.rstrip("\r\n")
        newline = line[len(body) :]
        heading = HEADING_RE.match(body)
        if heading:
            current_heading = normalize_name(heading.group("name"))
            continue
        if current_heading is None:
            continue
        version_match = VERSION_LINE_RE.match(body)
        if version_match is None:
            continue
        target = versions.get(current_heading)
        if target is None:
            continue
        before = version_match.group("version")
        if before != target:
            changes.append(
                VersionChange(current_heading, before, target, "license section")
            )
        lines[index] = (
            f"{version_match.group('prefix')}{target}{version_match.group('suffix')}"
            f"{newline}"
        )

    updated = "".join(lines)
    if SYNC_MARKER not in updated:
        rows = updated.splitlines(keepends=True)
        rows.insert(1, f"{newline}{SYNC_MARKER}{newline}")
        updated = "".join(rows)

    return updated, changes, sorted(set(unknown))


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=Path("uv.lock"))
    parser.add_argument("--attributions", type=Path, default=Path("ATTRIBUTIONS.md"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--write",
        action="store_true",
        help="Rewrite ATTRIBUTIONS.md instead of checking it.",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="Fail if ATTRIBUTIONS.md is out of sync (default).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail when an attributed package is absent from uv.lock.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    versions = load_lock_versions(args.lock)
    raw = args.attributions.read_bytes()
    original = raw.decode("utf-8")
    newline = "\r\n" if b"\r\n" in raw else "\n"
    updated, changes, unknown = sync_text(original, versions, newline)

    if unknown and (args.write or args.strict):
        print(
            "Attribution entries absent from uv.lock: " + ", ".join(unknown),
            file=sys.stderr,
        )
    if unknown and args.strict:
        return 1

    if args.write:
        args.attributions.write_bytes(updated.encode("utf-8"))
        print(f"Updated {args.attributions} ({len(changes)} version fields).")
        for change in changes:
            print(f"  {change.name}: {change.before} -> {change.after} ({change.location})")
        return 0

    if updated != original:
        print(
            f"{args.attributions} is out of sync with {args.lock}. "
            "Run this script with --write.",
            file=sys.stderr,
        )
        for change in changes:
            print(
                f"  {change.name}: {change.before} -> {change.after} ({change.location})",
                file=sys.stderr,
            )
        return 1

    print(f"{args.attributions} is in sync with {args.lock}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
