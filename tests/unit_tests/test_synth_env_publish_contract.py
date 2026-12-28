# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cross-repo readiness checks for DataForge-generated Gym benchmarks."""

import hashlib
import importlib.util
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest


GYM_ROOT = Path(__file__).resolve().parents[2]
DATA_FORGE_ROOT = Path(__file__).resolve().parents[2].parent / "AscendAgent-DataDesigner"
GYM_CONTRACT_PATH = DATA_FORGE_ROOT / "data_designer" / "pipelines" / "envsynth" / "gym_contract.py"
WIRE_FIXTURE = GYM_ROOT / "tests" / "unit_tests" / "fixtures" / "faultsrc_wire.json"
PUBLIC_REF_ID = "faultsrc-public-contract"


def _load_gym_contract():
    spec = importlib.util.spec_from_file_location("dataforge_gym_contract", GYM_CONTRACT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _faultsrc_public_package(contract) -> tuple[list[dict], dict[str, bytes]]:
    wire = json.loads(WIRE_FIXTURE.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in wire["files"]["tasks.jsonl"].splitlines() if line.strip()]
    for row in rows:
        row["goal"] = row["goal"].replace("/data/", "evidence/").replace("/out/", "")
        verifier = row["success_check"]["verifier_spec"]
        verifier["kind"] = "answer_rubric"
        payload = verifier["payload"]
        payload.pop("path", None)
        for field in payload["fields"].values():
            field.pop("reference", None)

    task_ids = [row["task_id"] for row in rows]
    files = {
        "fs/snapshot.jsonl": b'{"content":"evidence","path":"evidence/README.md"}\n',
        "audit/split_plan.json": (
            json.dumps(
                {
                    "search_train": task_ids,
                    "validation": [],
                    "holdout": [],
                    "views": {"ood_probe": [], "non_ood_holdout": []},
                },
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8"),
        "audit/manifest.json": (
            json.dumps(
                {
                    "schema_version": "gym-env-package-v1",
                    "ref_id": PUBLIC_REF_ID,
                    "generator": {"name": "faultsrc-test", "code_hash": "a" * 64, "seed": 42},
                    "clock": None,
                    "task_count": len(rows),
                },
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8"),
    }
    base_fingerprint = contract.compute_fingerprint(PUBLIC_REF_ID, 1, "neutral", files)
    files["audit/task_metadata.json"] = (
        json.dumps(
            {
                "schema_version": contract.TASK_METADATA_SCHEMA_VERSION,
                "fingerprint_scope": contract.TASK_METADATA_FINGERPRINT_SCOPE,
                "package_fingerprint": base_fingerprint,
                "tasks": {
                    task_id: {"family": "faultsrc-test", "evidence_grade": "source-anchored"} for task_id in task_ids
                },
            },
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")
    fingerprint = contract.compute_fingerprint(PUBLIC_REF_ID, 1, "neutral", files)
    for row in rows:
        row["env_release"] = {"ref_id": PUBLIC_REF_ID, "fingerprint": fingerprint}
    tasks_bytes = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode("utf-8")
    files["tasks.jsonl"] = tasks_bytes
    files["manifest.json"] = (
        json.dumps(
            {
                "ref_id": PUBLIC_REF_ID,
                "version": 1,
                "profile": "neutral",
                "result_contract": contract.FAULTSRC_RESULT_CONTRACT,
                "fingerprint": fingerprint,
                "tasks_sha256": hashlib.sha256(tasks_bytes).hexdigest(),
            },
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")
    return rows, files


@pytest.mark.skipif(
    not GYM_CONTRACT_PATH.is_file(),
    reason="requires adjacent AscendAgent-DataDesigner checkout",
)
def test_current_publish_template_accepts_faultsrc_abstain_and_gate(tmp_path):
    contract = _load_gym_contract()
    rows, package_files = _faultsrc_public_package(contract)

    payloads = [
        row["success_check"]["verifier_spec"]["payload"]
        for row in rows
        if row["success_check"]["verifier_spec"]["kind"] == "answer_rubric"
    ]
    assert any("abstain" in payload and "gate" in payload for payload in payloads)

    benchmark_dir = tmp_path / "benchmark"
    assets_dir = benchmark_dir / "assets"
    assets_dir.mkdir(parents=True)
    with zipfile.ZipFile(assets_dir / "faultsrc.zip", "w") as archive:
        for member, content in package_files.items():
            archive.writestr(member, content)

    prepare_path = benchmark_dir / "prepare.py"
    prepare_path.write_bytes(
        contract.prepare_script(
            "synth-ascend-fault-diagnosis",
            zip_name="faultsrc.zip",
            data_name="synth-ascend-fault-diagnosis.jsonl",
        )
    )
    result = subprocess.run(
        [sys.executable, str(prepare_path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    output_path = benchmark_dir / "data" / "synth-ascend-fault-diagnosis.jsonl"
    materialized = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines() if line]
    expected = [{**row, "responses_create_params": {"input": row["goal"]}} for row in rows]
    assert materialized == expected
