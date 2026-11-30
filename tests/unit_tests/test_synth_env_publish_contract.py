# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cross-repo readiness checks for DataForge-generated Gym benchmarks."""

import importlib.util
import json
import subprocess
import sys
import zipfile
from pathlib import Path


GYM_ROOT = Path(__file__).resolve().parents[2]
DATA_FORGE_ROOT = Path(__file__).resolve().parents[2].parent / "AscendAgent-DataDesigner"
GYM_CONTRACT_PATH = DATA_FORGE_ROOT / "data_designer" / "pipelines" / "envsynth" / "gym_contract.py"
WIRE_FIXTURE = GYM_ROOT / "tests" / "unit_tests" / "fixtures" / "faultsrc_wire.json"


def _load_gym_contract():
    spec = importlib.util.spec_from_file_location("dataforge_gym_contract", GYM_CONTRACT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_current_publish_template_accepts_faultsrc_abstain_and_gate(tmp_path):
    contract = _load_gym_contract()
    wire = json.loads(WIRE_FIXTURE.read_text(encoding="utf-8"))
    tasks_text = wire["files"]["tasks.jsonl"]
    rows = [json.loads(line) for line in tasks_text.splitlines() if line.strip()]

    payloads = [
        row["success_check"]["verifier_spec"]["payload"]
        for row in rows
        if row["success_check"]["verifier_spec"]["kind"] == "artifact_rubric"
    ]
    assert any("abstain" in payload and "gate" in payload for payload in payloads)

    benchmark_dir = tmp_path / "benchmark"
    assets_dir = benchmark_dir / "assets"
    assets_dir.mkdir(parents=True)
    with zipfile.ZipFile(assets_dir / "faultsrc.zip", "w") as archive:
        archive.writestr("tasks.jsonl", tasks_text)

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
    assert materialized == rows
