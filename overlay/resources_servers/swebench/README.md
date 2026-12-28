# Description

This document describes the SWE-bench resources server quickstart, covering how to start the resources server, apply golden patches, run golden-patch smoke tests, and check the expected golden-patch resolve rates. It is intended for users who need to verify SWE-bench golden-patch results.

Data: see the [SWE-bench benchmark documentation](../../benchmarks/swebench/README.md).

# Quickstart

## Apply golden patches

### Start resources server

```bash
# Start the SWE-bench resources server with the OpenSandbox provider.
# Enable golden-patch verification so the smoke tests exercise verifier behavior.
gym env start \
    --config resources_servers/swebench/configs/swebench.yaml \
    --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml \
    +swebench_resources_server.resources_servers.swebench.is_verifying_golden_patch=true
```

### One golden patch smoke test

In a separate terminal:

```bash
# If you haven't already, prepare SWE-bench benchmark data
gym eval prepare --config benchmarks/swebench/verified/opencode.yaml

python scripts/run_component.py resources_servers/swebench/client.py \
    +benchmark_jsonl=benchmarks/swebench/data/swebench_verified_benchmark.jsonl
```

### Full SWE Verified golden patch smoke test

In a separate terminal:

```bash
python scripts/run_component.py resources_servers/swebench/apply_golden_patch.py \
    +benchmark_jsonl=benchmarks/swebench/data/swebench_verified_benchmark.jsonl \
    +limit=...  # No limit for full samples
```

## Expected golden patch resolve rates

SWE-bench Verified

```output
Resolved: 492 / 500 (98.40%): ... [19:29, 258.00s/it]
```

SWE-bench Multilingual

```output
Resolved: 300 / 300 (100.00%): [26:31<00:00,  5.30s/it]
```

SWE-bench Pro

# Licensing information

Code: refer to the upstream `princeton-nlp/SWE-bench` repository license.

Data: refer to the upstream `princeton-nlp/SWE-bench` repository data terms.

Dependencies

- nemo_gym: Apache 2.0
