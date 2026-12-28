# Description

This document describes how the `terminal_bench_2_1` resources server applies and verifies golden patches, covering how to start the resources server and run the golden-patch smoke test. It is intended for developers validating Terminal-Bench 2.1 golden patches.

Data preparation: [Terminal-Bench 2.1 task pack](../../benchmarks/terminal_bench_2_1/README.md)

# Quickstart

This quickstart starts the resources server and runs the golden-patch smoke test for Terminal-Bench 2.1.

## Apply golden patches

### Start resources server

```bash
# Start the resources server with debug logging enabled.
# Enable golden-patch verification mode for the smoke tests below.
gym env start \
    --config resources_servers/terminal_bench_2_1/configs/terminal_bench_2_1.yaml \
    --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml \
    +terminal_bench_2_1_resources_server.resources_servers.terminal_bench_2_1.debug=true \
    +terminal_bench_2_1_resources_server.resources_servers.terminal_bench_2_1.is_verifying_golden_patch=true
```

### Full Terminal Bench 2.1 golden patch smoke test

In a separate terminal:

```bash
# Prepare the pinned Terminal-Bench 2.1 task data.
gym eval prepare --config benchmarks/terminal_bench_2_1/terminus_2.yaml

# Apply golden patches to every sample; omit +limit to run the full set.
python scripts/run_component.py resources_servers/terminal_bench_2_1/apply_golden_patch.py \
    +benchmark_jsonl=benchmarks/terminal_bench_2_1/data/benchmark.jsonl
```

Expected golden patch resolve rates:

Run the smoke test above and compare its reported resolve count with the pinned task count. Record the output and any failures alongside the task manifest; an acceptable run accounts for every expected task and reports no failed golden patches.

# Licensing information

Code: refer to the upstream `harbor-framework/terminal-bench-2-1` repository license.

Data: refer to the upstream `harbor-framework/terminal-bench-2-1` repository data terms.

Dependencies

- nemo_gym: Apache 2.0
