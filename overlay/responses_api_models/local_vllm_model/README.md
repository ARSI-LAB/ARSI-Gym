# Local vLLM Model

- [Example run config](#example-run-config)
- [E2E sanity testing](#e2e-sanity-testing)

# Example run config

Run this on a single GPU node! Set tensor_parallel_size * data_parallel_size to the number of GPUs on your node. For this single node config, data_parallel_size_local is equal to data_parallel_size.

`tensor_parallel_size` is the tensor-parallel degree per model instance (integer, default `1`); `data_parallel_size` is the number of data-parallel groups (integer, default `1`); `data_parallel_size_local` is the number of data-parallel groups on this node and equals `data_parallel_size` for a single-node deployment. `--resources-server` selects the resources server to launch (`example_single_tool_call`), and `--config` selects the Gym model configuration. The `++...` entries override values inside that configuration.

```bash
# Launch the local vLLM model and example resources server in the background.
# The overrides below use four tensor-parallel GPUs per model instance and two data-parallel groups.
# Standard output and errors go to temp.log; follow the log with the next command.
gym env start \
    --resources-server example_single_tool_call \
    --config responses_api_models/local_vllm_model/configs/nano_v3_single_node.yaml &> temp.log \
    ++policy_model.responses_api_models.local_vllm_model.vllm_serve_kwargs.tensor_parallel_size=4 \
    ++policy_model.responses_api_models.local_vllm_model.vllm_serve_kwargs.data_parallel_size=2 \
    ++policy_model.responses_api_models.local_vllm_model.vllm_serve_kwargs.data_parallel_size_local=2 &
```

View the logs

```bash
tail -f temp.log
```

Call the server. If you see a model response here, then everything is working as intended!

```bash
python responses_api_agents/simple_agent/client.py
```

# E2E sanity testing

This document lists end-to-end sanity-test scripts for one, two, four, and eight nodes, identifies unsupported node configurations, and is intended for users validating the single-GPU-node local_vllm_model configuration.

See the following scripts:

- 1 node
  - responses_api_models/local_vllm_model/test_scripts/1_node/1_instance_1x8.sh
  - responses_api_models/local_vllm_model/test_scripts/1_node/1_instance_2x4.sh
  - responses_api_models/local_vllm_model/test_scripts/1_node/2_instances_1x4.sh
- 2 nodes
  - responses_api_models/local_vllm_model/test_scripts/2_nodes/2_instances_1x8.sh
  - responses_api_models/local_vllm_model/test_scripts/2_nodes/2_instances_2x4.sh
  - [Not supported yet] responses_api_models/local_vllm_model/test_scripts/2_nodes/1_instance_1x16.sh
- 4 nodes
  - [Not supported yet] responses_api_models/local_vllm_model/test_scripts/4_nodes/1_instance_2x16.sh
  - [Not supported yet] responses_api_models/local_vllm_model/test_scripts/4_nodes/2_instances_1x16.sh
- 8 nodes
  - [Not supported yet] responses_api_models/local_vllm_model/test_scripts/8_nodes/2_instances_2x16.sh
