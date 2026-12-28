# Run instructions

This document describes how to prepare and run the BrowseComp benchmark: update `env.yaml` with the necessary keys and configurations, prepare the benchmark dataset, and run the benchmark against a `VLLMModel`. It applies to users who prepare and run the BrowseComp benchmark.

Set `BROWSECOMP_JUDGE_BASE_URL` to the judge model service URL before preparing
or running this benchmark. The policy model endpoint is configured separately.

1. Update your env.yaml file with the necessary keys and configs. You can leave `exclude_domains_file_path` as a path to an empty JSON.

   ```yaml
   browsecomp_benchmark_resources_server:
     resources_servers:
       browsecomp_advanced_harness:
         tavily_api_key: ???  # Tavily web-search API key
         exclude_domains_file_path: ???  # Path to a JSON file listing excluded domains
   Qwen3-235B-A22B-Instruct-2507-FP8:
     responses_api_models:
       vllm_model:
         base_url: ???  # OpenAI-compatible model service base URL
         api_key: ???  # API key for the model service
   ```

2. Prepare the benchmark dataset

   ```bash
   config_paths="benchmarks/browsecomp/config.yaml"
   ng_prepare_benchmark "+config_paths=[$config_paths]"
   ```

3. Run the benchmark against a VLLMModel

   ```bash
   WANDB_PROJECT=
   EXPERIMENT_NAME=
   config_paths="responses_api_models/vllm_model/configs/vllm_model.yaml,\
   benchmarks/browsecomp/config.yaml"
   ng_e2e_collect_rollouts \
       "+config_paths=[${config_paths}]" \
       +wandb_project=$WANDB_PROJECT \
       +wandb_name=$EXPERIMENT_NAME \
       ++output_jsonl_fpath=results/$EXPERIMENT_NAME.jsonl \
       ++split=benchmark \
       ++policy_base_url=??? \
       ++policy_api_key=??? \
       ++policy_model_name=???
   ```
