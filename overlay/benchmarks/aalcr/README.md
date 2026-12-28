# AA-LCR

AA-LCR provides two versioned configs in one benchmark:

- `aalcr/config_v1_1`: the recommended AA-LCR v1.1 grading update introduced with the
  [Artificial Analysis Intelligence Index v4.2](https://artificialanalysis.ai/articles/artificial-analysis-intelligence-index-v4-2).
  It pins [dataset commit `9a77ef5`](https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR/commit/9a77ef56b717057ade24ceab4d273712a0b4f19e),
  which corrects 16 answer keys, adds the published judge system prompt, uses
  JSON verdicts, and specifies GPT-5.6 Luna (medium) as the equality checker.
- `aalcr`: the original v1.0 dataset and Gym's historical plain-text judge
  protocol, retained at the existing selector for backward compatibility.

## v1.1

### Prepare data

```bash
gym eval prepare --benchmark aalcr/config_v1_1
```

The v1.1 config sends its grading requests to
`openai/openai/gpt-5.6-luna` at `JUDGE_BASE_URL` with medium reasoning effort.

Before running the evaluation, set `JUDGE_BASE_URL` and `JUDGE_API_KEY` to a
gateway with access to GPT-5.6 Luna:

```bash
export JUDGE_BASE_URL='<judge gateway URL>'
export JUDGE_API_KEY='<judge gateway API key>'
```

`JUDGE_API_KEY` authenticates requests to the Luna judge; it is not an
AA-LCR-specific credential. Data preparation does not require it. Evaluation
fails during judge startup when it is absent and never falls back to another
judge.

### Run

```bash
gym eval run \
    --model-type vllm_model \
    --benchmark aalcr/config_v1_1 \
    ++output_jsonl_fpath=results/benchmarks/aalcr_v1_1.jsonl \
    ++overwrite_metrics_conflicts=true \
    ++split=benchmark \
    ++resume_from_cache=true \
    ++ray_head_node_address=auto \
    ++reuse_existing_data_preparation=true \
    ++policy_base_url='<POLICY_BASE_URL>' \
    ++policy_api_key='<POLICY_API_KEY>' \
    ++policy_model_name='<POLICY_MODEL_NAME>'
```

Policy overrides for the run:

- `++policy_base_url`: required string; policy model service root URL, for example `http://<IP>:<port>/v1`.
- `++policy_api_key`: required string; API key for the policy service.
- `++policy_model_name`: required string; served model name, for example `Qwen3-235B-A22B-Instruct-2507-FP8`.
- `++output_jsonl_fpath`: required output path for the rollout JSONL.
- `++overwrite_metrics_conflicts`: true/false, default `false`; allow replacing conflicting metrics metadata.
- `++split`: required benchmark dataset split, here `benchmark`.
- `++resume_from_cache`: true/false, default `false`; reuse cached intermediate results when available.
- `++ray_head_node_address`: optional Ray head address (`auto` or `<host>:<port>`); when unset, Gym starts a local Ray cluster.
- `++reuse_existing_data_preparation`: true/false, default `false`; reuse an existing prepared dataset.

## v1.0 compatibility

### Prepare data

```bash
gym eval prepare --benchmark aalcr
```

### Run

```bash
gym eval run \
    --model-type vllm_model \
    --benchmark aalcr \
    ++output_jsonl_fpath=results/benchmarks/aalcr_v1_0.jsonl \
    ++overwrite_metrics_conflicts=true \
    ++split=benchmark \
    ++resume_from_cache=true \
    ++ray_head_node_address=auto \
    ++reuse_existing_data_preparation=true \
    ++policy_base_url='<POLICY_BASE_URL>' \
    ++policy_api_key='<POLICY_API_KEY>' \
    ++policy_model_name='<POLICY_MODEL_NAME>' \
    '++Qwen3-235B-A22B-Instruct-2507-FP8.responses_api_models.vllm_model.base_url=<POLICY_BASE_URL>' \
    '++Qwen3-235B-A22B-Instruct-2507-FP8.responses_api_models.vllm_model.model=<POLICY_MODEL_NAME>' \
    '++Qwen3-235B-A22B-Instruct-2507-FP8.responses_api_models.vllm_model.api_key=<POLICY_API_KEY>'
```

The v1.0 command additionally sets the `Qwen3-235B-A22B-Instruct-2507-FP8` vLLM model server's `base_url`, `model`, and `api_key` overrides to the same policy service values.
