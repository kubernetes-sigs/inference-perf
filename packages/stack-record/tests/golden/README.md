# Curated Golden Examples (`input` -> `expected_stack_record.json`)

Each folder pairs a human-readable deployment input with the exact scrubbed
`StackRecord` JSON produced by `stack_record` under a fixed test salt.

| Example | Input | Expected Output | What It Demonstrates |
| :--- | :--- | :--- | :--- |
| `01_single_node_vllm` | [`input.yaml`](01_single_node_vllm/input.yaml) | [`expected_stack_record.json`](01_single_node_vllm/expected_stack_record.json) | Single-node vLLM on Kubernetes, `bash -c` `$VAR` env retention, `Secret` exclusion, H100 Node capture |
| `02_llmd_disaggregated_pd` | [`input.yaml`](02_llmd_disaggregated_pd/input.yaml) | [`expected_stack_record.json`](02_llmd_disaggregated_pd/expected_stack_record.json) | Target-rooted `InferencePool` discovery, distinct Prefill/Decode Pods, EPP `EndpointPickerConfig`, neighbor exclusion |
| `03_nvidia_dynamo` | [`input.yaml`](03_nvidia_dynamo/input.yaml) | [`expected_stack_record.json`](03_nvidia_dynamo/expected_stack_record.json) | Cross-stack NVIDIA Dynamo `DynamoGraphDeployment`, `DYN_NAMESPACE` redaction, K8s DNS pseudonymization |
| `04_rl_grpo_namespace` | [`input.yaml`](04_rl_grpo_namespace/input.yaml) | [`expected_stack_record.json`](04_rl_grpo_namespace/expected_stack_record.json) | RL namespace (`JobSet` + `RayJob` + rollout vLLM + `SandboxWarmPool`/`SandboxTemplate`) + `out_of_band` RL config |
| `05_docker_vllm` | [`input.json`](05_docker_vllm/input.json) | [`expected_stack_record.json`](05_docker_vllm/expected_stack_record.json) | Verbatim Docker Engine API capture (`docker inspect`/`info`/`version`) + `/server_info` in `out_of_band` |

All five pairs are verified by `tests/test_golden_examples.py` (exact JSON match,
`validate() == []`, and `evaluate_publication() == []`). After intentional schema
or policy changes, regenerate them with:

```bash
UPDATE_GOLDENS=1 pytest tests/test_golden_examples.py
```
