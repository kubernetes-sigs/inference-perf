## Run `inference-perf` as a Job in a Kubernetes cluster

This guide explains how to deploy `inference-perf` to a Kubernetes cluster as a job.

### via Helm Chart
Refer to the [guide](./inference-perf/README.md) in `/deploy/inference-perf`.

### via Manual Deployment

#### Setup

`inference-perf` requires all config be configured in a single yaml file and passed via the `-c` flag. When deploying as a job the most straightforward way to pass this value is to create a ConfigMap and then mount the ConfigMap in the Job. Update the `config.yml` as needed then create the ConfigMap by running at the root of this repo:

```bash
kubectl create configmap inference-perf-config --from-file=config.yml
```

**Optional**: Create a Kubernetes Secret that contains the Hugging Face token:

> **Note**: *this step is required for gated models only*

```bash
kubectl create secret generic hf-secret \
    --from-literal=hf_api_token=${HF_TOKEN} \
    --dry-run=client -o yaml | kubectl apply -f -
```

*\* For huggingface authentication, please refer to **“Hugging Face Authentication”** in the section [Run locally](../README.md#run-locally)*

#### Instructions

Apply the job by running the following:
```bash
kubectl apply -f manifests.yaml
```

#### Viewing Results

Currently, inference-perf outputs benchmark results to standard output only. To view the results after the job completes, run:
```bash
kubectl wait --for=condition=complete job/inference-perf && kubectl logs jobs/inference-perf
```

### Opt-In Multi-Pod Distributed Mode (Experimental)

To fan load generation across multiple pods without an external broker, apply `manifests-distributed.yaml` instead of `manifests.yaml`. It creates a coordinator `Job`, a `ClusterIP` `Service` (`inference-perf-coordinator:50051`) for the gRPC control plane, and an Indexed worker `Job` (`inference-perf-workers`) using the same `inference-perf-config` ConfigMap and optional `hf-secret` Secret.

```bash
kubectl apply -f manifests-distributed.yaml
```

Watch the coordinator and collect the merged summary once it completes:
```bash
kubectl wait --for=condition=complete job/inference-perf-coordinator --timeout=30m
kubectl logs job/inference-perf-coordinator
```

Notes:
- Update `--distributed.num_workers` on `inference-perf-coordinator` together with `spec.completions` and `spec.parallelism` on `inference-perf-workers` when changing worker count.
- Both Jobs set `backoffLimit: 0`: if any worker fails or loses its heartbeat lease mid-stage, the coordinator fails the entire run rather than emitting a degraded report.
- To clean up between runs: `kubectl delete -f manifests-distributed.yaml`.
- For Helm-managed distributed runs (including optional RWX PVC artifact storage, per-role resource limits, and template-time validation), see [deploy/inference-perf/README.md](./inference-perf/README.md#opt-in-distributed-load-generation-experimental).
