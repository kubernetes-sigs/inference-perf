## 🚀 Deploying `inference-perf` via Helm Chart

This guide explains how to deploy `inference-perf` to a Kubernetes cluster with Helm.

---

### 1. Prerequisites

Make sure you have the following tools installed and configured:

* **Kubernetes Cluster:** Access to a functional cluster (e.g., GKE).
* **Helm:** The Helm CLI installed locally.

---

### 2. Configuration (`values.yaml`)

Before deployment, navigate to the **`deploy/inference-perf`** directory and edit the **`values.yaml`** file to customize your deployment and the benchmark parameters.

#### Optional Token Parameters
Hugging Face token can be provided either by providing a value (`token.hfToken`) or by referencing an existing Kubernetes Secret (`token.hfSecret.name` and `token.hfSecret.key`).

> If both `token.hfToken` and the `token.hfSecret` parameters are provided, the chart logic is configured to prioritize the `token.hfSecret` reference.

| Key | Description | Default |
| :--- | :--- | :--- |
| `token.hfToken` | Hugging Face API token. If provided, a Kubernetes `Secret` whose name ends in `-hf-secret` will be created for authentication. | `""` |
| `token.hfSecret.name` | The name of a pre-existing Kubernetes Secret that contains a Hugging Face API token. | `""` |
| `token.hfSecret.key` | The key within the pre-existing Kubernetes Secret that holds the token value. | `""` |
---

#### Optional Job Parameters

| Key | Description | Default |
| :--- | :--- | :--- |
| `serviceAccountName` | Standard Kubernetes `serviceAccountName`. If not provided, default service account is used. | `""` |
| `nodeSelector` |  Standard Kubernetes `nodeSelector` map to constrain pod placement to nodes with matching labels. | `{}` |
| `resources` | Standard Kubernetes resource requests and limits for the main `inference-perf` container. | `{}` |
---

> **Example Resource Block:**
> ```yaml
> # resources:
> #   requests:
> #     cpu: "1"
> #     memory: "4Gi"
> #   limits:
> #     cpu: "2"
> #     memory: "8Gi"
> ```

#### GKE Specific Parameters

This section details the necessary configuration and permissions for using a Google Cloud Storage (GCS) path to manage your dataset, typical for deployments on GKE.

##### Required IAM Permissions

The identity executing the workload (e.g., the associated Kubernetes Service Account, often configured via **Workload Identity**) must possess the following IAM roles on the target GCS bucket for data transfer:

* **`roles/storage.objectViewer`** (Required to read/download the input dataset from GCS).
* **`roles/storage.objectCreator`** (Required to write/push benchmark results back to GCS).


| Key | Description | Default |
| :--- | :--- | :--- |
| `gcsPath` | A GCS bucket name pointing to the dataset file (e.g., `<my-bucket-path-to-file>/dataset.json`). The file will be automatically copied to the running pod during initialization. The file will be copied to `gcsDataset/dataset.json` | `""` |

---

#### AWS Specific Parameters

This section details the necessary configuration and permissions for using an S3 path to manage your dataset, typical for deployments on AWS EKS.

##### Required IAM Permissions

The identity executing the workload (e.g., the associated Kubernetes Service Account, often configured via IRSA - IAM Roles for Service Accounts) must possess an associated AWS IAM Policy that grants the following S3 Actions on the target S3 bucket for data transfer:

* **S3 Read/Download (Object Access)**
    * Action: `s3:GetObject` (Required to download the input dataset from S3).
    * Action: `s3:ListBucket` (Often required to check for the file's existence and list bucket contents).

* **S3 Write/Upload (Object Creation)**
    * Action: `s3:PutObject` (Required to upload benchmark results back to S3).


| Key | Description | Default |
| :--- | :--- | :--- |
| `s3Path` | An S3 bucket name pointing to the dataset file (e.g., `<my-bucket-path-to-file>/dataset.json`). The file will be automatically copied to the running pod during initialization. The file will be copied to `s3Dataset/dataset.json` | `""` |

---

#### Runtime Metrics Parameters

inference-perf serves its own runtime metrics (stage state, request counts, latencies) on `/metrics` while the run is active. See [`docs/runtime_metrics.md`](../../docs/runtime_metrics.md) for the metric set. The endpoint runs when the benchmark config sets `config.observability.metrics`, which the default values do with `port: 9464`. Set it to `null` (`--set config.observability.metrics=null`) to turn the endpoint off. The chart reads the same block, so the container port and scrape configs always match what the process serves. Port `0` (ephemeral) cannot be scraped and fails the install, as does a port that is not a number.

The keys below only decide how Prometheus finds the pod. They render nothing while the endpoint is off.

| Key | Description | Default |
| :--- | :--- | :--- |
| `metrics.annotations` | Add `prometheus.io/scrape`, `prometheus.io/port` and `prometheus.io/path` pod annotations, for Prometheus setups that discover pods by annotation. Off while a monitor below is enabled, so a cluster that also scrapes by annotation does not collect the pod twice. | `true` |
| `metrics.interval` | Scrape interval for the `PodMonitor` and `PodMonitoring`. The pod stops serving when the run ends, so keep it short relative to the run. | `15s` |
| `metrics.podMonitor.enabled` | Create a `PodMonitor` for the Prometheus Operator. Requires the `monitoring.coreos.com` CRDs. | `false` |
| `metrics.podMonitor.labels` | Extra labels on the `PodMonitor`, e.g. the `release` label your Prometheus selects on. | `{}` |
| `metrics.podMonitoring.enabled` | Create a `PodMonitoring` for Google Cloud Managed Service for Prometheus on GKE. | `false` |
| `metrics.podMonitoring.labels` | Extra labels on the `PodMonitoring`. | `{}` |
---

To check the endpoint by hand while a run is active:
```bash
kubectl port-forward $(kubectl get job -l app.kubernetes.io/instance=<release> -o name) 9464:9464
curl -s localhost:9464/metrics | grep '^inference_perf_'
```

#### Opt-In Distributed Load Generation (Experimental)

Distributed mode is disabled by default (`distributed.enabled: false`), so existing standalone installs render a single `Job` unchanged. Setting `distributed.enabled: true` replaces the single `Job` with:
- A coordinator `Job` (`<release>-coordinator`, `backoffLimit: 0`) that resolves the model/tokenizer and dataset manifest once, calibrates worker clocks, drives stage barriers, and aggregates compact worker metrics.
- A `ClusterIP` `Service` (`<release>-coordinator:<port>`) for the gRPC control plane.
- An Indexed worker `Job` (`<release>-workers`, `completions == parallelism == distributed.numWorkers`, `backoffLimit: 0`) that connects to the coordinator, executes assigned shards or sessions, and streams closed gzip request-log chunks back over gRPC (or writes them directly to `distributed.sharedArtifactPvc` when set).

| Key | Description | Default |
| :--- | :--- | :--- |
| `distributed.enabled` | Opt in to multi-pod coordinator + Indexed worker deployment. | `false` |
| `distributed.numWorkers` | Number of worker pods (`completions` and `parallelism`, must be >= 1). | `2` |
| `distributed.port` | Coordinator gRPC port (`1..65535`). | `50051` |
| `distributed.startupTimeoutSec` | Optional override for `--distributed.startup_timeout_sec` (coordinator wait and worker connect retry budget). | `null` |
| `distributed.maxClockSkewMs` | Optional override for `--distributed.max_clock_skew_ms`. | `null` |
| `distributed.heartbeatIntervalSec` | Optional override for `--distributed.heartbeat_interval_sec`. | `null` |
| `distributed.leaseTtlSec` | Optional override for `--distributed.lease_ttl_sec` (must be greater than `heartbeatIntervalSec`). | `null` |
| `distributed.sharedArtifactPvc` | Optional pre-existing ReadWriteMany PVC name mounted on coordinator and workers for `--distributed.shared_artifact_dir`. Leave empty for zero-shared-storage gRPC chunk streaming. | `""` |
| `distributed.sharedArtifactMountPath` | Mount path for `distributed.sharedArtifactPvc`. | `"/artifacts"` |
| `distributed.coordinator.resources` / `nodeSelector` / `affinity` / `tolerations` | Per-role scheduling and resource overrides for the coordinator pod (empty `resources`/`nodeSelector` inherit `job.*`; empty `affinity` applies soft `podAntiAffinity` away from worker pods). | `{}` / `[]` |
| `distributed.worker.resources` / `nodeSelector` / `affinity` / `tolerations` | Per-role scheduling and resource overrides for worker pods (empty `resources`/`nodeSelector` inherit `job.*`). | `{}` / `[]` |
| `distributed.worker.spreadAcrossNodes` | Spread worker pods evenly across `kubernetes.io/hostname` (`maxSkew: 1`, `whenUnsatisfiable: ScheduleAnyway`) via `topologySpreadConstraints` when `distributed.worker.topologySpreadConstraints` is empty. | `true` |
| `distributed.worker.topologySpreadConstraints` | Custom Kubernetes `topologySpreadConstraints` list for worker pods (overrides `spreadAcrossNodes`). | `[]` |

Notes:
- Distributed v0 supports expression `rate` and `request_interval` stages (`constant`, `poisson`, or omitted `config.load.type` for expressions) and `trace_session_replay`. Unsupported modes (`concurrent`, `batch`, `trace_replay`, `sweep`) are rejected at `helm template` / `helm install` time.
- Runtime `/metrics` scraping works in distributed mode using the same `config.observability.metrics`, `metrics.annotations`, `PodMonitor`, and `PodMonitoring` settings as standalone mode. Coordinator and worker pods export disjoint metric sets (fleet progress and worker-membership metrics on the coordinator; per-request, token, latency, and chunk-upload metrics on each worker pod) so Prometheus queries aggregate cleanly without double-counting. See [`docs/runtime_metrics.md`](../../docs/runtime_metrics.md).
- Worker sizing: each worker pod runs one event loop, so prefer small horizontal pods (for example, `2` CPU requests per worker on a dedicated CPU node pool) scaled via `distributed.numWorkers`. As a starting point for streaming workloads, size `numWorkers` for the peak stage using `worker_ceiling_rps ~= 1000 / (1.1 + 0.0157 * avg_output_tokens)` and keep target per-worker load below 65% of that ceiling (monitoring `inference_perf_requests_queued` and `inference_perf_schedule_delay_seconds` per pod).
- To run a 4-worker distributed benchmark with Helm:
  ```bash
  helm install dist-bench . \
    --set distributed.enabled=true \
    --set distributed.numWorkers=4 \
    -f my-workload-values.yaml
  kubectl wait --for=condition=complete job/dist-bench-inference-perf-coordinator --timeout=30m
  kubectl logs job/dist-bench-inference-perf-coordinator
  ```

### 3. Run Deployment

Use the **`helm install`** command from the **`deploy/inference-perf`** directory to deploy the chart.

* **Standard Install:** Deploy using the default `values.yaml`.
    ```bash
    helm install test .
    ```

* **Set `token.hfToken` Override:** Pass the Hugging Face token directly.
    ```bash
    helm install test . --set token.hfToken="<TOKEN>"
    ```

* **Custom Config Override:** Make changes to the values file for custom settings.
    ```bash
    helm install test . -f values.yaml
    ```

### 4. Cleanup

To remove the benchmark deployment.
```bash
    helm uninstall test
```