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
| `extraVolumes` | Extra pod volumes, e.g. a ConfigMap holding a trace file, or the projected pod certificate a [sandbox](#sandbox-gke-agent-substrate) needs. | `[]` |
| `extraVolumeMounts` | Mounts of `extraVolumes` into the `inference-perf` container. | `[]` |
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

#### Sandbox (GKE Agent Substrate)

A [sandbox](../../docs/sandbox.md) run replays TraceLab sessions and executes every recorded tool
call in a GKE Agent Substrate actor. The pod reaches the Substrate control plane (ateapi) and
data plane (atenet-router) over mTLS, so it needs a projected pod certificate and the Substrate CA,
a ServiceAccount the router admits, and the trace file. Run it in a namespace labeled
`ate.dev/api-access=true`, and use an image built with the `sandbox` dependency group
(`docker build --build-arg PDM_GROUPS=sandbox .`), which brings `grpcio` and `protobuf`.

```yaml
job:
  image:
    repository: <registry>/inference-perf
    tag: <tag built with PDM_GROUPS=sandbox>
  serviceAccountName: inference-perf      # its SPIFFE ID must be in atenet-router's --ingress-allowed-spiffe-ids
  extraVolumeMounts:
    - {name: trace, mountPath: /data, readOnly: true}
    - {name: ate-client, mountPath: /run/ate, readOnly: true}
  extraVolumes:
    - name: trace
      configMap: {name: tracelab-trace}   # kubectl create configmap tracelab-trace --from-file=tracelab.jsonl.gz=...
    - name: ate-client
      projected:
        sources:
          - podCertificate:
              signerName: podidentity.podcert.ate.dev/identity
              keyType: ECDSAP256
              credentialBundlePath: credential-bundle.pem
          - clusterTrustBundle:
              signerName: servicedns.podcert.ate.dev/identity
              labelSelector:
                matchLabels: {podcert.ate.dev/canarying: live}
              path: ca.crt
config:
  load:
    type: trace_session_replay
    stages: [{concurrent_sessions: 20, num_sessions: 20}]
  api: {type: chat, streaming: true}
  server:
    type: vllm
    model_name: <model>
    base_url: http://<llm-d gateway>
    ignore_eos: true
  data:
    type: tracelab_trace_replay
    tracelab_trace_replay:
      trace_files: ["/data/tracelab.jsonl.gz"]
      filter: "lambda x: x['max_tokens'] < 262144"
      trace_idle_gap_cap_seconds: null
      predecessor_wait_timeout_sec: 86400
  sandbox:
    type: substrate
    substrate:
      atespace: <atespace>
      actor_template: <actor template>
      api: {ca_path: /run/ate/ca.crt, cert_bundle_path: /run/ate/credential-bundle.pem}
      router: {ca_path: /run/ate/ca.crt, cert_bundle_path: /run/ate/credential-bundle.pem}
```

Each replayed tool is one request held open for its whole recorded duration, so atenet-router's
`--route-timeout` and the actor runtime's command timeout must exceed the longest tool (both default
to 5 minutes); see [docs/sandbox.md](../../docs/sandbox.md). Sandbox runs with every gap replayed can
take hours: write the reports to a bucket (`config.storage`) rather than reading them off the pod.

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