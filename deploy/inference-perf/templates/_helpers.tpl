{{/*
Expand the name of the chart.
*/}}
{{- define "inference-perf.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Create a default fully qualified app name.
We truncate at 63 chars because some Kubernetes name fields are limited to this (by the DNS naming spec).
If release name contains chart name it will be used as a full name.
*/}}
{{- define "inference-perf.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{/*
Create chart name and version as used by the chart label.
*/}}
{{- define "inference-perf.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Common labels
*/}}
{{- define "inference-perf.labels" -}}
helm.sh/chart: {{ include "inference-perf.chart" . }}
{{ include "inference-perf.selectorLabels" . }}
{{- if .Chart.AppVersion }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{/*
Selector labels
*/}}
{{- define "inference-perf.selectorLabels" -}}
app.kubernetes.io/name: {{ include "inference-perf.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{/*
Common Secret Name for HuggingFace credentials
*/}}
{{- define "inference-perf.hfSecret" -}}
{{ include "inference-perf.fullname" . }}-hf-secret
{{- end -}}

{{/*
Common Secret Key for HuggingFace credentials
*/}}
{{- define "inference-perf.hfKey" -}}
{{ include "inference-perf.fullname" . }}-hf-key
{{- end -}}

{{/*
Mount path for config map
*/}}
{{- define "inference-perf.configMount" -}}
/cfg
{{- end -}}

{{/*
Whether inference-perf serves its runtime metrics endpoint. The tool serves it
whenever config.observability.metrics is set, even to {}, so the chart checks
that same key's presence and the two cannot disagree. Setting it to null
removes the key and turns the endpoint off.
*/}}
{{- define "inference-perf.metricsEnabled" -}}
{{- hasKey (.Values.config.observability | default dict) "metrics" -}}
{{- end -}}

{{/*
Port of the runtime metrics endpoint, from config.observability.metrics.port.
An empty block serves on 9464, the tool's DEFAULT_PORT. A test pins the
fallback below to it. Port 0 asks the tool for an ephemeral port, which no
container port or scrape config can name, so the chart refuses it.
*/}}
{{- define "inference-perf.metricsPort" -}}
{{- $raw := dig "observability" "metrics" "port" 9464 .Values.config -}}
{{- if not (regexMatch "^[0-9]+$" (toString $raw)) -}}
{{- fail (printf "config.observability.metrics.port must be a port number, got %q" (toString $raw)) -}}
{{- end -}}
{{- $port := int $raw -}}
{{- if eq $port 0 -}}
{{- fail "config.observability.metrics.port is 0 (ephemeral), which cannot be scraped in-cluster. Set a fixed port." -}}
{{- end -}}
{{- $port -}}
{{- end -}}

{{/*
The three scrape switches under .Values.metrics, each "true" or empty so
templates can test them with a bare if. Every map is defaulted so nulling
metrics or one of its monitors renders instead of failing on a nil pointer.
Annotations go off while a monitor is on: a cluster that also scrapes by
annotation would otherwise collect the pod twice and double-count.
*/}}
{{- define "inference-perf.podMonitorEnabled" -}}
{{- $metrics := .Values.metrics | default dict -}}
{{- if and (not (include "inference-perf.distributedEnabled" .)) (eq (include "inference-perf.metricsEnabled" .) "true") ($metrics.podMonitor | default dict).enabled }}true{{ end -}}
{{- end -}}

{{- define "inference-perf.podMonitoringEnabled" -}}
{{- $metrics := .Values.metrics | default dict -}}
{{- if and (not (include "inference-perf.distributedEnabled" .)) (eq (include "inference-perf.metricsEnabled" .) "true") ($metrics.podMonitoring | default dict).enabled }}true{{ end -}}
{{- end -}}

{{- define "inference-perf.annotationsEnabled" -}}
{{- $metrics := .Values.metrics | default dict -}}
{{- $monitored := or (include "inference-perf.podMonitorEnabled" .) (include "inference-perf.podMonitoringEnabled" .) -}}
{{- if and (not (include "inference-perf.distributedEnabled" .)) (eq (include "inference-perf.metricsEnabled" .) "true") $metrics.annotations (not $monitored) }}true{{ end -}}
{{- end -}}

{{/*
Whether opt-in multi-pod distributed load generation is enabled.
Defaults to empty (disabled) even when .Values.distributed is nulled.
*/}}
{{- define "inference-perf.distributedEnabled" -}}
{{- $dist := .Values.distributed | default dict -}}
{{- if $dist.enabled }}true{{ end -}}
{{- end -}}

{{/*
DNS-safe resource names for distributed coordinator Service/Job and Indexed worker Job.
Each stays within the 63-character Kubernetes DNS label limit.
*/}}
{{- define "inference-perf.coordinatorName" -}}
{{- printf "%s-coordinator" (include "inference-perf.fullname" . | trunc 51 | trimSuffix "-") -}}
{{- end -}}

{{- define "inference-perf.workersName" -}}
{{- printf "%s-workers" (include "inference-perf.fullname" . | trunc 55 | trimSuffix "-") -}}
{{- end -}}

{{/*
Validated worker count (>= 1) for distributed mode.
*/}}
{{- define "inference-perf.distributedNumWorkers" -}}
{{- $dist := .Values.distributed | default dict -}}
{{- $raw := $dist.numWorkers -}}
{{- if or (eq $raw nil) (not (regexMatch "^[0-9]+$" (toString $raw))) -}}
{{- fail (printf "distributed.numWorkers must be a positive integer, got %q" (toString $raw)) -}}
{{- end -}}
{{- $n := int $raw -}}
{{- if lt $n 1 -}}
{{- fail (printf "distributed.numWorkers must be >= 1, got %d" $n) -}}
{{- end -}}
{{- $n -}}
{{- end -}}

{{/*
Validated gRPC control-plane port (1..65535) for distributed mode.
Defaults to 50051 when unset or null.
*/}}
{{- define "inference-perf.distributedPort" -}}
{{- $dist := .Values.distributed | default dict -}}
{{- $raw := 50051 -}}
{{- if and (hasKey $dist "port") (ne $dist.port nil) -}}
{{- $raw = $dist.port -}}
{{- end -}}
{{- if not (regexMatch "^[0-9]+$" (toString $raw)) -}}
{{- fail (printf "distributed.port must be a port number, got %q" (toString $raw)) -}}
{{- end -}}
{{- $port := int $raw -}}
{{- if or (lt $port 1) (gt $port 65535) -}}
{{- fail (printf "distributed.port must be between 1 and 65535, got %d" $port) -}}
{{- end -}}
{{- $port -}}
{{- end -}}

{{/*
Fail-fast checks for distributed v0 chart configuration.
Mirrors inference_perf/config/config.py:_validate_distributed_load so unsupported
load modes fail at `helm template` / `helm install` time instead of spawning
doomed coordinator and worker pods.
*/}}
{{- define "inference-perf.validateDistributed" -}}
{{- $dist := .Values.distributed | default dict -}}
{{- $_ := include "inference-perf.distributedNumWorkers" . -}}
{{- $_ = include "inference-perf.distributedPort" . -}}
{{- $load := (.Values.config | default dict).load | default dict -}}
{{- $loadType := toString ($load.type | default "") -}}
{{- if has $loadType (list "concurrent" "batch" "trace_replay") -}}
{{- fail (printf "distributed mode does not support config.load.type %q in v0; use rate or request_interval stages (constant, poisson, or omitted load.type for expressions) or trace_session_replay" $loadType) -}}
{{- end -}}
{{- if ne $load.sweep nil -}}
{{- fail "distributed mode does not support config.load.sweep in v0" -}}
{{- end -}}
{{- if ne $dist.heartbeatIntervalSec nil -}}
{{- if not (regexMatch "^[0-9]+(\\.[0-9]+)?$" (toString $dist.heartbeatIntervalSec)) -}}
{{- fail (printf "distributed.heartbeatIntervalSec must be a positive number, got %q" (toString $dist.heartbeatIntervalSec)) -}}
{{- end -}}
{{- if le (float64 $dist.heartbeatIntervalSec) 0.0 -}}
{{- fail (printf "distributed.heartbeatIntervalSec must be > 0, got %v" $dist.heartbeatIntervalSec) -}}
{{- end -}}
{{- end -}}
{{- if ne $dist.leaseTtlSec nil -}}
{{- if not (regexMatch "^[0-9]+(\\.[0-9]+)?$" (toString $dist.leaseTtlSec)) -}}
{{- fail (printf "distributed.leaseTtlSec must be a positive number, got %q" (toString $dist.leaseTtlSec)) -}}
{{- end -}}
{{- if le (float64 $dist.leaseTtlSec) 0.0 -}}
{{- fail (printf "distributed.leaseTtlSec must be > 0, got %v" $dist.leaseTtlSec) -}}
{{- end -}}
{{- end -}}
{{- if and (ne $dist.heartbeatIntervalSec nil) (ne $dist.leaseTtlSec nil) -}}
{{- if le (float64 $dist.leaseTtlSec) (float64 $dist.heartbeatIntervalSec) -}}
{{- fail (printf "distributed.leaseTtlSec (%v) must be greater than distributed.heartbeatIntervalSec (%v)" $dist.leaseTtlSec $dist.heartbeatIntervalSec) -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{/*
Shared dataset initContainers (GCS / S3) for distributed coordinator and worker pods.
*/}}
{{- define "inference-perf.distributedDatasetInitContainers" -}}
{{- if .Values.gcsPath }}
- name: fetch-gcs-dataset
  image: google/cloud-sdk:latest
  command: ["sh", "-c", "gsutil cp gs://{{ .Values.gcsPath }} /gcsDataset/gcs-dataset.json"]
  volumeMounts:
    - name: gcs-dataset-volume
      mountPath: /gcsDataset
{{- end }}
{{- if .Values.s3Path }}
- name: fetch-s3-dataset
  image: google/cloud-sdk:latest
  command: ["sh", "-c", "aws s3 cp s3://{{ .Values.s3Path }} /s3Dataset/s3-dataset.json"]
  volumeMounts:
    - name: s3-dataset-volume
      mountPath: /s3Dataset
{{- end -}}
{{- end -}}

{{/*
Shared HF_TOKEN env block for distributed pods.
*/}}
{{- define "inference-perf.hfTokenEnv" -}}
{{- $token := .Values.token | default dict -}}
{{- $hfSecret := $token.hfSecret | default dict -}}
{{- if and $hfSecret.name $hfSecret.key }}
- name: HF_TOKEN
  valueFrom:
    secretKeyRef:
      name: {{ $hfSecret.name }}
      key: {{ $hfSecret.key }}
{{- else if $token.hfToken }}
- name: HF_TOKEN
  valueFrom:
    secretKeyRef:
      name: {{ include "inference-perf.hfSecret" . }}
      key: {{ include "inference-perf.hfKey" . }}
{{- end -}}
{{- end -}}

{{/*
Shared volumeMounts for distributed pods (config, optional GCS/S3, optional shared artifact PVC).
*/}}
{{- define "inference-perf.distributedVolumeMounts" -}}
{{- $dist := .Values.distributed | default dict -}}
- name: config-volume
  mountPath: {{ include "inference-perf.configMount" . }}
  readOnly: true
{{- if .Values.gcsPath }}
- name: gcs-dataset-volume
  mountPath: /gcsDataset
{{- end }}
{{- if .Values.s3Path }}
- name: s3-dataset-volume
  mountPath: /s3Dataset
{{- end }}
{{- if $dist.sharedArtifactPvc }}
- name: shared-artifacts
  mountPath: {{ $dist.sharedArtifactMountPath | default "/artifacts" }}
{{- end -}}
{{- end -}}

{{/*
Shared volumes for distributed pods.
*/}}
{{- define "inference-perf.distributedVolumes" -}}
{{- $dist := .Values.distributed | default dict -}}
- name: config-volume
  configMap:
    name: {{ include "inference-perf.fullname" . }}-config
{{- if .Values.gcsPath }}
- name: gcs-dataset-volume
  emptyDir: {}
{{- end }}
{{- if .Values.s3Path }}
- name: s3-dataset-volume
  emptyDir: {}
{{- end }}
{{- if $dist.sharedArtifactPvc }}
- name: shared-artifacts
  persistentVolumeClaim:
    claimName: {{ $dist.sharedArtifactPvc }}
{{- end -}}
{{- end -}}
