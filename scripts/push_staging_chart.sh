#!/usr/bin/env bash
# Copyright 2026 The Kubernetes Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Packages deploy/inference-perf and pushes it to the staging registry as an OCI
# chart, next to the image the same Cloud Build run pushed (cloudbuild.yaml).
#
# A release tag vX.Y.Z[-pre] gives chart version X.Y.Z[-pre] and points the chart
# at registry.k8s.io/inference-perf/inference-perf:vX.Y.Z[-pre], the path the image
# is promoted to. Any other ref gives <Chart.yaml version>-<GIT_TAG> and points the
# chart at the staging image tagged GIT_TAG. The checkout is never modified.

set -o errexit -o nounset -o pipefail

: "${STAGING_REGISTRY:?STAGING_REGISTRY is the staging repository, e.g. us-central1-docker.pkg.dev/k8s-staging-images/inference-perf}"
: "${GIT_TAG:?GIT_TAG is the tag of the staging image this run pushed}"
: "${PULL_BASE_REF:?PULL_BASE_REF is the branch or tag being built}"

CHART_DIR=${CHART_DIR:-deploy/inference-perf}
HELM_VERSION=${HELM_VERSION:-v3.19.0}

work=$(mktemp -d)
trap 'rm -rf -- "${work}"' EXIT

if [[ -z ${HELM:-} ]]; then
	GOBIN="${work}/bin" go install "helm.sh/helm/v3/cmd/helm@${HELM_VERSION}"
	HELM="${work}/bin/helm"
fi

if [[ ${PULL_BASE_REF} =~ ^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]]; then
	chart_version=${PULL_BASE_REF#v}
	app_version=${PULL_BASE_REF}
	image_repository=registry.k8s.io/inference-perf/inference-perf
else
	base_version=$(sed -n 's/^version: *//p' "${CHART_DIR}/Chart.yaml")
	chart_version=${base_version}-${GIT_TAG}
	app_version=${GIT_TAG}
	image_repository=${STAGING_REGISTRY}/inference-perf
fi

cp -R "${CHART_DIR}" "${work}/inference-perf"
values="${work}/inference-perf/values.yaml"
found=$(grep -c '^    repository: ' "${values}" || true)
if [[ ${found} != 1 ]]; then
	echo "expected one job.image.repository line in ${CHART_DIR}/values.yaml, found ${found}" >&2
	exit 1
fi
sed -E "s|^(    repository: ).*|\1${image_repository}|" "${values}" >"${values}.new"
mv "${values}.new" "${values}"

"${HELM}" package "${work}/inference-perf" --version "${chart_version}" --app-version "${app_version}" -d "${work}"
gcloud auth print-access-token |
	"${HELM}" registry login "${STAGING_REGISTRY%%/*}" --username oauth2accesstoken --password-stdin
"${HELM}" push "${work}/inference-perf-${chart_version}.tgz" "oci://${STAGING_REGISTRY}/charts"
echo "pushed oci://${STAGING_REGISTRY}/charts/inference-perf:${chart_version} for image ${image_repository}:${app_version}"
