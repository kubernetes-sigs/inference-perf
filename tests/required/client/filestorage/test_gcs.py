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
"""Unit tests for GoogleCloudStorageClient (GCS report storage)."""

import json
from unittest.mock import MagicMock

import pytest
from google.cloud.exceptions import GoogleCloudError

from inference_perf.client.filestorage.gcs import GoogleCloudStorageClient
from inference_perf.config import GoogleCloudStorageConfig
from inference_perf.utils import ReportFile

_STORAGE_CLIENT = "inference_perf.client.filestorage.gcs.storage.Client"


class _FakeGoogleCloudError(GoogleCloudError):
    # Constructs a GoogleCloudError without invoking the untyped google-api-core initializer.
    def __init__(self, message: str) -> None:
        Exception.__init__(self, message)

    # Formats the error message cleanly for log assertions.
    def __str__(self) -> str:
        return str(self.args[0])


# Constructing with a bucket that lookup_bucket cannot find raises ValueError.
def test_init_raises_when_bucket_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_gcs = MagicMock()
    mock_gcs.lookup_bucket.return_value = None
    monkeypatch.setattr(_STORAGE_CLIENT, MagicMock(return_value=mock_gcs))

    with pytest.raises(ValueError, match="GCS bucket 'missing-bucket' does not exist or is inaccessible"):
        GoogleCloudStorageClient(GoogleCloudStorageConfig(bucket_name="missing-bucket", path="reports"))

    mock_gcs.lookup_bucket.assert_called_once_with("missing-bucket")


# Duplicate report filenames raise ValueError before looking up or uploading any blobs.
def test_save_report_rejects_duplicate_filenames(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_bucket = MagicMock()
    mock_gcs = MagicMock()
    mock_gcs.lookup_bucket.return_value = mock_bucket
    monkeypatch.setattr(_STORAGE_CLIENT, MagicMock(return_value=mock_gcs))
    storage = GoogleCloudStorageClient(GoogleCloudStorageConfig(bucket_name="bench-bucket", path="run1"))

    with pytest.raises(ValueError, match="Duplicate filenames detected"):
        storage.save_report([ReportFile("summary", {"a": 1}), ReportFile("summary", {"a": 2})])

    mock_bucket.blob.assert_not_called()


# Existing blobs are skipped without calling upload_from_string, while missing blobs upload JSON.
def test_save_report_skips_existing_and_uploads_new(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    existing_blob = MagicMock()
    existing_blob.exists.return_value = True
    new_blob = MagicMock()
    new_blob.exists.return_value = False

    mock_bucket = MagicMock()
    mock_bucket.blob.side_effect = [existing_blob, new_blob]
    mock_gcs = MagicMock()
    mock_gcs.lookup_bucket.return_value = mock_bucket
    monkeypatch.setattr(_STORAGE_CLIENT, MagicMock(return_value=mock_gcs))

    storage = GoogleCloudStorageClient(
        GoogleCloudStorageConfig(bucket_name="bench-bucket", path="run1", report_file_prefix="pfx_")
    )
    with caplog.at_level("INFO"):
        storage.save_report([ReportFile("existing", {"v": 1}), ReportFile("fresh", {"v": 2})])

    assert [call.args[0] for call in mock_bucket.blob.call_args_list] == ["run1/pfx_existing.json", "run1/pfx_fresh.json"]
    existing_blob.upload_from_string.assert_not_called()
    new_blob.upload_from_string.assert_called_once_with(json.dumps({"v": 2}), content_type="application/json")
    assert "Skipping upload: gs://bench-bucket/run1/pfx_existing.json already exists" in caplog.text
    assert "Uploaded gs://bench-bucket/run1/pfx_fresh.json" in caplog.text


# A GoogleCloudError during upload is logged and does not stop remaining reports from uploading.
def test_save_report_logs_google_cloud_error_and_continues(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    failing_blob = MagicMock()
    failing_blob.exists.return_value = False
    failing_blob.upload_from_string.side_effect = _FakeGoogleCloudError("quota exceeded")

    ok_blob = MagicMock()
    ok_blob.exists.return_value = False

    mock_bucket = MagicMock()
    mock_bucket.blob.side_effect = [failing_blob, ok_blob]
    mock_gcs = MagicMock()
    mock_gcs.lookup_bucket.return_value = mock_bucket
    monkeypatch.setattr(_STORAGE_CLIENT, MagicMock(return_value=mock_gcs))

    storage = GoogleCloudStorageClient(GoogleCloudStorageConfig(bucket_name="bench-bucket", path="run1"))
    with caplog.at_level("ERROR"):
        storage.save_report([ReportFile("first", {"a": 1}), ReportFile("second", {"b": 2})])

    assert "Failed to upload run1/first.json:" in caplog.text
    assert "quota exceeded" in caplog.text
    ok_blob.upload_from_string.assert_called_once_with(json.dumps({"b": 2}), content_type="application/json")


# An object name has no leading slash, as in S3: path "" uploads to "summary.json" and path "/runs/a" to
# "runs/a/summary.json". A path without one, "runs/a", is used as it is.
@pytest.mark.parametrize(
    ("path", "blob_name"),
    [("", "summary.json"), ("/runs/a", "runs/a/summary.json"), ("runs/a", "runs/a/summary.json")],
)
def test_save_report_strips_leading_slash(monkeypatch: pytest.MonkeyPatch, path: str, blob_name: str) -> None:
    mock_bucket = MagicMock()
    mock_bucket.blob.return_value.exists.return_value = False
    mock_gcs = MagicMock()
    mock_gcs.lookup_bucket.return_value = mock_bucket
    monkeypatch.setattr(_STORAGE_CLIENT, MagicMock(return_value=mock_gcs))
    storage = GoogleCloudStorageClient(GoogleCloudStorageConfig(bucket_name="bench-bucket", path=path))

    storage.save_report([ReportFile("summary", {"v": 1})])

    mock_bucket.blob.assert_called_once_with(blob_name)
