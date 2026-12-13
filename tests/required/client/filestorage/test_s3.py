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
"""Unit tests for SimpleStorageServiceClient (S3 report storage)."""

import json
from unittest.mock import MagicMock

import pytest
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError

from inference_perf.client.filestorage.s3 import SimpleStorageServiceClient, _build_boto_config
from inference_perf.config import SimpleStorageServiceConfig
from inference_perf.utils import ReportFile

_BOTO3_CLIENT = "inference_perf.client.filestorage.s3.boto3.client"


# Builds a mock boto3 S3 client wired with real botocore ClientError on client.exceptions.
def _make_boto_client() -> MagicMock:
    client = MagicMock()
    client.exceptions.ClientError = ClientError
    return client


# _build_boto_config returns None for None and sets s3.addressing_style when a style is provided.
def test_build_boto_config() -> None:
    assert _build_boto_config(None) is None
    cfg = _build_boto_config("virtual")
    assert isinstance(cfg, BotoConfig)
    assert cfg.s3 == {"addressing_style": "virtual"}


# Default S3 config invokes boto3.client("s3") with no optional kwargs and records bucket_name.
def test_init_with_minimal_config(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_boto_client = _make_boto_client()
    factory = MagicMock(return_value=mock_boto_client)
    monkeypatch.setattr(_BOTO3_CLIENT, factory)

    config = SimpleStorageServiceConfig(bucket_name="bench-bucket", path="run1")
    storage = SimpleStorageServiceClient(config)

    assert storage.output_bucket == "bench-bucket"
    assert storage.client is mock_boto_client
    factory.assert_called_once_with("s3")


# Optional endpoint_url, region_name, and addressing_style are forwarded to boto3.client.
def test_init_forwards_optional_endpoint_region_and_addressing_style(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_boto_client = _make_boto_client()
    factory = MagicMock(return_value=mock_boto_client)
    monkeypatch.setattr(_BOTO3_CLIENT, factory)

    config = SimpleStorageServiceConfig(
        bucket_name="compat-bucket",
        path="reports",
        endpoint_url="https://s3.example.com",
        region_name="us-west-2",
        addressing_style="path",
    )
    SimpleStorageServiceClient(config)

    factory.assert_called_once()
    args, kwargs = factory.call_args
    assert args == ("s3",)
    assert kwargs["endpoint_url"] == "https://s3.example.com"
    assert kwargs["region_name"] == "us-west-2"
    assert isinstance(kwargs["config"], BotoConfig)
    assert kwargs["config"].s3 == {"addressing_style": "path"}


# Duplicate report filenames raise ValueError before issuing any head_object or put_object calls.
def test_save_report_rejects_duplicate_filenames(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_boto_client = _make_boto_client()
    monkeypatch.setattr(_BOTO3_CLIENT, MagicMock(return_value=mock_boto_client))
    storage = SimpleStorageServiceClient(SimpleStorageServiceConfig(bucket_name="b", path="p"))

    with pytest.raises(ValueError, match="Duplicate filenames detected"):
        storage.save_report([ReportFile("summary", {"a": 1}), ReportFile("summary", {"a": 2})])

    mock_boto_client.head_object.assert_not_called()
    mock_boto_client.put_object.assert_not_called()


# When head_object succeeds, save_report skips put_object and logs that the object already exists.
def test_save_report_skips_existing_object(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    mock_boto_client = _make_boto_client()
    monkeypatch.setattr(_BOTO3_CLIENT, MagicMock(return_value=mock_boto_client))
    storage = SimpleStorageServiceClient(
        SimpleStorageServiceConfig(bucket_name="my-bucket", path="dir", report_file_prefix="pre_")
    )

    with caplog.at_level("INFO"):
        storage.save_report([ReportFile("summary", {"ok": True})])

    mock_boto_client.head_object.assert_called_once_with(Bucket="my-bucket", Key="dir/pre_summary.json")
    mock_boto_client.put_object.assert_not_called()
    assert "Skipping upload: s3://my-bucket/dir/pre_summary.json already exists" in caplog.text


# When head_object returns 404, save_report uploads JSON with leading slashes stripped from the key.
def test_save_report_uploads_on_404_and_strips_leading_slash(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    mock_boto_client = _make_boto_client()
    mock_boto_client.head_object.side_effect = ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, "HeadObject")
    monkeypatch.setattr(_BOTO3_CLIENT, MagicMock(return_value=mock_boto_client))
    storage = SimpleStorageServiceClient(SimpleStorageServiceConfig(bucket_name="my-bucket", path=""))

    with caplog.at_level("INFO"):
        storage.save_report([ReportFile("stage_0", {"count": 42})])

    mock_boto_client.head_object.assert_called_once_with(Bucket="my-bucket", Key="stage_0.json")
    mock_boto_client.put_object.assert_called_once_with(
        Bucket="my-bucket",
        Key="stage_0.json",
        Body=json.dumps({"count": 42}),
        ContentType="application/json",
    )
    assert "Uploaded s3://my-bucket/stage_0.json" in caplog.text


# Forbidden and server-error HEAD responses are logged and must not trigger a write.
@pytest.mark.parametrize(
    ("code", "status", "message"),
    [("403", 403, "Forbidden"), ("AccessDenied", 403, "Access Denied"), ("500", 500, "Internal Server Error")],
)
def test_save_report_skips_and_logs_failed_head(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, code: str, status: int, message: str
) -> None:
    mock_boto_client = _make_boto_client()
    mock_boto_client.head_object.side_effect = ClientError(
        {"Error": {"Code": code, "Message": message}, "ResponseMetadata": {"HTTPStatusCode": status}}, "HeadObject"
    )
    monkeypatch.setattr(_BOTO3_CLIENT, MagicMock(return_value=mock_boto_client))
    storage = SimpleStorageServiceClient(SimpleStorageServiceConfig(bucket_name="my-bucket", path="reports"))

    storage.save_report([ReportFile("summary", {"ok": True})])

    mock_boto_client.head_object.assert_called_once_with(Bucket="my-bucket", Key="reports/summary.json")
    mock_boto_client.put_object.assert_not_called()
    assert any(
        record.levelname == "ERROR"
        and "s3://my-bucket/reports/summary.json" in record.getMessage()
        and f"({code}) when calling the HeadObject operation" in record.getMessage()
        for record in caplog.records
    )


# A forbidden first key does not prevent uploading a second key that returns 404.
def test_save_report_continues_after_failed_head(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_boto_client = _make_boto_client()
    mock_boto_client.head_object.side_effect = [
        ClientError({"Error": {"Code": "403", "Message": "Forbidden"}}, "HeadObject"),
        ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, "HeadObject"),
    ]
    monkeypatch.setattr(_BOTO3_CLIENT, MagicMock(return_value=mock_boto_client))
    storage = SimpleStorageServiceClient(SimpleStorageServiceConfig(bucket_name="my-bucket", path="reports"))

    storage.save_report([ReportFile("first", {"n": 1}), ReportFile("second", {"n": 2})])

    mock_boto_client.put_object.assert_called_once_with(
        Bucket="my-bucket", Key="reports/second.json", Body=json.dumps({"n": 2}), ContentType="application/json"
    )


# A put_object failure is logged and does not abort uploading remaining reports in the batch.
def test_save_report_logs_upload_failure_and_continues(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    mock_boto_client = _make_boto_client()
    mock_boto_client.head_object.side_effect = ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, "HeadObject")
    mock_boto_client.put_object.side_effect = [RuntimeError("boom"), None]
    monkeypatch.setattr(_BOTO3_CLIENT, MagicMock(return_value=mock_boto_client))
    storage = SimpleStorageServiceClient(SimpleStorageServiceConfig(bucket_name="my-bucket", path="reports"))

    with caplog.at_level("ERROR"):
        storage.save_report([ReportFile("first", {"n": 1}), ReportFile("second", {"n": 2})])

    assert mock_boto_client.put_object.call_count == 2
    assert "Failed to upload reports/first.json: boom" in caplog.text
