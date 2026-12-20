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

import json
import pathlib
import re
import shutil
import sys
import logging
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import Any
import pytest
import requests
import textwrap
import yaml

from utils.benchmark import pythonpath_env, run_benchmark_minimal
from utils.llm_d_inference_sim import LLMDInferenceSimRunner
from utils.testdata import extract_tarball
from inference_perf.client.modelserver.metrics import BaseMetrics, GaugeMetric
from inference_perf.client.server_metrics.base import PerfRuntimeParameters
from inference_perf.client.server_metrics.prometheus_client.base import PrometheusMetricsClient
from inference_perf.config import PrometheusClientConfig
from inference_perf.reportgen.br.v0_2.schema import BenchmarkReportV021


logger = logging.getLogger(__name__)


PROJECT_ROOT = pathlib.Path(__file__).parent.parent.parent.resolve()
MAIN_PY_PATH = PROJECT_ROOT / "inference_perf" / "main.py"

TEST_MODEL_NAME = "google/gemma-3-270m"
TEST_MODEL_TARBALL = "e2e/testdata/models/google_gemma-3-270m.tar.gz"


def is_prometheus_available() -> bool:
    return shutil.which("prometheus") is not None


# A real Prometheus scrape puts two model replicas and the runner on the same range-query time axis.
@pytest.mark.skipif(not is_prometheus_available(), reason="local environment missing prometheus")
def test_prometheus_range_collection(prometheus_server) -> None:
    body = (
        b'vllm:num_requests_waiting{replica="a"} 0\n'
        b'vllm:num_requests_waiting{replica="b"} 2\n'
        b'vllm:num_requests_running{replica="a"} 7\n'
        b'inference_perf_stage_requests_finished{stage="0"} 3\n'
    )

    class MetricsHandler(BaseHTTPRequestHandler):
        # Exposes the complete test payload as Prometheus text exposition.
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.end_headers()
            self.wfile.write(body)

    client = PrometheusMetricsClient(PrometheusClientConfig(url=prometheus_server.url))
    with ThreadingHTTPServer(("127.0.0.1", prometheus_server.sim_port), MetricsHandler) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            start = time.time()
            deadline = time.monotonic() + 20
            while client.execute_query("inference_perf_stage_requests_finished", str(time.time())) != 3:
                assert time.monotonic() < deadline, "Prometheus did not scrape the test target"
                time.sleep(0.25)
            # The range grid is anchored at start, not at the scrape. Allow a full step after it.
            time.sleep(0.1)
            runtime = PerfRuntimeParameters(
                start,
                time.time() - start,
                BaseMetrics(
                    filters=['job="llm-d-inference-sim"'],
                    custom_metrics={
                        "queue_length": GaugeMetric("vllm:num_requests_waiting"),
                        "num_requests_running": GaugeMetric("vllm:num_requests_running"),
                    },
                ),
                {},
            )
            server_series = client.collect_server_time_series(runtime, 0.1)
            runner_series = client.collect_runner_time_series(
                runtime, 0.1, ['job="llm-d-inference-sim"'], ["inference_perf_stage_requests_finished"]
            )
        finally:
            server.shutdown()
            worker.join()
    assert server_series is not None
    assert {(s.metric["__name__"], s.metric["replica"], s.values[-1][1]) for s in server_series} == {
        ("vllm:num_requests_waiting", "a", "0"),
        ("vllm:num_requests_waiting", "b", "2"),
        ("vllm:num_requests_running", "a", "7"),
    }
    assert runner_series is not None
    assert [(s.metric["__name__"], s.values[-1][1]) for s in runner_series] == [
        ("inference_perf_stage_requests_finished", "3")
    ]


# A simulator run exports both scrape targets and saves a valid BR partial
# with inline samples; stdout keeps the artifact link but not the samples.
@pytest.mark.asyncio
@pytest.mark.skipif(not LLMDInferenceSimRunner.is_available(), reason="local environment missing llm-d-inference-sim")
@pytest.mark.skipif(not is_prometheus_available(), reason="local environment missing prometheus")
async def test_prometheus_time_series_export(prometheus_server, tmp_path: pathlib.Path) -> None:
    """`raw_time_series` exports both targets' series and a BR v0.2 partial that uses them.

    The runner's own endpoint is scraped as `job="inference-perf"` by the
    fixture, which is what `runtime_metric_filters` selects.
    """
    model_path = extract_tarball(TEST_MODEL_TARBALL)

    async with LLMDInferenceSimRunner(TEST_MODEL_NAME, port=prometheus_server.sim_port) as sim:
        result = await run_benchmark_minimal(
            {
                "data": {"type": "mock"},
                "load": {"type": "constant", "stages": [{"rate": 5, "duration": 15}], "num_workers": 1},
                "api": {"type": "chat", "streaming": True},
                "server": {
                    "type": "vllm",
                    "model_name": TEST_MODEL_NAME,
                    "base_url": f"http://{sim.host}:{sim.port}",
                    "ignore_eos": True,
                },
                "observability": {"metrics": {"port": prometheus_server.runner_port, "linger_seconds": 0}},
                "tokenizer": {"pretrained_model_name_or_path": str(model_path)},
                "metrics": {"type": "prometheus", "prometheus": {"url": prometheus_server.url, "scrape_interval": 5}},
                "report": {
                    "request_lifecycle": {"summary": True},
                    "prometheus": {
                        "summary": False,
                        "per_stage": True,
                        "raw_time_series": True,
                        "raw_time_series_interval": 5,
                        "runtime_metric_filters": ['job="inference-perf"'],
                    },
                },
            },
            work_dir=tmp_path,
        )

    assert result.success, f"Benchmark failed: {result.stdout}"
    assert result.reports, "No reports produced"

    server_series = result.reports["server_prometheus_time_series.json"]
    assert server_series, "The server artifact is empty"
    assert {s["metric"]["job"] for s in server_series} == {"llm-d-inference-sim"}
    assert any(s["values"] for s in server_series), "No server sample was collected"

    runner_series = result.reports["runner_prometheus_time_series.json"]
    assert runner_series, "The runner artifact is empty"
    assert {s["metric"]["job"] for s in runner_series} == {"inference-perf"}
    assert any(s["values"] for s in runner_series), "No runner sample was collected"

    partial = result.reports["inference-perf.partial.stage_0.yaml"]
    [component] = partial["results"]["observability"]["components"]
    assert component["component_label"] == "vllm"
    assert component["raw_data_path"] == "server_prometheus_time_series.json"
    # The simulator exports these as gauges, so a single replica resolves each to one stream.
    assert component["time_series"]["num_requests_running"]["series"]
    BenchmarkReportV021.model_validate(partial)
    start_marker = "=== START_PARTIAL_BR_V0_2_STAGE_0 ==="
    end_marker = "=== END_PARTIAL_BR_V0_2_STAGE_0 ==="
    assert start_marker in result.stdout
    _, logged_yaml = result.stdout.split(start_marker, 1)
    assert end_marker in logged_yaml
    logged_partial = yaml.safe_load(logged_yaml.split(end_marker, 1)[0])
    [logged_component] = logged_partial["results"]["observability"]["components"]
    assert logged_component["raw_data_path"] == "server_prometheus_time_series.json"
    assert "time_series" not in logged_component
    BenchmarkReportV021.model_validate(logged_partial)


@pytest.mark.asyncio
@pytest.mark.skipif(not LLMDInferenceSimRunner.is_available(), reason="local environment missing llm-d-inference-sim")
@pytest.mark.skipif(not is_prometheus_available(), reason="local environment missing prometheus")
async def test_prometheus_metrics_collection(prometheus_server):
    """Verifies that inference-perf can collect metrics from Prometheus."""
    model_name = TEST_MODEL_NAME
    model_path = extract_tarball(TEST_MODEL_TARBALL)

    prometheus_url = prometheus_server.url

    async with LLMDInferenceSimRunner(model_name, port=prometheus_server.sim_port) as sim:
        # Run a short benchmark
        result = await run_benchmark_minimal(
            {
                "data": {
                    "type": "shared_prefix",
                    "shared_prefix": {
                        "num_groups": 1,
                        "num_prompts_per_group": 25,
                        "system_prompt_len": 512,
                        "question_len": 256,
                        "output_len": 256,
                    },
                },
                "load": {
                    "type": "constant",
                    "stages": [{"rate": 5, "duration": 30}],
                    "num_workers": 1,
                },
                "api": {
                    "type": "completion",
                    "streaming": True,
                },
                "server": {
                    "type": "vllm",
                    "model_name": model_name,
                    "base_url": f"http://127.0.0.1:{sim.port}",
                    "ignore_eos": True,
                },
                "tokenizer": {
                    "pretrained_model_name_or_path": str(model_path),
                },
                "metrics": {
                    "type": "prometheus",
                    "prometheus": {
                        "url": prometheus_url,
                        "scrape_interval": 5,
                    },
                },
                "report": {
                    "request_lifecycle": {
                        "summary": True,
                    },
                    "prometheus": {
                        "summary": True,
                    },
                },
            },
            executable=[sys.executable, str(MAIN_PY_PATH)],
            extra_env=pythonpath_env(PROJECT_ROOT),
        )

        # Verify benchmark succeeded before proceeding
        assert result.success, f"Benchmark failed with output: {format_content(result.stdout)}"

        # Debug and verify metrics exposed by simulator
        try:
            resp = requests.get(f"http://127.0.0.1:{sim.port}/metrics", timeout=1)
            metrics_content = resp.text
            logger.debug(f"Simulator Metrics Content: {format_content(metrics_content)}")

            # Verify simulator recorded 150 successes (rate 5 * duration 30)
            match = re.search(r"vllm:request_success(?:_total)?\{.*?\} (\d+)", metrics_content)
            assert match, "vllm:request_success(_total) not found in simulator metrics"

            sim_success_count = int(match.group(1))
            assert sim_success_count == 150, f"Expected 150 successes in simulator metrics, got {sim_success_count}"

            logger.debug("Verified 150 successes in simulator metrics")
        except Exception as e:
            logger.debug(f"Failed to get or verify simulator metrics: {e}")
            raise

    # Check if Prometheus metrics report was generated
    assert result.reports, "No reports generated"

    report_names = list(result.reports.keys())
    logger.debug(f"Generated reports: {report_names}")

    assert "summary_prometheus_metrics.json" in result.reports, f"Missing prometheus report in {report_names}"

    prom_report = result.reports["summary_prometheus_metrics.json"]
    assert prom_report, "Prometheus report is empty"
    assert isinstance(prom_report, dict), "Report should be a dictionary"

    logger.debug(f"Prometheus Report Content: {format_content(prom_report)}")

    # Assertions on content
    assert "successes" in prom_report, "Report missing 'successes' section"
    successes_obj = prom_report["successes"]

    assert "request_success_count" in successes_obj, "Missing 'request_success_count'"
    success_count = successes_obj["request_success_count"]
    logger.debug(f"Asserting request_success_count ({success_count}) is greater than 100")
    assert success_count is not None, (
        "request_success_count is missing from the report even though the simulator "
        "recorded successes; the Prometheus queries returned no series"
    )
    assert success_count > 100.0, f"Expected > 100 successes in report, got {success_count}"

    assert "rate" in successes_obj, "Missing 'rate' (requests_per_second)"
    rps = successes_obj["rate"]
    logger.debug(f"Asserting rate/requests_per_second ({rps}) is reasonable")
    assert rps is not None, "rate is missing from the report; the Prometheus queries returned no series"
    assert 3.0 < rps < 7.0, f"Expected rate around 5, got {rps}"

    lifecycle_report = result.reports.get("summary_lifecycle_metrics.json")
    if lifecycle_report:
        logger.debug(f"Lifecycle Report Content: {format_content(lifecycle_report)}")
        if lifecycle_report.get("failures", {}).get("count", 0) > 0:
            logger.debug(f"Benchmark Stdout:\n{result.stdout}")


@pytest.mark.asyncio
@pytest.mark.skipif(not LLMDInferenceSimRunner.is_available(), reason="local environment missing llm-d-inference-sim")
@pytest.mark.skipif(not is_prometheus_available(), reason="local environment missing prometheus")
async def test_prometheus_metrics_collection_chat(prometheus_server):
    """Verifies that inference-perf can collect metrics from Prometheus for Chat API."""
    model_name = TEST_MODEL_NAME
    model_path = extract_tarball(TEST_MODEL_TARBALL)

    prometheus_url = prometheus_server.url

    async with LLMDInferenceSimRunner(model_name, port=prometheus_server.sim_port) as sim:
        # Run a short benchmark with chat API
        result = await run_benchmark_minimal(
            {
                "data": {
                    "type": "mock",
                },
                "load": {
                    "type": "constant",
                    "stages": [{"rate": 5, "duration": 30}],
                    "num_workers": 1,
                },
                "api": {
                    "type": "chat",
                    "streaming": True,
                },
                "server": {
                    "type": "vllm",
                    "model_name": model_name,
                    "base_url": f"http://127.0.0.1:{sim.port}",
                    "ignore_eos": True,
                },
                "tokenizer": {
                    "pretrained_model_name_or_path": str(model_path),
                },
                "metrics": {
                    "type": "prometheus",
                    "prometheus": {
                        "url": prometheus_url,
                        "scrape_interval": 5,
                    },
                },
                "report": {
                    "request_lifecycle": {
                        "summary": True,
                    },
                    "prometheus": {
                        "summary": True,
                    },
                },
            },
            executable=[sys.executable, str(MAIN_PY_PATH)],
            extra_env=pythonpath_env(PROJECT_ROOT),
        )

        # Verify benchmark succeeded before proceeding
        assert result.success, f"Benchmark failed with output:\n{result.stdout}"

        # Debug and verify metrics exposed by simulator
        try:
            resp = requests.get(f"http://127.0.0.1:{sim.port}/metrics", timeout=1)
            metrics_content = resp.text
            logger.debug(f"Simulator Metrics Content: {format_content(metrics_content)}")

            # Verify simulator recorded 150 successes
            match = re.search(r"vllm:request_success(?:_total)?\{.*?\} (\d+)", metrics_content)
            assert match, "vllm:request_success(_total) not found in simulator metrics"
            sim_success_count = int(match.group(1))
            assert sim_success_count == 150, f"Expected 150 successes in simulator metrics, got {sim_success_count}"
            logger.debug("Verified 150 successes in simulator metrics")
        except Exception as e:
            logger.debug(f"Failed to get or verify simulator metrics: {e}")
            raise

    # Check if Prometheus metrics report was generated
    assert result.reports, "No reports generated"

    report_names = list(result.reports.keys())
    logger.debug(f"Generated reports: {report_names}")

    assert "summary_prometheus_metrics.json" in result.reports, f"Missing prometheus report in {report_names}"

    prom_report = result.reports["summary_prometheus_metrics.json"]
    assert prom_report, "Prometheus report is empty"
    assert isinstance(prom_report, dict), "Report should be a dictionary"

    logger.debug(f"Prometheus Report Content: {format_content(prom_report)}")

    # Assertions on content
    assert "successes" in prom_report, "Report missing 'successes' section"
    successes_obj = prom_report["successes"]

    assert "request_success_count" in successes_obj, "Missing 'request_success_count'"
    success_count = successes_obj["request_success_count"]
    logger.debug(f"Asserting request_success_count ({success_count}) is greater than 100")
    assert success_count is not None, (
        "request_success_count is missing from the report even though the simulator "
        "recorded successes; the Prometheus queries returned no series"
    )
    assert success_count > 100.0, f"Expected > 100 successes in report, got {success_count}"

    assert "rate" in successes_obj, "Missing 'rate' (requests_per_second)"
    rps = successes_obj["rate"]
    logger.debug(f"Asserting rate/requests_per_second ({rps}) is reasonable")
    assert rps is not None, "rate is missing from the report; the Prometheus queries returned no series"
    assert 3.0 < rps < 7.0, f"Expected rate around 5, got {rps}"


def format_content(content: str | Any) -> str:
    content_str = content if isinstance(content, str) else json.dumps(content, indent=2)
    return "\n" + textwrap.indent(content_str, "  | ")
