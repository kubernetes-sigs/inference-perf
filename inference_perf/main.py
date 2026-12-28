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
import logging
import sys
from argparse import ArgumentParser

import yaml
from inference_perf.analysis.analyze import AnalysisOptionError, analyze_reports
from inference_perf.analysis.label_slices import analyze_label_slices
from inference_perf.utils.mp_context import MP_CONTEXT, start_forkserver
from typing import Callable, List, Optional, Sequence
from inference_perf.client.modelserver.tgi_client import TGImodelServerClient
from inference_perf.client.modelserver.ollama_client import OllamaModelServerClient
from inference_perf.datagen.base import BaseGenerator
from inference_perf.loadgen import LoadGenerator
from inference_perf.metrics import SessionMetricsCollector
from inference_perf.config import (
    APIType,
    BatchLoadStage,
    Config,
    DataGenType,
    LoadType,
    MetricsClientType,
    ModelServerType,
    ReportConfig,
    RuntimeMetricsConfig,
    StandardLoadStage,
    ConcurrentLoadStage,
    LoadStage,
    TraceFormat,
    read_config,
)
from inference_perf.datagen import (
    MockDataGenerator,
    MooncakeTraceDataGenerator,
    HFShareGPTDataGenerator,
    SyntheticDataGenerator,
    MultimodalDataGenerator,
    RandomDataGenerator,
    SharedPrefixDataGenerator,
    CNNDailyMailDataGenerator,
    InfinityInstructDataGenerator,
    BillsumConversationsDataGenerator,
    OTelTraceReplayDataGenerator,
    WekaTraceReplayDataGenerator,
    TraceLabTraceReplayDataGenerator,
    SyntheticAgenticDataGenerator,
    ConversationReplayDataGenerator,
    VisionArenaDataGenerator,
)
from inference_perf.client.modelserver import (
    ModelServerClient,
    vLLMModelServerClient,
    SGlangModelServerClient,
    MockModelServerClient,
)
from inference_perf.client.server_metrics.base import ServerMetricsClient, PerfRuntimeParameters, StageRuntimeInfo
from inference_perf.client.server_metrics.prometheus_client import (
    PrometheusMetricsClient,
    GoogleManagedPrometheusMetricsClient,
)
from inference_perf.client.filestorage import (
    StorageClient,
    GoogleCloudStorageClient,
    LocalStorageClient,
    SimpleStorageServiceClient,
)
from inference_perf.metrics.request_collector import (
    RequestMetricCollector,
    LocalRequestMetricCollector,
    MultiprocessRequestMetricCollector,
)
from inference_perf.circuit_breaker import feed_breakers, init_circuit_breakers
from inference_perf.observability.metrics import PrometheusMetricsServer, RunContext, build_metrics
from inference_perf.observability.metrics.prometheus import linger_until
from inference_perf.reportgen import ReportGenerator
from inference_perf.reportgen.br.v0_2.partial_report import without_inline_time_series
from inference_perf.reportgen.metric_time_series import MetricTimeSeriesCollector
from inference_perf.reportgen.stack_record import StackRecordCaptureAdapter
from inference_perf.utils import CustomTokenizer, ReportFile, add_global_args, add_pydantic_args, unflatten_dict
from inference_perf.utils.cli_summary import extract_stage_id, print_summary_table
from inference_perf.observability.logging import setup_logging
import asyncio
import time

logger = logging.getLogger(__name__)


def sync_tokenizer_config(config: Config, client: ModelServerClient) -> None:
    """Copy the tokenizer a client resolved back into the run config.

    Report generation builds its own tokenizer from ``config.tokenizer``
    (ReportGenerator._build_tokenizer), so a run that let the client resolve one -- a
    detected model name, or the ``/v1/models`` entry's ``root`` behind a served alias --
    would otherwise report with no tokenizer and silently skip the streamed
    token-timing correction. A config that already pins a path is left alone.
    """
    if config.tokenizer is not None and config.tokenizer.pretrained_model_name_or_path:
        return
    if client.tokenizer_config is not None:
        config.tokenizer = client.tokenizer_config


def max_stage_requests(stages: Sequence[LoadStage]) -> int:
    """The most records a single stage draws from the data generator, which starts its data over each stage."""
    max_requests = 0
    for stage in stages:
        if isinstance(stage, StandardLoadStage):
            max_requests = max(max_requests, stage.expected_requests)
        elif isinstance(stage, ConcurrentLoadStage):
            max_requests = max(max_requests, stage.num_requests)
        elif isinstance(stage, BatchLoadStage):
            # One record per line of each of the stage's batches.
            max_requests = max(max_requests, sum(job.batch_size for job in stage.batches))
    return max_requests


def log_metrics_endpoint_failure(metrics_config: RuntimeMetricsConfig, error: OSError) -> None:
    """Report a metrics endpoint that would not bind, without failing the run.

    Observability must not fail the run it observes: the benchmark and its
    reports are unaffected, only the scrape endpoint is missing. It is still an
    error, since the endpoint only runs when someone asked for it.
    """
    logger.error(
        "Could not start the runtime metrics endpoint on port %d: %s. The run continues without it. "
        "Set observability.metrics.port to choose another port.",
        metrics_config.port,
        error,
    )


def stop_runtime_metrics(
    server: Optional[PrometheusMetricsServer],
    linger_seconds: float,
    run_end: float,
    interrupted: Callable[[], bool],
) -> None:
    """Keep the metrics endpoint up until ``linger_seconds`` after the run ended, then stop it.

    ``run_end`` is a ``time.monotonic()`` reading taken when the load finished, so
    the time already spent on reports counts toward the linger and the wait never
    delays them. A run that was interrupted does not linger.
    """
    if server is None:
        return
    if not interrupted():
        linger_until(run_end + linger_seconds, interrupted)
    server.stop()


class InferencePerfRunner:
    def __init__(
        self,
        client: ModelServerClient,
        loadgen: LoadGenerator,
        reportgen: ReportGenerator,
        storage_clients: List[StorageClient],
        report_config: ReportConfig,
    ) -> None:
        self.client = client
        self.loadgen = loadgen
        self.reportgen = reportgen
        self.storage_clients = storage_clients
        self.report_config = report_config
        # Write each stage's reports when it ends, so a run that dies later
        # (e.g. OOMKilled) keeps the stages it completed.
        self.loadgen.after_stage = self.save_stage_reports

    def run(self) -> None:
        async def _run() -> None:
            # Start the collector, which will gather metrics from the model_server_client
            async with self.reportgen.get_metrics_collector().start():
                # Generate load that is sent to inference endpoint
                await self.loadgen.run(self.client)

        asyncio.run(_run())

    def generate_reports(self, report_config: ReportConfig, runtime_parameters: PerfRuntimeParameters) -> List[ReportFile]:
        return asyncio.run(self.reportgen.generate_reports(report_config=report_config, runtime_parameters=runtime_parameters))

    def save_reports(self, reports: List[ReportFile]) -> None:
        for storage_client in self.storage_clients:
            storage_client.save_report(reports)

    async def save_stage_reports(self, stage_info: StageRuntimeInfo) -> None:
        reports = await self.reportgen.generate_stage_reports(self.report_config, stage_info)
        if not reports:
            return
        # The config doesn't change once the run starts. It goes out with every
        # stage so the reports a dead run leaves behind come with it, even if an
        # earlier stage failed to save it.
        reports.append(self.reportgen.generate_config_report())
        await asyncio.to_thread(self._save_reports_to_each_client, reports)

    def _save_reports_to_each_client(self, reports: List[ReportFile]) -> None:
        for storage_client in self.storage_clients:
            # A storage client that fails must not keep the reports from the others.
            try:
                storage_client.save_report(reports)
            except Exception:
                logger.exception("Saving stage reports with %s failed", type(storage_client).__name__)

    def stop(self) -> None:
        asyncio.run(self.loadgen.stop())


def main_cli() -> None:
    # The load generator pins its own ``forkserver`` multiprocessing context
    # (see inference_perf.utils.mp_context), so the process-global default start
    # method is no longer relied upon and is intentionally left untouched here.

    # Parse command line arguments
    parser = ArgumentParser()
    base_args = add_global_args(parser)
    add_pydantic_args(parser, Config)

    args = parser.parse_args()

    setup_logging(args.log_level)

    if args.analyze and len(args.analyze) > 0:
        try:
            # Before the charts: grouping needs neither matplotlib nor the per-stage reports.
            if args.analyze_group_by_labels:
                analyze_label_slices(args.analyze, args.analyze_group_by_labels)
            analyzed = analyze_reports(
                args.analyze,
                args.unified_analysis_dir,
                labels=args.analyze_labels,
                rate=args.analyze_rate,
                latency_stat=args.analyze_latency_stat,
            )
        except AnalysisOptionError as e:
            parser.error(str(e))
        # analyze_reports logged why it stopped. Exit 1, so a script that runs --analyze sees it.
        # With --analyze-group-by-labels the grouping succeeded, and it needs neither matplotlib
        # nor the per-stage reports, so the command exits 0 as before.
        if not analyzed and not args.analyze_group_by_labels:
            sys.exit(1)
        return
    if args.analyze_group_by_labels:
        parser.error("--analyze-group-by-labels needs --analyze with the report directories to group.")

    cli_overrides_flat = {k: v for k, v in vars(args).items() if k not in base_args}
    cli_overrides = unflatten_dict(cli_overrides_flat)

    config = read_config(args.config_file, cli_overrides)

    # Set stage rates to high values if using concurrent load type
    if config.load.type == LoadType.CONCURRENT:
        # The validation is now handled by Pydantic in the config classes
        # Convert ConcurrentLoadStage to have rate/duration for load generation
        for stage in config.load.stages:
            if isinstance(stage, ConcurrentLoadStage):
                # Generate all of the requests in the span of a second (enqueuing everything) to saturate workers
                stage.duration = 1
                stage.rate = stage.num_requests
        # Set to 0 to show that worker_max_concurrency was not relevant in concurrent load type
        config.load.worker_max_concurrency = 0
    # Note: StandardLoadStage validation is automatically handled by Pydantic

    # Define Circuit Breakers
    if config.circuit_breakers:
        init_circuit_breakers(config.circuit_breakers)

    # Define Metrics Client
    metrics_client: Optional[ServerMetricsClient] = None
    if config.metrics:
        if config.metrics.type == MetricsClientType.PROMETHEUS and config.metrics.prometheus:
            if config.metrics.prometheus.google_managed:
                metrics_client = GoogleManagedPrometheusMetricsClient(config.metrics.prometheus)
            else:
                metrics_client = PrometheusMetricsClient(config=config.metrics.prometheus)

    # Define Storage Clients
    storage_clients: List[StorageClient] = []
    if config.storage:
        if config.storage.local_storage:
            storage_clients.append(LocalStorageClient(config=config.storage.local_storage))
        if config.storage.google_cloud_storage:
            storage_clients.append(GoogleCloudStorageClient(config=config.storage.google_cloud_storage))
        if config.storage.simple_storage_service:
            storage_clients.append(SimpleStorageServiceClient(config=config.storage.simple_storage_service))

    # Define Report Generator
    collector: RequestMetricCollector
    if config.load.num_workers > 0:
        collector = MultiprocessRequestMetricCollector()
    else:
        collector = LocalRequestMetricCollector()
    if config.circuit_breakers:
        collector.add_observer(feed_breakers)
    reportgen = ReportGenerator(metrics_client, collector, config=config)

    # Runtime metrics inference-perf exports about itself. The hub always runs
    # in-process (it feeds the collector observer and stage hooks); the HTTP
    # exposition endpoint starts only when observability.metrics is set.
    metrics_hub = build_metrics(config)
    collector.add_observer(metrics_hub.observe_request)

    # Create tokenizer based on tokenizer config
    tokenizer: Optional[CustomTokenizer] = None
    if config.tokenizer and config.tokenizer.pretrained_model_name_or_path:
        try:
            tokenizer = CustomTokenizer(config.tokenizer)
        except Exception as e:
            raise Exception("Tokenizer initialization failed") from e

    # Define Model Server Client
    model_server_client: ModelServerClient
    if config.server:
        # Resolved once here, at the boundary between the config and the clients:
        # the config holds the key as a secret, the client sends it as a header.
        api_key = config.server.api_key.get_secret_value() if config.server.api_key else None
        if config.server.type == ModelServerType.VLLM:
            model_server_client = vLLMModelServerClient(
                reportgen.get_metrics_collector(),
                api_config=config.api,
                uri=config.server.base_url,
                model_name=config.server.model_name,
                tokenizer_config=config.tokenizer,
                ignore_eos=config.server.ignore_eos,
                max_tcp_connections=config.load.worker_max_tcp_connections,
                additional_filters=config.metrics.prometheus.filters if config.metrics and config.metrics.prometheus else [],
                api_key=api_key,
                timeout=config.load.request_timeout,
                request_retries=config.load.request_retries,
                request_retry_backoff_sec=config.load.request_retry_backoff_sec,
                cert_path=config.server.cert_path,
                key_path=config.server.key_path,
                lora_config=config.load.lora_traffic_split,
                wait_for=config.server.wait_for,
                readiness_timeout_sec=config.server.wait_timeout,
            )
            # vllm_client supports inferring the tokenizer
            tokenizer = model_server_client.tokenizer
        if config.server.type == ModelServerType.SGLANG:
            model_server_client = SGlangModelServerClient(
                reportgen.get_metrics_collector(),
                api_config=config.api,
                uri=config.server.base_url,
                model_name=config.server.model_name,
                tokenizer_config=config.tokenizer,
                ignore_eos=config.server.ignore_eos,
                max_tcp_connections=config.load.worker_max_tcp_connections,
                additional_filters=config.metrics.prometheus.filters if config.metrics and config.metrics.prometheus else [],
                api_key=api_key,
                timeout=config.load.request_timeout,
                request_retries=config.load.request_retries,
                request_retry_backoff_sec=config.load.request_retry_backoff_sec,
                cert_path=config.server.cert_path,
                key_path=config.server.key_path,
                lora_config=config.load.lora_traffic_split,
                wait_for=config.server.wait_for,
                readiness_timeout_sec=config.server.wait_timeout,
            )
            # sglang_client supports inferring the tokenizer
            tokenizer = model_server_client.tokenizer
        if config.server.type == ModelServerType.TGI:
            model_server_client = TGImodelServerClient(
                reportgen.get_metrics_collector(),
                api_config=config.api,
                uri=config.server.base_url,
                model_name=config.server.model_name,
                tokenizer_config=config.tokenizer,
                ignore_eos=config.server.ignore_eos,
                max_tcp_connections=config.load.worker_max_tcp_connections,
                additional_filters=config.metrics.prometheus.filters if config.metrics and config.metrics.prometheus else [],
                api_key=api_key,
                timeout=config.load.request_timeout,
                request_retries=config.load.request_retries,
                request_retry_backoff_sec=config.load.request_retry_backoff_sec,
                cert_path=config.server.cert_path,
                key_path=config.server.key_path,
                lora_config=config.load.lora_traffic_split,
                wait_for=config.server.wait_for,
                readiness_timeout_sec=config.server.wait_timeout,
            )
            # tgi_client supports inferring the tokenizer
            tokenizer = model_server_client.tokenizer
        if config.server.type == ModelServerType.OLLAMA:
            model_server_client = OllamaModelServerClient(
                reportgen.get_metrics_collector(),
                api_config=config.api,
                uri=config.server.base_url,
                model_name=config.server.model_name,
                tokenizer_config=config.tokenizer,
                ignore_eos=config.server.ignore_eos,
                max_tcp_connections=config.load.worker_max_tcp_connections,
                additional_filters=config.metrics.prometheus.filters if config.metrics and config.metrics.prometheus else [],
                api_key=api_key,
                timeout=config.load.request_timeout,
                request_retries=config.load.request_retries,
                request_retry_backoff_sec=config.load.request_retry_backoff_sec,
                cert_path=config.server.cert_path,
                key_path=config.server.key_path,
                lora_config=config.load.lora_traffic_split,
                wait_for=config.server.wait_for,
                readiness_timeout_sec=config.server.wait_timeout,
            )
            # the tokenizer comes from tokenizer.pretrained_model_name_or_path or the model name
            tokenizer = model_server_client.tokenizer
        if config.server.type == ModelServerType.MOCK:
            model_server_client = MockModelServerClient(
                reportgen.get_metrics_collector(),
                api_config=config.api,
                timeout=config.load.request_timeout,
                request_retries=config.load.request_retries,
                request_retry_backoff_sec=config.load.request_retry_backoff_sec,
            )
            # Don't overwrite tokenizer if mock client doesn't provide one
            if model_server_client.tokenizer is not None:
                tokenizer = model_server_client.tokenizer
        # The client resolved the run's tokenizer; report generation rebuilds its own
        # from the config, so hand it over here.
        sync_tokenizer_config(config, model_server_client)
    else:
        raise Exception("model server client config missing")

    # Check load exists so datagen can derive total_count from the
    # stage configurations.
    if config.load is None:
        raise Exception("load config missing")

    if len(config.load.stages) == 0 and config.load.sweep is None:
        raise Exception("Load stages must be configured, or sweep must be configured")

    # The first worker or manager start would do this too. Starting here lets the server's
    # preload run while the tokenizer and datagen load.
    if config.load.num_workers > 0:
        start_forkserver()

    # Create multiprocessing manager for session replay datagens if needed.
    # Must be created before workers are started, and from the same context as
    # the workers so its proxies are usable across the worker boundary.
    mp_manager = None
    if (
        config.data
        and config.data.type
        in (
            DataGenType.OTelTraceReplay,
            DataGenType.WekaTraceReplay,
            DataGenType.TraceLabTraceReplay,
            DataGenType.SyntheticAgentic,
        )
        and config.load.num_workers > 0
    ):
        mp_manager = MP_CONTEXT.Manager()

    datagen: BaseGenerator
    if config.data:
        # Common checks for generators that require a tokenizer / distribution
        if config.data.type in set(
            {
                DataGenType.ShareGPT,
                DataGenType.Synthetic,
                DataGenType.Random,
                DataGenType.CNNDailyMail,
                DataGenType.InfinityInstruct,
                DataGenType.BillsumConversations,
                DataGenType.OTelTraceReplay,
                DataGenType.WekaTraceReplay,
                DataGenType.TraceLabTraceReplay,
                DataGenType.SyntheticAgentic,
                DataGenType.ConversationReplay,
            }
        ):
            if tokenizer is None:
                raise Exception(
                    f"{config.data.type.value} data generator requires a configured tokenizer. "
                    "Please ensure a valid tokenizer is configured in the 'tokenizer' section of your config file."
                )

        # How many values the synthetic/random datagens must pre-generate,
        # derived from the load stages. Passed to the datagen rather than
        # written back onto the (already validated) config object; the datagen
        # combines it with any user-supplied total_count on the distribution.
        sample_count: Optional[int] = None
        if config.data.type in [DataGenType.Synthetic, DataGenType.Random]:
            if config.data.trace is None:
                is_audio_api = config.api.type in (APIType.AudioTranscription, APIType.AudioTranslation)
                if config.data.input_distribution is None and not is_audio_api:
                    raise Exception(
                        f"{config.data.type.value} data generator requires 'input_distribution' to be configured if no trace config is provided"
                    )
                # Embeddings, rerank, generative scoring and pooling requests generate no output, and audio endpoints
                # take clip durations from data.multimodal.audio instead of token distributions.
                if config.data.output_distribution is None and config.api.type not in (
                    APIType.Embeddings,
                    APIType.Rerank,
                    APIType.AudioTranscription,
                    APIType.AudioTranslation,
                    APIType.VLLMGenerativeScoring,
                    APIType.Pooling,
                ):
                    raise Exception(
                        f"{config.data.type.value} data generator requires 'output_distribution' to be configured if no trace config is provided"
                    )

                sweep_requests = config.load.sweep.num_requests if config.load.sweep is not None else 0
                sample_count = max(max_stage_requests(config.load.stages), sweep_requests) + 1

        if config.data.type == DataGenType.SharedPrefix and config.data.shared_prefix is None:
            raise Exception(f"{config.data.type.value} data generator requires 'shared_prefix' to be configured")

        if config.data.type == DataGenType.ConversationReplay and config.data.conversation_replay is None:
            raise Exception(f"{config.data.type.value} data generator requires 'conversation_replay' to be configured")

        if config.data.type == DataGenType.VisionArena and config.data.visionarena is None:
            raise Exception(f"{config.data.type.value} data generator requires 'visionarena' to be configured")

        if config.data.type == DataGenType.ShareGPT:
            datagen = HFShareGPTDataGenerator(config.api, config.data, tokenizer)
        elif config.data.type == DataGenType.CNNDailyMail:
            datagen = CNNDailyMailDataGenerator(config.api, config.data, tokenizer)
        elif config.data.type == DataGenType.Synthetic:
            if config.data.multimodal:
                datagen = MultimodalDataGenerator(config.api, config.data, tokenizer, seed=config.load.base_seed)
            else:
                datagen = SyntheticDataGenerator(
                    config.api, config.data, tokenizer, seed=config.load.base_seed, total_count=sample_count
                )
        elif config.data.type == DataGenType.Random and config.data.trace and config.data.trace.format == TraceFormat.MOONCAKE:
            datagen = MooncakeTraceDataGenerator(config.api, config.data, tokenizer, seed=config.load.base_seed)
        elif config.data.type == DataGenType.Random:
            datagen = RandomDataGenerator(
                config.api, config.data, tokenizer, seed=config.load.base_seed, total_count=sample_count
            )
        elif config.data.type == DataGenType.SharedPrefix:
            datagen = SharedPrefixDataGenerator(config.api, config.data, tokenizer, seed=config.load.base_seed)
        elif config.data.type == DataGenType.ConversationReplay:
            datagen = ConversationReplayDataGenerator(config.api, config.data, tokenizer)
        elif config.data.type == DataGenType.InfinityInstruct:
            datagen = InfinityInstructDataGenerator(config.api, config.data, tokenizer)
        elif config.data.type == DataGenType.BillsumConversations:
            datagen = BillsumConversationsDataGenerator(config.api, config.data, tokenizer)
        elif config.data.type == DataGenType.VisionArena:
            datagen = VisionArenaDataGenerator(config.api, config.data, tokenizer)
        elif config.data.type == DataGenType.OTelTraceReplay:
            datagen = OTelTraceReplayDataGenerator(
                config.api, config.data, tokenizer, mp_manager, config.load.base_seed, num_workers=config.load.num_workers
            )
        elif config.data.type == DataGenType.WekaTraceReplay:
            datagen = WekaTraceReplayDataGenerator(
                config.api, config.data, tokenizer, mp_manager, config.load.base_seed, num_workers=config.load.num_workers
            )
        elif config.data.type == DataGenType.TraceLabTraceReplay:
            datagen = TraceLabTraceReplayDataGenerator(
                config.api, config.data, tokenizer, mp_manager, config.load.base_seed, num_workers=config.load.num_workers
            )
        elif config.data.type == DataGenType.SyntheticAgentic:
            datagen = SyntheticAgenticDataGenerator(
                config.api, config.data, tokenizer, mp_manager, config.load.base_seed, num_workers=config.load.num_workers
            )
        else:
            datagen = MockDataGenerator(config.api, config.data, tokenizer)
    else:
        raise Exception("data config missing")

    # Create session metrics collector only for session-replay workflows
    session_metrics_collector = None
    if config.data and config.data.type in (
        DataGenType.OTelTraceReplay,
        DataGenType.WekaTraceReplay,
        DataGenType.TraceLabTraceReplay,
        DataGenType.SyntheticAgentic,
    ):
        session_metrics_collector = SessionMetricsCollector()

    # Define LoadGenerator with session metrics collector
    if isinstance(metrics_client, PrometheusMetricsClient) and config.report.prometheus and config.report.prometheus.per_stage:
        config.load.interval = max(config.load.interval, metrics_client.scrape_interval)
    loadgen = LoadGenerator(
        datagen,
        config.load,
        session_metrics_collector,
        stage_observer=metrics_hub,
        metrics_registry=metrics_hub.registry,
        use_server_output_tokens=config.report.request_lifecycle.use_server_output_tokens,
    )

    # A stop condition over measured terms reads results the way the circuit
    # breakers do: from the collector's observer path, in this process.
    collector.add_observer(loadgen.observe_result)

    # Wire session metrics collector into reportgen if it exists
    if session_metrics_collector:
        reportgen.session_metrics_collector = session_metrics_collector

    # Setup Perf Test Runner
    perfrunner = InferencePerfRunner(model_server_client, loadgen, reportgen, storage_clients, config.report)

    metrics_server: Optional[PrometheusMetricsServer] = None
    metrics_config = config.observability.metrics
    if metrics_config is not None:
        # Every interface, since a scraper reaches a pod or a docker -p container by its
        # IP. Setting the block is the opt-in, so a run that never asked exposes nothing.
        metrics_server = PrometheusMetricsServer(metrics_hub.registry, port=metrics_config.port, addr="0.0.0.0")
        try:
            metrics_server.start()
            logger.info("Runtime metrics served at http://0.0.0.0:%d/metrics", metrics_server.bound_port)
        except OSError as e:
            log_metrics_endpoint_failure(metrics_config, e)
            metrics_server = None

    start_time = time.time()
    metrics_hub.on_run_start(
        RunContext(
            config=config,
            in_flight_requests=loadgen.in_flight_requests,
            requests_by_phase=loadgen.requests_by_phase,
            stage_count=loadgen.stage_count,
        )
    )

    # Optional StackRecord capture + MetricTimeSeries Parquet collection powered by llmd-benchmark-report.
    mts_enabled = bool(config.report and config.report.metric_time_series and config.report.metric_time_series.enabled)
    mts_collector: Optional[MetricTimeSeriesCollector] = None
    if mts_enabled:
        local_dir = (
            config.storage.local_storage.path
            if config.storage and config.storage.local_storage and config.storage.local_storage.path
            else "."
        )
        mts_collector = MetricTimeSeriesCollector.from_config(
            config,
            base_dir=local_dir,
            metrics_registry=metrics_hub.registry,
        )
        mts_collector.start()

    mts_active = mts_collector is not None and mts_collector.active
    stack_capture = StackRecordCaptureAdapter.from_config(config, defer_scrub=mts_active)
    if mts_active and mts_collector is not None:
        stack_capture.start(on_snapshot=mts_collector.on_snapshot)
    else:
        stack_capture.start()

    # Run Perf Test
    try:
        perfrunner.run()
    except KeyboardInterrupt:
        pass
    # The endpoint stays up through reporting; stop_runtime_metrics stops it once the linger is over.
    run_end = time.monotonic()

    end_time = time.time()
    stack_reports = stack_capture.finish()
    if mts_active and mts_collector is not None:
        _, final_stack_record = mts_collector.finish(
            stages=loadgen.stage_runtime_info,
            raw_stack_record=stack_capture.raw_record,
        )
        if final_stack_record is not None:
            stack_reports.append(StackRecordCaptureAdapter.to_report_file(final_stack_record))

    # Bringing workers up is process setup, not benchmark work. Under forkserver
    # each worker is rebuilt in a fresh interpreter, so counting that startup
    # stretches the window and deflates every rate derived from it. The load
    # generator records when load actually began; prefer it when it is set (the
    # multiprocessing path only, which is where the startup cost lives).
    if loadgen.load_start_time is not None:
        start_time = loadgen.load_start_time

    duration = end_time - start_time  # Calculate the duration of the test

    # Generate Reports after the tests
    reports = perfrunner.generate_reports(
        report_config=config.report,
        runtime_parameters=PerfRuntimeParameters(
            start_time=start_time,
            duration=duration,
            model_server_metrics=model_server_client.get_prometheus_metric_metadata(),
            stages=loadgen.stage_runtime_info,
        ),
    )

    reports.extend(stack_reports)

    # Save Reports
    perfrunner.save_reports(reports=reports)

    # Print report contents to stdout with markers
    for report in reports:
        if report.name == "summary_lifecycle_metrics":
            print("=== START_SUMMARY ===")
            print(json.dumps(report.contents, indent=2))
            print("=== END_SUMMARY ===")
        # Only a stage's request report: its session and batch reports have other fields.
        elif extract_stage_id(report.name) is not None:
            try:
                stage_id = report.name.split("_")[1]
                print(f"=== START_STAGE_{stage_id} ===")
                print(json.dumps(report.contents, indent=2))
                print(f"=== END_STAGE_{stage_id} ===")
            except Exception:
                pass
        elif report.name.startswith("inference-perf.partial.stage_"):
            try:
                stage_id = report.name.removeprefix("inference-perf.partial.stage_")
                print(f"=== START_PARTIAL_BR_V0_2_STAGE_{stage_id} ===")
                logged = without_inline_time_series(report.contents)
                if logged is not report.contents:
                    # Unbounded, and the file and raw artifact already carry it.
                    print("# results.observability.components[].time_series omitted from this log")
                print(yaml.safe_dump(logged, sort_keys=False, default_flow_style=False))
                print(f"=== END_PARTIAL_BR_V0_2_STAGE_{stage_id} ===")
            except Exception:
                pass

    # Print summary table to CLI
    print_summary_table(reports)

    stop_runtime_metrics(
        metrics_server,
        metrics_config.linger_seconds if metrics_config is not None else 0.0,
        run_end,
        lambda: loadgen.interrupt_sig,
    )

    perfrunner.stop()


if __name__ == "__main__":
    main_cli()
