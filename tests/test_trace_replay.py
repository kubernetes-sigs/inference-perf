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
import tempfile
from pathlib import Path
from unittest.mock import Mock
from inference_perf.apis import LazyLoadInferenceAPIData
from inference_perf.apis.completion import CompletionAPIData
from inference_perf.datagen.synthetic.random_datagen import RandomDataGenerator
from inference_perf.datagen.base import LazyLoadDataMixin
from inference_perf.datagen.replay.replay_graph_session_datagen import (
    ReplayGraphSessionGeneratorBase,
    ReplaySession,
    ReplaySessionState,
    SessionFailureCause,
)
from inference_perf.datagen.replay.replay_graph_types import ReplayGraph
from inference_perf.config import APIConfig, DataConfig, APIType, TraceFormat, TraceConfig, DataGenType


class TestTraceReplay:
    """End-to-end test for trace replay feature."""

    def test_trace_replay_complete_flow(self) -> None:
        """Test complete flow: load trace, generate data, replay timing."""
        content = """TIMESTAMP,ContextTokens,GeneratedTokens
2023-11-16 18:15:00.00,100,50
2023-11-16 18:15:01.00,200,75
2023-11-16 18:15:02.00,150,60
"""
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".csv") as f:
            f.write(content)
            f.flush()
            temp_path = Path(f.name)

        try:
            # Test 1: Load timing information
            from inference_perf.utils.trace_reader import AzurePublicDatasetReader
            from inference_perf.loadgen.load_timer import TraceReplayLoadTimer

            reader = AzurePublicDatasetReader()
            timer = TraceReplayLoadTimer(trace_reader=reader, trace_file=temp_path)

            timestamps = list(timer.start_timer(initial=0.0))
            assert len(timestamps) == 3

            # Test 2: Generate data with matching token counts
            mock_tokenizer = Mock()
            mock_tokenizer_obj = Mock()
            mock_tokenizer_obj.decode.side_effect = lambda tokens, **kwargs: " ".join(map(str, tokens))
            mock_tokenizer_obj.vocab_size = 1000
            mock_tokenizer_obj.all_special_ids = []
            mock_tokenizer.get_tokenizer.return_value = mock_tokenizer_obj
            mock_tokenizer.count_tokens.side_effect = lambda text, **kw: len(text.split())

            api_config = APIConfig(type=APIType.Completion)
            trace_config = TraceConfig(file=str(temp_path), format=TraceFormat.AZURE_PUBLIC_DATASET)
            data_config = DataConfig(type=DataGenType.Random, trace=trace_config)

            datagen = RandomDataGenerator(api_config=api_config, config=data_config, tokenizer=mock_tokenizer)

            data_generator = datagen.get_data()
            lazy_load_data_list = [next(data_generator) for _ in range(3)]
            assert all(isinstance(data, LazyLoadInferenceAPIData) for data in lazy_load_data_list)

            data_list = [LazyLoadDataMixin.get_request(datagen, data) for data in lazy_load_data_list]

            # Test 3: Verify both timing and token counts are preserved
            assert len(timestamps) == len(data_list)

            # Timing preserved
            assert timestamps[1] - timestamps[0] > 0.99
            assert timestamps[2] - timestamps[1] > 0.99

            # Token counts preserved
            assert isinstance(data_list[0], CompletionAPIData)
            assert isinstance(data_list[1], CompletionAPIData)
            assert isinstance(data_list[2], CompletionAPIData)
            assert data_list[0].max_tokens == 50
            assert data_list[1].max_tokens == 75
            assert data_list[2].max_tokens == 60

        finally:
            temp_path.unlink()


class TestBuildSessionMetricFailureReason:
    """Tests that failure_reason is surfaced as an error in SessionLifecycleMetric."""

    def _make_generator(self) -> ReplayGraphSessionGeneratorBase:
        api_config = APIConfig(type=APIType.Chat)
        data_config = DataConfig(type=DataGenType.Random)
        return ReplayGraphSessionGeneratorBase(
            api_config=api_config,
            config=data_config,
            tokenizer=None,
        )

    def _make_graph(self) -> ReplayGraph:
        return ReplayGraph(
            events={"evt_1": Mock()},
            root_event_ids=["evt_1"],
            source_file="test_trace.json",
        )

    def test_failure_reason_produces_error(self) -> None:
        gen = self._make_generator()
        graph = self._make_graph()

        gen.sessions = [ReplaySession(session_id="s1", source_id="src", session_index=0, graph=graph)]
        gen.session_graph_state["s1"] = ReplaySessionState(
            session_id="s1",
            graph=graph,
            ready_events=set(),
            dispatched_events=set(),
            completed_events=set(),
            event_completion_times={},
            failed=True,
            failure_reason="predecessor wait failed: TimeoutError",
            failure_cause=SessionFailureCause.PREDECESSOR_WAIT_FAILED.value,
            cancelled_events=1,
        )

        metric = gen.build_session_metric(session_id="s1", stage_id=0, start_time=100.0, end_time=110.0)

        assert metric.error is not None
        # The stable cause code, not the old catch-all "SessionReplayError".
        assert metric.error.error_type == "predecessor_wait_failed"
        assert metric.error.error_msg == "predecessor wait failed: TimeoutError"
        assert metric.num_events_cancelled == 1

    def test_failed_without_reason_still_produces_error(self) -> None:
        """A session marked failed with no recorded reason must not read as success.

        The report derives success from `error is None`, so dropping the error here
        would count this session as SUCCEEDED once all its events completed.
        """
        gen = self._make_generator()
        graph = self._make_graph()

        gen.sessions = [ReplaySession(session_id="s1", source_id="src", session_index=0, graph=graph)]
        gen.session_graph_state["s1"] = ReplaySessionState(
            session_id="s1",
            graph=graph,
            ready_events=set(),
            dispatched_events=set(),
            completed_events={"evt_1"},
            event_completion_times={"evt_1": 105.0},
            failed=True,
            failure_reason=None,
        )

        metric = gen.build_session_metric(session_id="s1", stage_id=0, start_time=100.0, end_time=110.0)

        assert metric.error is not None
        assert metric.error.error_type == SessionFailureCause.UNKNOWN.value
        assert metric.num_events_completed == metric.num_events

    def test_no_failure_reason_no_error(self) -> None:
        gen = self._make_generator()
        graph = self._make_graph()

        gen.sessions = [ReplaySession(session_id="s1", source_id="src", session_index=0, graph=graph)]
        gen.session_graph_state["s1"] = ReplaySessionState(
            session_id="s1",
            graph=graph,
            ready_events=set(),
            dispatched_events=set(),
            completed_events={"evt_1"},
            event_completion_times={"evt_1": 105.0},
            failed=False,
            failure_reason=None,
        )

        metric = gen.build_session_metric(session_id="s1", stage_id=0, start_time=100.0, end_time=110.0)

        assert metric.error is None
        assert metric.num_events_completed == 1
        assert metric.num_events_cancelled == 0


class TestAzureTimestampPrecision:
    def test_submillisecond_replay_timing(self, tmp_path: Path) -> None:
        import pytest
        from inference_perf.utils.trace_reader import AzurePublicDatasetReader
        from inference_perf.loadgen.load_timer import TraceReplayLoadTimer

        trace = tmp_path / "trace.csv"
        trace.write_text(
            "TIMESTAMP,ContextTokens,GeneratedTokens\n"
            "2023-01-01 00:00:00.001,150,200\n"
            "2023-01-01 00:00:00.002,300,150\n"
            "2023-01-01 00:00:00.009,250,100\n"
            "2023-01-01 00:00:00.011,200,300\n"
            "2023-01-01 00:00:00.011123,200,300\n"
            "2023-01-01 00:00:01.001,200,300\n"
        )
        timer = TraceReplayLoadTimer(AzurePublicDatasetReader(), trace)
        actual = list(timer.start_timer(initial=0.0))
        # Epoch-sized float64 timestamps have sub-microsecond rounding error.
        assert actual == pytest.approx([0, 0.001, 0.008, 0.010, 0.010123, 1], abs=5e-7)

    def test_offsets_start_at_the_first_row_that_parses(self, tmp_path: Path) -> None:
        """A blank or malformed first row does not leave the send times as absolute epoch seconds."""
        from inference_perf.utils.trace_reader import AzurePublicDatasetReader

        header = "TIMESTAMP,ContextTokens,GeneratedTokens\n"
        rows = "2023-01-01 00:00:05.000000,150,20\n2023-01-01 00:00:06.500000,300,15\n"
        trace = tmp_path / "trace.csv"
        for name, content in {
            "blank line after the header": header + "\n" + rows,
            "blank first line, no header": "\n" + rows,
            "malformed first timestamp": header + "N/A,100,10\n" + rows,
            "bad token count in the first row": header + "2023-01-01 00:00:00.000000,N/A,10\n" + rows,
        }.items():
            trace.write_text(content)
            assert AzurePublicDatasetReader().load_traces(trace) == [(0.0, 150, 20), (1.5, 300, 15)], name

    # Whole seconds with different offsets keep the written clock times and their token counts.
    def test_whole_second_offsets_preserve_trace_rows(self, tmp_path: Path) -> None:
        from inference_perf.utils.trace_reader import AzurePublicDatasetReader

        trace = tmp_path / "trace.csv"
        trace.write_text(
            "TIMESTAMP,ContextTokens,GeneratedTokens\n"
            "2024-05-12 00:35:41+00:00,301,111\n"
            "2024-05-12 00:35:42-05:00,590,38\n"
            "2024-05-12 00:35:43+05:30,438,42\n"
        )
        assert AzurePublicDatasetReader().load_traces(trace) == [(0.0, 301, 111), (1.0, 590, 38), (2.0, 438, 42)]

    # An invalid offset must not turn a malformed whole-second timestamp into a valid one.
    def test_invalid_whole_second_offsets(self) -> None:
        import pytest
        from inference_perf.utils.trace_reader import AzurePublicDatasetReader

        reader = AzurePublicDatasetReader()
        for offset in ("+24:00", "-05:60", "+05:00junk"):
            with pytest.raises(ValueError):
                reader.parse_timestamp(f"2024-05-12 00:35:41{offset}")

    def test_timestamp_format_compatibility(self) -> None:
        from datetime import datetime, timezone
        from inference_perf.utils.trace_reader import AzurePublicDatasetReader

        reader = AzurePublicDatasetReader()
        base = datetime(2023, 1, 1, tzinfo=timezone.utc)
        for timestamp, microseconds in [
            ("2023-01-01 00:00:00", 0),
            ("2023-01-01T00:00:00Z", 0),
            ("2023-01-01 00:00:00.5 UTC", 500000),
            (' "2023-01-01T00:00:00.1Z" ', 100000),
            ("2023-01-01 00:00:00.12", 120000),
            ("2023-01-01T00:00:00.123Z", 123000),
            ("2023-01-01T00:00:00.123+05:30", 123000),
            ("2023-01-01T00:00:00.123-05:30", 123000),
            ("2023-01-01 00:00:00.123456", 123456),
            ("2023-01-01 00:00:00.123456789", 123456),
        ]:
            assert reader.parse_timestamp(timestamp) == base.replace(microsecond=microseconds).timestamp()


class TestAzureTraceCaching:
    # Writes a trace CSV with the header and `rows` generated rows, and returns its path.
    @staticmethod
    def _write_trace(path: Path, rows: int) -> Path:
        lines = ["TIMESTAMP,ContextTokens,GeneratedTokens"]
        for i in range(rows):
            lines.append(f"2023-01-01 00:00:0{i}.000000,{100 + i},{50 + i}")
        path.write_text("\n".join(lines) + "\n")
        return path

    # A three-row trace, parsed once and then deleted: the second call must return the cached
    # list rather than try to read the file again, which would raise FileNotFoundError.
    def test_load_traces_parses_the_file_once(self, tmp_path: Path) -> None:
        from inference_perf.utils.trace_reader import AzurePublicDatasetReader

        trace = self._write_trace(tmp_path / "trace.csv", rows=3)
        reader = AzurePublicDatasetReader()
        first = reader.load_traces(trace)
        # A second parse would have to read the file, which is gone by then.
        trace.unlink()
        second = reader.load_traces(trace)
        assert second is first
        assert len(second) == 3

    # A three-row file then a five-row file on one reader: the second call returns the five rows,
    # so a reader handed another path parses that path instead of replaying the first one.
    def test_load_traces_parses_a_different_file(self, tmp_path: Path) -> None:
        from inference_perf.utils.trace_reader import AzurePublicDatasetReader

        first_trace = self._write_trace(tmp_path / "first.csv", rows=3)
        second_trace = self._write_trace(tmp_path / "second.csv", rows=5)
        reader = AzurePublicDatasetReader()
        assert len(reader.load_traces(first_trace)) == 3
        assert len(reader.load_traces(second_trace)) == 5
        assert len(reader.load_traces(first_trace)) == 3

    # A header with no rows parses to an empty list, which must still count as cached: the file is
    # deleted before the second call, so a re-parse would raise instead of returning [].
    def test_load_traces_caches_an_empty_trace(self, tmp_path: Path) -> None:
        from inference_perf.utils.trace_reader import AzurePublicDatasetReader

        trace = self._write_trace(tmp_path / "trace.csv", rows=0)
        reader = AzurePublicDatasetReader()
        assert reader.load_traces(trace) == []
        trace.unlink()
        assert reader.load_traces(trace) == []
