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

import unittest
from unittest.mock import patch, MagicMock
from inference_perf.utils.cli_summary import (
    extract_stage_id,
    extract_session_stage_id,
    print_summary_table,
    print_session_summary_tables,
    print_error_summary_table,
)
from inference_perf.reportgen.base import summarize, summarize_prompt_token_usage
from inference_perf.utils.report_file import ReportFile


class TestCliSummary(unittest.TestCase):
    def test_extract_stage_id(self) -> None:
        self.assertEqual(extract_stage_id("stage_0_lifecycle_metrics"), 0)
        self.assertEqual(extract_stage_id("stage_12_lifecycle_metrics"), 12)
        self.assertIsNone(extract_stage_id("invalid_name"))
        self.assertIsNone(extract_stage_id("stage_abc_lifecycle_metrics"))

    @patch("inference_perf.utils.cli_summary.rprint")
    def test_print_summary_table_empty(self, mock_rprint: MagicMock) -> None:
        print_summary_table([])
        mock_rprint.assert_called_once_with("[yellow]No per-stage lifecycle metrics found to display summary table.[/yellow]")

    @patch("inference_perf.utils.cli_summary.Console.print")
    def test_print_summary_table_with_reports(self, mock_console_print: MagicMock) -> None:
        # Create a mock report file
        contents = {
            "load_summary": {"requested_rate": 10.0, "achieved_rate": 9.5},
            "successes": {
                "count": 95,
                "latency": {
                    "time_to_first_token": {"mean": 0.05, "median": 0.045, "p90": 0.08},
                    "inter_token_latency": {"mean": 0.02, "median": 0.018, "p90": 0.03},
                },
                "throughput": {
                    "requests_per_sec": 9.5,
                    "input_tokens_per_sec": 100.0,
                    "output_tokens_per_sec": 200.0,
                    "total_tokens_per_sec": 300.0,
                },
                "prompt_tokens": {"mean": 50.0, "median": 45.0, "p90": 60.0},
                "output_len": {"mean": 150.0, "median": 140.0, "p90": 180.0},
            },
            "failures": {"count": 5},
        }
        report = ReportFile(name="stage_0_lifecycle_metrics", contents=contents)
        print_summary_table([report])

        self.assertEqual(mock_console_print.call_count, 5)

    # A stage configured by request_interval with no nominal requested_rate falls back to
    # showing the gap string ("Exponential(5 + t/10)") in the Req Rate cell.
    @patch("inference_perf.utils.cli_summary.Console.print")
    def test_print_summary_table_shows_request_interval(self, mock_console_print: MagicMock) -> None:
        contents = {
            "load_summary": {"request_interval": "Exponential(5 + t/10)", "achieved_rate": 9.5},
            "successes": {"count": 95, "throughput": {"requests_per_sec": 9.5}},
            "failures": {"count": 5},
        }
        print_summary_table([ReportFile(name="stage_0_lifecycle_metrics", contents=contents)])
        self.assertEqual(mock_console_print.call_count, 5)
        tables = [call.args[0] for call in mock_console_print.call_args_list]
        cells = [str(cell) for table in tables for column in table.columns for cell in column._cells]
        self.assertIn("Exponential(5 + t/10)", cells)

    # When a request_interval stage also carries a nominal requested_rate (e.g. 0.1s gap -> 10.0 req/s),
    # the Req Rate cell displays "10.0" instead of the gap value "0.1".
    @patch("inference_perf.utils.cli_summary.Console.print")
    def test_print_summary_table_prefers_requested_rate_over_request_interval(self, mock_console_print: MagicMock) -> None:
        contents = {
            "load_summary": {"requested_rate": 10.0, "request_interval": 0.1, "achieved_rate": 9.5},
            "successes": {"count": 95, "throughput": {"requests_per_sec": 9.5}},
            "failures": {"count": 5},
        }
        print_summary_table([ReportFile(name="stage_0_lifecycle_metrics", contents=contents)])
        self.assertEqual(mock_console_print.call_count, 5)
        summary_table = mock_console_print.call_args_list[0].args[0]
        req_rate_cells = [str(cell) for cell in summary_table.columns[1]._cells]
        self.assertEqual(req_rate_cells, ["10.0"])

    def test_extract_session_stage_id(self) -> None:
        self.assertEqual(extract_session_stage_id("stage_0_session_lifecycle_metrics"), 0)
        self.assertEqual(extract_session_stage_id("stage_3_session_lifecycle_metrics"), 3)
        self.assertIsNone(extract_session_stage_id("stage_0_lifecycle_metrics"))
        self.assertIsNone(extract_session_stage_id("invalid_name"))

    @patch("inference_perf.utils.cli_summary.Console.print")
    def test_print_session_summary_tables_skipped_when_no_session_reports(self, mock_console_print: MagicMock) -> None:
        report = ReportFile(name="stage_0_lifecycle_metrics", contents={})
        print_session_summary_tables([report])
        mock_console_print.assert_not_called()

    @patch("inference_perf.utils.cli_summary.Console.print")
    def test_print_session_summary_tables_with_data(self, mock_console_print: MagicMock) -> None:
        contents = {
            "num_sessions": 5,
            "num_sessions_completed": 5,
            "num_sessions_succeeded": 4,
            "num_sessions_failed": 1,
            "total_events": 149,
            "total_events_completed": 80,
            "total_events_cancelled": 68,
            "sessions_per_second": 0.06,
            "session_duration_sec": {"mean": 29.08, "median": 11.97, "p90": 63.26},
            "num_events": {"mean": 29.8, "median": 28.0, "p90": 55.0},
            "total_input_tokens": {"mean": 74561.6, "median": 16510.0, "p90": 193009.2},
            "total_output_tokens": {"mean": 1184.6, "median": 444.0, "p90": 2925.2},
        }
        report = ReportFile(name="stage_0_session_lifecycle_metrics", contents=contents)
        print_session_summary_tables([report])
        # 3 session tables printed (no TFUT data → TFUT table skipped)
        self.assertEqual(mock_console_print.call_count, 3)

    # Both summary views use a neutral heading for the shared substitution counter.
    @patch("inference_perf.utils.cli_summary.Console.print")
    def test_recorded_substitutions_heading_in_both_summaries(self, mock_console_print: MagicMock) -> None:
        session = ReportFile(name="stage_0_session_lifecycle_metrics", contents={"total_recorded_substitutions": {"count": 1}})
        requests = ReportFile(name="stage_0_lifecycle_metrics", contents={})

        print_session_summary_tables([session])
        session_table = mock_console_print.call_args_list[0].args[0]
        assert "Recorded Substitutions" in [column.header for column in session_table.columns]

        mock_console_print.reset_mock()
        print_error_summary_table([requests, session])
        error_table = mock_console_print.call_args_list[0].args[0]
        assert "Recorded Substitutions" in [column.header for column in error_table.columns]

    @patch("inference_perf.utils.cli_summary.Console.print")
    def test_print_session_summary_tables_with_tfut(self, mock_console_print: MagicMock) -> None:
        contents = {
            "num_sessions": 5,
            "num_sessions_completed": 5,
            "num_sessions_succeeded": 5,
            "num_sessions_failed": 0,
            "total_events": 30,
            "total_events_completed": 30,
            "total_events_cancelled": 0,
            "sessions_per_second": 0.12,
            "session_duration_sec": {"mean": 13.8, "median": 12.7, "p90": 15.7},
            "num_events": {"mean": 6.0, "median": 6.0, "p90": 6.0},
            "total_input_tokens": {"mean": 9068.0, "median": 9065.0, "p90": 9093.0},
            "total_output_tokens": {"mean": 239.0, "median": 239.0, "p90": 243.0},
            "tfut_sec": {"mean": 11.84, "median": 10.69, "p90": 13.71},
            "sessions_with_tfut": 5,
            "tfut_none_reasons": None,
        }
        report = ReportFile(name="stage_0_session_lifecycle_metrics", contents=contents)
        print_session_summary_tables([report])
        # 3 session tables + 1 TFUT table = 4
        self.assertEqual(mock_console_print.call_count, 4)

    @patch("inference_perf.utils.cli_summary.Console.print")
    def test_print_summary_table_includes_session_tables(self, mock_console_print: MagicMock) -> None:
        request_contents = {
            "load_summary": {"requested_rate": 0.0, "achieved_rate": 1.0},
            "successes": {
                "count": 79,
                "latency": {
                    "request_latency": {"mean": 1.599, "median": 1.111, "p90": 3.321},
                    "normalized_time_per_output_token": {"mean": 0.0267, "median": 0.0228, "p90": 0.0384},
                },
                "throughput": {
                    "requests_per_sec": 0.9,
                    "input_tokens_per_sec": 4373.7,
                    "output_tokens_per_sec": 69.5,
                    "total_tokens_per_sec": 4443.2,
                },
                "prompt_tokens": {"mean": 4660.1, "median": 2949.0, "p90": 10938.0},
                "output_len": {"mean": 74.0, "median": 51.0, "p90": 172.3},
            },
            "failures": {"count": 1},
        }
        session_contents = {
            "num_sessions": 5,
            "num_sessions_completed": 5,
            "num_sessions_succeeded": 4,
            "num_sessions_failed": 1,
            "total_events": 149,
            "total_events_completed": 80,
            "total_events_cancelled": 68,
            "sessions_per_second": 0.06,
            "session_duration_sec": {"mean": 29.08, "median": 11.97, "p90": 63.26},
            "num_events": {"mean": 29.8, "median": 28.0, "p90": 55.0},
            "total_input_tokens": {"mean": 74561.6, "median": 16510.0, "p90": 193009.2},
            "total_output_tokens": {"mean": 1184.6, "median": 444.0, "p90": 2925.2},
        }
        reports = [
            ReportFile(name="stage_0_lifecycle_metrics", contents=request_contents),
            ReportFile(name="stage_0_session_lifecycle_metrics", contents=session_contents),
        ]
        print_summary_table(reports)
        # 5 request tables (including error table) + 3 session tables = 8
        self.assertEqual(mock_console_print.call_count, 8)

    @patch("inference_perf.utils.cli_summary.Table.add_row")
    def test_session_error_rate_is_relative_to_completed_sessions(self, mock_add_row: MagicMock) -> None:
        """A stranded session (not yet succeeded or failed) must not dilute the error
        rate: 1 failure out of 2 completed is 50%, even though 4 sessions were dispatched."""
        contents = {
            "num_sessions": 4,
            "num_sessions_completed": 2,
            "num_sessions_succeeded": 1,
            "num_sessions_failed": 1,
            "num_sessions_not_completed": 2,
            "num_sessions_not_completed_active": 1,
            "num_sessions_not_completed_pending": 1,
            "total_events": 10,
            "total_events_completed": 5,
            "total_events_cancelled": 0,
            "sessions_per_second": 0.1,
        }
        report = ReportFile(name="stage_0_session_lifecycle_metrics", contents=contents)
        print_session_summary_tables([report])

        session_summary_row = mock_add_row.call_args_list[0].args
        assert session_summary_row[2] == "4"  # num_sessions (total)
        assert "50.0%" in session_summary_row[6]  # 1 failed / 2 completed

    @patch("inference_perf.utils.cli_summary.Console.print")
    def test_session_error_summary_table_printed_when_sessions_fail(self, mock_console_print: MagicMock) -> None:
        session_contents = {
            "num_sessions": 3,
            "num_sessions_succeeded": 1,
            "num_sessions_failed": 2,
            "failures": {
                "count": 2,
                "by_label": {
                    "predecessor_failed": {"count": 2, "messages": [{"message": "predecessor failed"}]},
                },
            },
        }
        report = ReportFile(name="stage_0_session_lifecycle_metrics", contents=session_contents)
        print_error_summary_table([report])

        printed = [call.args[0] for call in mock_console_print.call_args_list]
        titles = [t.title for t in printed]
        self.assertIn("[bold magenta]Session Error Summary[/bold magenta]", titles)

    @patch("inference_perf.utils.cli_summary.Console.print")
    def test_session_error_summary_table_omitted_when_no_failures(self, mock_console_print: MagicMock) -> None:
        """A clean replay run should not print a table whose only column is the success count."""
        session_contents = {
            "num_sessions": 3,
            "num_sessions_succeeded": 3,
            "num_sessions_failed": 0,
            "failures": {"count": 0, "by_label": {}},
        }
        report = ReportFile(name="stage_0_session_lifecycle_metrics", contents=session_contents)
        print_error_summary_table([report])

        self.assertEqual(mock_console_print.call_count, 0)


if __name__ == "__main__":
    unittest.main()


class TestSessionSummaryWithNoCompletedSessions(unittest.TestCase):
    """A stage where every session was truncated still has to print.

    ``summarize()`` returns ``None`` for an empty list, and ``session_duration_sec`` is
    summarized over completed sessions only. A duration-bounded stage whose deadline is
    shorter than one session completes none of them, so the key is present with value
    ``None`` -- not absent -- and ``contents.get(key, {})`` hands back that ``None``.
    Observed for real: a 150s->8s duration stage truncated all 4 sessions and the run
    died with ``AttributeError: 'NoneType' object has no attribute 'get'`` after the
    reports were already on disk, losing every summary table.
    """

    # Matches the shape reportgen writes when no session completed: the aggregate
    # counters are real, the distributions are None.
    NO_COMPLETIONS = {
        "num_sessions": 4,
        "num_sessions_completed": 0,
        "num_sessions_succeeded": 0,
        "num_sessions_failed": 0,
        "num_sessions_not_completed": 4,
        "num_sessions_not_completed_active": 4,
        "num_sessions_not_completed_pending": 0,
        "total_events": 46,
        "total_events_completed": 20,
        "total_events_cancelled": 26,
        "sessions_per_second": 0.5,
        "session_duration_sec": None,
        "num_events": None,
        "total_input_tokens": None,
        "total_output_tokens": None,
    }

    @patch("inference_perf.utils.cli_summary.Console.print")
    def test_all_sessions_truncated_still_prints_the_tables(self, mock_console_print: MagicMock) -> None:
        report = ReportFile(name="stage_0_session_lifecycle_metrics", contents=dict(self.NO_COMPLETIONS))

        print_session_summary_tables([report])

        self.assertEqual(mock_console_print.call_count, 3)

    @patch("inference_perf.utils.cli_summary.Console.print")
    def test_missing_distributions_render_as_dashes_not_zeroes(self, mock_console_print: MagicMock) -> None:
        """0.00 would read as "sessions took no time"; a dash says "nothing to measure"."""
        report = ReportFile(name="stage_0_session_lifecycle_metrics", contents=dict(self.NO_COMPLETIONS))

        print_session_summary_tables([report])

        duration_table = mock_console_print.call_args_list[1][0][0]
        cells = [list(column.cells) for column in duration_table.columns]
        self.assertEqual([c[0] for c in cells], ["0", "-", "-", "-", "-", "-", "-"])


# Kept out of TestCliSummary so the ratchet does not treat the whole class as edited.
class TestCancelledColumn(unittest.TestCase):
    # A stage report with 5 successes, no failures and a cancelled block of count 3.
    # Expects the request error table to gain a "Cancelled at Teardown" column
    # showing 3, with no error label column beside it.
    @patch("inference_perf.utils.cli_summary.Console.print")
    def test_cancelled_at_teardown_gets_its_own_column(self, mock_console_print: MagicMock) -> None:
        contents = {
            "successes": {"count": 5},
            "failures": {"count": 0, "by_label": {}},
            "cancelled": {"count": 3},
        }
        report = ReportFile(name="stage_0_lifecycle_metrics", contents=contents)
        print_error_summary_table([report])

        table = mock_console_print.call_args_list[0].args[0]
        headers = [column.header for column in table.columns]
        self.assertEqual(headers, ["Stage", "Successes", "Cancelled at Teardown"])
        self.assertEqual(table.columns[2]._cells, ["[yellow]3[/]"])

    # A stage report with 5 successes and no cancelled block. Expects no
    # "Cancelled at Teardown" column.
    @patch("inference_perf.utils.cli_summary.Console.print")
    def test_cancelled_column_omitted_when_nothing_cancelled(self, mock_console_print: MagicMock) -> None:
        contents = {"successes": {"count": 5}, "failures": {"count": 0, "by_label": {}}}
        report = ReportFile(name="stage_0_lifecycle_metrics", contents=contents)
        print_error_summary_table([report])

        table = mock_console_print.call_args_list[0].args[0]
        self.assertEqual([column.header for column in table.columns], ["Stage", "Successes"])


class TestSummaryExtraColumns(unittest.TestCase):
    # Two request stages: stage 0 has goodput, TPOT, and server output_tokens; stage 1 omits them.
    # Expects goodput and server-output columns to appear with formatted values on stage 0 and dashes on stage 1.
    @patch("inference_perf.utils.cli_summary.Console.print")
    def test_print_summary_table_goodput_tpot_and_server_output_columns(self, mock_console_print: MagicMock) -> None:
        stage0 = ReportFile(
            name="stage_0_lifecycle_metrics",
            contents={
                "load_summary": {"requested_rate": 10.0, "achieved_rate": 10.0},
                "successes": {
                    "count": 100,
                    "latency": {
                        "time_per_output_token": {"mean": 0.015, "median": 0.012, "p90": 0.025},
                    },
                    "throughput": {
                        "requests_per_sec": 10.0,
                        "input_tokens_per_sec": 500.0,
                        "output_tokens_per_sec": 800.0,
                        "total_tokens_per_sec": 1300.0,
                    },
                    "prompt_tokens": {"mean": 50.0, "median": 50.0, "p90": 60.0},
                    "output_len": {"mean": 80.0, "median": 75.0, "p90": 95.0},
                    "output_tokens": {"mean": 81.0, "median": 76.0, "p90": 96.0},
                    "goodput_metrics": {
                        "goodput_percentage": 92.5,
                        "request_goodput": 9.25,
                        "token_goodput": 740.0,
                    },
                },
                "failures": {"count": 0},
            },
        )
        stage1 = ReportFile(
            name="stage_1_lifecycle_metrics",
            contents={
                "load_summary": {"requested_rate": 20.0, "achieved_rate": 19.0},
                "successes": {"count": 90, "latency": {}, "throughput": {}},
                "failures": {"count": 10},
            },
        )
        print_summary_table([stage0, stage1])

        summary_table = mock_console_print.call_args_list[0].args[0]
        speed_table = mock_console_print.call_args_list[2].args[0]
        token_table = mock_console_print.call_args_list[3].args[0]

        summary_headers = [c.header for c in summary_table.columns]
        self.assertIn("Goodput %", summary_headers)
        self.assertIn("Req Goodput", summary_headers)
        self.assertIn("Token Goodput", summary_headers)
        self.assertEqual(list(summary_table.columns[-3].cells), ["92.5%", "-"])
        self.assertEqual(list(summary_table.columns[-2].cells), ["9.2", "-"])
        self.assertEqual(list(summary_table.columns[-1].cells), ["740.0", "-"])

        self.assertEqual(list(speed_table.columns[1].cells), ["15.0", "-"])
        self.assertEqual(list(speed_table.columns[2].cells), ["12.0", "-"])
        self.assertEqual(list(speed_table.columns[3].cells), ["25.0", "-"])

        token_headers = [c.header for c in token_table.columns]
        self.assertIn("Out Mean\n(server)", token_headers)
        self.assertEqual(list(token_table.columns[-3].cells), ["81.0", "-"])
        self.assertEqual(list(token_table.columns[-2].cells), ["76.0", "-"])
        self.assertEqual(list(token_table.columns[-1].cells), ["96.0", "-"])

    # Two session stages with retries (one recovered, one unrecovered), KV cache hit rates (one missing),
    # and TFUT none reasons. Expects Retries column, KV Cache table, and formatted TFUT reasons.
    @patch("inference_perf.utils.cli_summary.Console.print")
    def test_print_session_summary_tables_retries_kv_cache_and_tfut_reasons(self, mock_console_print: MagicMock) -> None:
        stage0 = ReportFile(
            name="stage_0_session_lifecycle_metrics",
            contents={
                "num_sessions": 4,
                "num_sessions_completed": 4,
                "num_sessions_succeeded": 4,
                "num_sessions_failed": 0,
                "total_events": 12,
                "total_events_completed": 12,
                "total_events_cancelled": 0,
                "sessions_per_second": 0.5,
                "total_retry_attempts": 3,
                "total_retries_recovered": 2,
                "kv_cache_hit_percent": 78.4,
                "kv_cache_hit_per_session_percent": {"mean": 75.0, "median": 80.0, "p90": 95.0},
                "sessions_with_cache_info": 4,
                "sessions_with_tfut": 3,
                "tfut_sec": {"mean": 1.2, "median": 1.1, "p90": 1.8},
                "tfut_none_reasons": {"no_user_facing_turn": 1},
            },
        )
        stage1 = ReportFile(
            name="stage_1_session_lifecycle_metrics",
            contents={
                "num_sessions": 2,
                "num_sessions_completed": 2,
                "num_sessions_succeeded": 1,
                "num_sessions_failed": 1,
                "total_events": 6,
                "total_events_completed": 4,
                "total_events_cancelled": 2,
                "sessions_per_second": 0.25,
                "total_retry_attempts": 2,
                "total_retries_recovered": 0,
                "kv_cache_hit_percent": None,
                "sessions_with_tfut": 0,
                "tfut_none_reasons": {"truncated": 2},
            },
        )
        print_session_summary_tables([stage0, stage1])

        # 3 base tables + KV cache table + TFUT table = 5
        self.assertEqual(mock_console_print.call_count, 5)
        summary_table = mock_console_print.call_args_list[0].args[0]
        cache_table = mock_console_print.call_args_list[3].args[0]
        tfut_table = mock_console_print.call_args_list[4].args[0]

        self.assertEqual(summary_table.columns[-1].header, "Retries (recovered)")
        self.assertEqual(list(summary_table.columns[-1].cells), ["[green]3 (2)[/]", "[yellow]2 (0)[/]"])
        self.assertEqual(list(cache_table.columns[1].cells), ["78.4", "N/A"])
        self.assertEqual(list(cache_table.columns[2].cells), ["75.0", "N/A"])
        self.assertEqual(list(tfut_table.columns[-1].cells), ["no_user_facing_turn: 1", "truncated: 2"])

    # Two request stages + session reports covering Recorded Substitutions, Retried (recovered) color
    # rules (recovered green, unrecovered yellow, zero green), and per-stage error label counts.
    @patch("inference_perf.utils.cli_summary.Console.print")
    def test_print_error_summary_table_retries_substitutions_and_labels(self, mock_console_print: MagicMock) -> None:
        reports = [
            ReportFile(
                name="stage_0_lifecycle_metrics",
                contents={
                    "successes": {"count": 10},
                    "failures": {"count": 1, "by_label": {"http_500": {"count": 1}}},
                    "retries": {"requests_retried": 2, "recovered": 1},
                },
            ),
            ReportFile(
                name="stage_1_lifecycle_metrics",
                contents={
                    "successes": {"count": 8},
                    "failures": {"count": 2, "by_label": {"timeout": {"count": 2}}},
                    "retries": {"requests_retried": 3, "recovered": 0},
                },
            ),
            ReportFile(
                name="stage_2_lifecycle_metrics",
                contents={
                    "successes": {"count": 5},
                    "failures": {"count": 0, "by_label": {}},
                },
            ),
            ReportFile(
                name="stage_0_session_lifecycle_metrics",
                contents={"total_recorded_substitutions": {"count": 2}, "num_sessions_succeeded": 3, "failures": {}},
            ),
            ReportFile(
                name="stage_1_session_lifecycle_metrics",
                contents={"total_recorded_substitutions": 0, "num_sessions_succeeded": 2, "failures": {}},
            ),
        ]
        print_error_summary_table(reports)

        table = mock_console_print.call_args_list[0].args[0]
        headers = [c.header for c in table.columns]
        self.assertEqual(
            headers, ["Stage", "Successes", "Recorded Substitutions", "Retried (recovered)", "http_500", "timeout"]
        )
        self.assertEqual(list(table.columns[2].cells), ["[yellow]2[/]", "[green]0[/]", "[green]0[/]"])
        self.assertEqual(list(table.columns[3].cells), ["[green]2 (1)[/]", "[yellow]3 (0)[/]", "[green]0 (0)[/]"])
        self.assertEqual(list(table.columns[4].cells), ["[red]1[/]", "[green]0[/]", "[green]0[/]"])
        self.assertEqual(list(table.columns[5].cells), ["[green]0[/]", "[red]2[/]", "[green]0[/]"])


# Kept out of the classes above so the ratchet does not treat them as edited.


class TestSummaryStatisticsTheReportDoesNotCarry(unittest.TestCase):
    # Request latency, TTFT, ITL, TPOT and normalized TPOT of 0.5 s and 0.7 s summarized with
    # report.request_lifecycle.percentiles [95, 99]: the report has a mean of 0.6 s and no median or p90.
    # Expects 600.0 in each Mean column and a dash, not 0.0, in each Med and P90 column.
    @patch("inference_perf.utils.cli_summary.Console.print")
    def test_latency_median_and_p90_are_dashes_when_the_percentiles_were_not_computed(
        self, mock_console_print: MagicMock
    ) -> None:
        latency = summarize([0.5, 0.7], [95.0, 99.0])
        report = ReportFile(
            name="stage_0_lifecycle_metrics",
            contents={
                "load_summary": {"requested_rate": 1.0, "achieved_rate": 1.0},
                "successes": {
                    "count": 2,
                    "latency": {
                        "request_latency": latency,
                        "time_to_first_token": latency,
                        "inter_token_latency": latency,
                        "time_per_output_token": latency,
                        "normalized_time_per_output_token": latency,
                    },
                },
                "failures": {"count": 0},
            },
        )

        print_summary_table([report])

        latency_table = mock_console_print.call_args_list[1].args[0]
        speed_table = mock_console_print.call_args_list[2].args[0]
        self.assertEqual(
            [column.header for column in latency_table.columns][1:4], ["Req Lat Mean", "Req Lat Med", "Req Lat P90"]
        )
        self.assertEqual(
            [list(column.cells)[0] for column in latency_table.columns],
            ["0", "600.0", "-", "-", "600.0", "-", "-", "600.0", "-", "-"],
        )
        self.assertEqual(
            [list(column.cells)[0] for column in speed_table.columns],
            ["0", "600.0", "-", "-", "600.0", "-", "-"],
        )

    # Prompt and output lengths of 10 and 30 tokens summarized with percentiles [95, 99]: mean 20, no median or p90.
    # Expects 20.0 in the Mean columns and a dash in the Med and P90 columns, for the client and server output counts too.
    @patch("inference_perf.utils.cli_summary.Console.print")
    def test_token_length_median_and_p90_are_dashes_when_the_percentiles_were_not_computed(
        self, mock_console_print: MagicMock
    ) -> None:
        lengths = summarize([10.0, 30.0], [95.0, 99.0])
        assert lengths is not None
        report = ReportFile(
            name="stage_0_lifecycle_metrics",
            contents={
                "load_summary": {"requested_rate": 1.0, "achieved_rate": 1.0},
                "successes": {
                    "count": 2,
                    "prompt_tokens": {"total": 40.0, "cached": 0.0, "uncached": 40.0, **lengths},
                    "output_len": lengths,
                    "output_tokens": lengths,
                },
                "failures": {"count": 0},
            },
        )

        print_summary_table([report])

        token_table = mock_console_print.call_args_list[3].args[0]
        self.assertEqual(
            [list(column.cells)[0] for column in token_table.columns],
            ["0", "20.0", "-", "-", "20.0", "-", "-", "20.0", "-", "-"],
        )

    # A stage where every request failed: reportgen writes prompt_tokens with its totals
    # (total, cached and uncached all 0.0) and no mean, median or p90, and output_len as None.
    # Expects a dash in the three Prompt columns, the same as the three output columns, not 0.0.
    @patch("inference_perf.utils.cli_summary.Console.print")
    def test_prompt_columns_are_dashes_for_a_stage_with_no_successes(self, mock_console_print: MagicMock) -> None:
        report = ReportFile(
            name="stage_0_lifecycle_metrics",
            contents={
                "load_summary": {"requested_rate": 1.0, "achieved_rate": 1.0},
                "successes": {
                    "count": 0,
                    "prompt_tokens": summarize_prompt_token_usage([], [50.0, 90.0]),
                    "output_len": None,
                },
                "failures": {"count": 2},
            },
        )

        print_summary_table([report])

        token_table = mock_console_print.call_args_list[3].args[0]
        self.assertEqual([list(column.cells)[0] for column in token_table.columns], ["0", "-", "-", "-", "-", "-", "-"])
