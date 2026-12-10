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

"""Thin caller bridging inference-perf runs to llmd-benchmark-report's StackRecord capture."""

from __future__ import annotations

import importlib
import logging
from contextlib import AbstractContextManager
from typing import Any, List, Optional

from inference_perf.config import Config
from inference_perf.config.reportgen.config import StackRecordReportConfig
from inference_perf.utils import ReportFile

logger = logging.getLogger(__name__)


def _load_capture_module() -> Any:
    try:
        return importlib.import_module("llmd_benchmark_report.artifacts.stack_record")
    except ImportError as exc:
        raise RuntimeError(
            "report.stack_record requires llmd-benchmark-report>=0.2.3 with stack_record capture support"
        ) from exc


def _load_projector() -> Any:
    mod = importlib.import_module("llmd_benchmark_report.stack_record_to_br0_2")
    return mod.project_stack_record_to_br0_2


class StackRecordCaptureAdapter:
    """Lifecycle wrapper around llmd-benchmark-report's capture() context managers."""

    def __init__(
        self,
        config: Optional[StackRecordReportConfig],
        *,
        default_target_url: Optional[str] = None,
        reader: Any = None,
    ) -> None:
        self._config = config
        self._default_target_url = default_target_url
        self._reader = reader
        self._ctx: Optional[AbstractContextManager[Any]] = None
        self._session: Any = None
        self._raw_record: Any = None
        self._record: Any = None

    @classmethod
    def from_config(cls, config: Config, *, reader: Any = None) -> "StackRecordCaptureAdapter":
        sr_cfg = config.report.stack_record if config.report else None
        base_url = config.server.base_url if config.server else None
        return cls(sr_cfg, default_target_url=base_url, reader=reader)

    @property
    def enabled(self) -> bool:
        return self._config is not None and self._config.enabled

    @property
    def record(self) -> Any:
        return self._record

    @property
    def raw_record(self) -> Any:
        """Unscrubbed in-memory record (when scrub=False) for downstream metrics discovery."""
        return self._raw_record

    def start(self) -> None:
        if not self.enabled or self._config is None:
            return
        cfg = self._config
        try:
            sr_mod = _load_capture_module()
            if cfg.platform == "docker":
                kwargs: dict[str, Any] = {
                    "target_containers": cfg.target_containers or None,
                    "scrub": cfg.scrub,
                }
                if self._reader is not None:
                    kwargs["reader"] = self._reader
                self._ctx = sr_mod.capture_docker(**kwargs)
            else:
                target_url = cfg.target_url
                if target_url is None and cfg.target_ref is None:
                    target_url = self._default_target_url
                kwargs = {
                    "namespaces": cfg.namespaces or None,
                    "target_ref": cfg.target_ref,
                    "target_url": target_url,
                    "enable_watch": cfg.enable_watch,
                    "scrub": cfg.scrub,
                }
                if self._reader is not None:
                    kwargs["reader"] = self._reader
                self._ctx = sr_mod.capture(**kwargs)
            assert self._ctx is not None
            self._session = self._ctx.__enter__()
        except Exception:
            self._ctx = None
            self._session = None
            if cfg.fail_on_error:
                raise
            logger.warning("StackRecord capture failed to start; continuing without stack-record.json", exc_info=True)

    def checkpoint(self) -> None:
        if self._session is None or self._config is None:
            return
        try:
            self._session.checkpoint()
        except Exception:
            if self._config.fail_on_error:
                raise
            logger.warning("StackRecord checkpoint failed; continuing", exc_info=True)

    def finish(self) -> List[ReportFile]:
        if self._ctx is None or self._config is None:
            return []
        cfg = self._config
        try:
            self._ctx.__exit__(None, None, None)
            self._record = self._session.record if self._session is not None else None
            if not cfg.scrub:
                self._raw_record = self._record
        except Exception:
            if cfg.fail_on_error:
                raise
            logger.warning("StackRecord capture failed on exit; skipping stack-record.json", exc_info=True)
            return []
        finally:
            self._ctx = None

        if self._record is None:
            return []

        reports: List[ReportFile] = [
            ReportFile(
                name="stack-record",
                file_type="json",
                contents=self._record.model_dump(mode="json", exclude_none=True),
            )
        ]

        if cfg.emit_br0_2_projection:
            try:
                projector = _load_projector()
                projected = projector(self._record)
                reports.append(
                    ReportFile(
                        name="stack-record.br0_2",
                        file_type="yaml",
                        contents={"scenario": {"stack": [c.model_dump(mode="json", exclude_none=True) for c in projected]}},
                    )
                )
            except Exception:
                if cfg.fail_on_error:
                    raise
                logger.warning("StackRecord offline BR v0.2 projection failed; skipping projection output", exc_info=True)

        return reports
