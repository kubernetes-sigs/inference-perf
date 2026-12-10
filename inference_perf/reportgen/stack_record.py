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


class StackRecordCaptureAdapter:
    """Best-effort lifecycle wrapper around llmd-benchmark-report's capture()."""

    def __init__(
        self,
        config: Optional[StackRecordReportConfig],
        *,
        target_url: Optional[str] = None,
        reader: Any = None,
    ) -> None:
        self._config = config
        self._target_url = target_url
        self._reader = reader
        self._ctx: Optional[AbstractContextManager[Any]] = None
        self._session: Any = None
        self._raw_record: Any = None
        self._record: Any = None

    @classmethod
    def from_config(cls, config: Config, *, reader: Any = None) -> "StackRecordCaptureAdapter":
        sr_cfg = config.report.stack_record if config.report else None
        base_url = config.server.base_url if config.server else None
        return cls(sr_cfg, target_url=base_url, reader=reader)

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
            kwargs: dict[str, Any] = {
                "namespaces": None,
                "target_ref": cfg.target_ref,
                "target_url": None if cfg.target_ref else self._target_url,
                "enable_watch": True,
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
            logger.warning("StackRecord capture failed to start; continuing without stack-record.json", exc_info=True)

    def checkpoint(self) -> None:
        if self._session is None:
            return
        try:
            self._session.checkpoint()
        except Exception:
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
            logger.warning("StackRecord capture failed on exit; skipping stack-record.json", exc_info=True)
            return []
        finally:
            self._ctx = None

        if self._record is None:
            return []

        return [
            ReportFile(
                name="stack-record",
                file_type="json",
                contents=self._record.model_dump(mode="json", exclude_none=True),
            )
        ]
