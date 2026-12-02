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
"""Configuration of the sandbox that executes replayed tool calls.

``server`` is the LLM under test; ``sandbox`` is the tool-execution side under
test. When set, TraceLab replay runs each recorded tool call in a sandbox actor
(GKE Agent Substrate) instead of sleeping through the gap, and reports turn
latency plus the sandbox's own overheads (actor wake, suspend, tool dispatch).
"""

from enum import Enum
from typing import Optional

from pydantic import Field, model_validator

from inference_perf.config.common import StrictBaseModel


class SandboxType(str, Enum):
    # Real GKE Agent Substrate: ateapi gRPC control plane + atenet-router data plane.
    SUBSTRATE = "substrate"
    # In-process stand-in with configurable latencies; no cluster required.
    FAKE_SUBSTRATE = "fake_substrate"


# Call attributes the trace replay sets for the sandbox, describing the gap before
# the call: its kind ("tool" or "idle") and the tool calls to execute in it, as a
# list of {"name", "start_sec", "duration_sec"} relative to the gap start (the
# previous LLM call's end).
GAP_KIND_ATTRIBUTE = "agent.gap.kind"
GAP_TOOLS_ATTRIBUTE = "agent.gap.tools"
# The recorded LLM call itself: its duration and time to first token in seconds
# (from the trace's timing events), its prompt size, and whether its response led
# to a tool gap. They predict the call's duration for ActorSuspendConfig.during_llm
# and, with SandboxConfig.send_recorded_llm_timing, tell a fake model server how
# long to take.
LLM_RECORDED_SEC_ATTRIBUTE = "agent.llm.recorded_sec"
LLM_RECORDED_TTFT_SEC_ATTRIBUTE = "agent.llm.recorded_ttft_sec"
LLM_PROMPT_TOKENS_ATTRIBUTE = "agent.llm.prompt_tokens"
LLM_FOLLOWED_BY_TOOLS_ATTRIBUTE = "agent.llm.followed_by_tools"

# Request headers carrying the recorded LLM timing (send_recorded_llm_timing).
RECORDED_DURATION_HEADER = "X-Replay-Duration-Ms"
RECORDED_TTFT_HEADER = "X-Replay-Ttft-Ms"
RECORDED_PROMPT_TOKENS_HEADER = "X-Replay-Prompt-Tokens"


class SnapshotDurability(str, Enum):
    # SuspendActor returns once the snapshot is on the node; upload to GCS continues in the background.
    ASYNC = "async"
    # SuspendActor returns only after the snapshot is in durable storage.
    SYNC = "sync"


class LlmSuspendMode(str, Enum):
    # The actor stays up through the LLM calls of a turn.
    NEVER = "never"
    # Suspend during every LLM call of a turn.
    ALWAYS = "always"
    # Suspend during an LLM call whose predicted duration exceeds min_llm_sec.
    PREDICTED = "predicted"


class LlmSuspendConfig(StrictBaseModel):
    """Suspending the actor while an LLM call runs (the agent loop runs outside the actor).

    The prediction is the call's recorded duration from the trace. With any mode
    but ``never`` the actor is no longer woken when a turn starts (unless
    ``wake_at_turn_start``): it wakes when its first tool needs it, or ahead of
    time with ``prewarm``.
    """

    mode: LlmSuspendMode = Field(LlmSuspendMode.NEVER, description="Which LLM calls the actor is suspended during.")
    wake_at_turn_start: bool = Field(
        False,
        description=(
            "Still wake the actor when a turn starts, as with mode never; suspends and prewarms then only cover "
            "the LLM calls they apply to."
        ),
    )
    min_llm_sec: float = Field(
        0.5,
        ge=0,
        description="predicted: suspend only during calls predicted to last longer than this (suspend + resume cost).",
    )
    prewarm: bool = Field(
        True,
        description=(
            "Start resuming the actor prewarm_lead_sec before the predicted end of an LLM call whose response leads to "
            "tools, so the actor is up when they arrive. Off: the tools wait for the resume."
        ),
    )
    prewarm_lead_sec: float = Field(0.2, ge=0, description="How long before the predicted end of the call the resume starts.")
    prediction_error: float = Field(
        0.0,
        ge=0,
        lt=1,
        description="Scale each prediction by a uniform random factor in [1 - e, 1 + e], to study imperfect prediction.",
    )


class ActorSuspendConfig(StrictBaseModel):
    """When the actor is suspended and how."""

    between_turns: bool = Field(
        True, description="Suspend during user idle time between turns; the next turn wakes the actor."
    )
    during_llm: LlmSuspendConfig = Field(
        default_factory=LlmSuspendConfig, description="Suspend while LLM calls run, within a turn."
    )
    snapshot_durability: SnapshotDurability = Field(
        SnapshotDurability.ASYNC, description="When SuspendActor returns relative to its snapshot reaching durable storage."
    )


class ActorToolCallConfig(StrictBaseModel):
    """How a replayed tool call runs in the actor (always ``sleep <recorded duration>``)."""

    timeout_sec: float = Field(
        3600.0,
        gt=0,
        description=(
            "Client timeout for one tool execution (one request held open for the tool's whole replayed duration). "
            "Must exceed the longest tool in the trace; so must atenet-router's --route-timeout (default 5m)."
        ),
    )


class ActorConfig(StrictBaseModel):
    """Backend-independent actor behavior: naming, suspend, tool calls, cleanup. Each session uses one actor."""

    name_prefix: str = Field("ip", description="Prefix for generated actor names.")
    suspend: ActorSuspendConfig = Field(default_factory=ActorSuspendConfig, description="When and how actors are suspended.")
    tool_call: ActorToolCallConfig = Field(
        default_factory=ActorToolCallConfig, description="How a replayed tool call runs in the actor."
    )
    delete_on_session_end: bool = Field(True, description="Delete a session's actors once it drains.")


class FakeSubstrateConfig(StrictBaseModel):
    """Latency model for the in-process fake Substrate backend.

    Defaults are rounded from a real Substrate v1.0.0 run (gVisor on c3-standard-4 workers).
    """

    create_latency_ms: float = Field(25.0, ge=0, description="Latency of CreateActor.")
    cold_resume_latency_ms: float = Field(
        200.0, ge=0, description="Latency of the first resume of an actor, restored from the template's golden snapshot."
    )
    warm_resume_latency_ms: float = Field(140.0, ge=0, description="Latency of later resumes from the actor's own snapshot.")
    snapshot_capture_latency_ms: float = Field(
        85.0, ge=0, description="SuspendActor time to capture the snapshot on the node; all an async suspend waits for."
    )
    snapshot_upload_latency_ms: float = Field(
        350.0, ge=0, description="Extra SuspendActor time to upload the snapshot to durable storage; paid only by sync."
    )
    delete_latency_ms: float = Field(10.0, ge=0, description="Latency of DeleteActor.")
    exec_overhead_ms: float = Field(25.0, ge=0, description="Router and sandbox overhead added to every tool execution.")
    jitter_fraction: float = Field(0.2, ge=0, le=1, description="Uniform +/- jitter applied to every simulated latency.")


class SubstrateApiConfig(StrictBaseModel):
    """ateapi gRPC control plane."""

    endpoint: str = Field("api.ate-system.svc:443", description="ateapi gRPC endpoint (host:port).")
    server_name: str = Field("api.ate-system.svc", description="TLS server name ateapi presents.")
    ca_path: Optional[str] = Field(
        None, description="CA bundle that verifies ateapi (servicedns.podcert.ate.dev/identity ClusterTrustBundle)."
    )
    token_path: Optional[str] = Field(
        None, description="File holding a bearer JWT for ateapi, e.g. a projected SA token with audience api.ate-system.svc."
    )
    cert_bundle_path: Optional[str] = Field(
        None, description="Pod certificate credential bundle (key + chain PEM) for mTLS to ateapi."
    )


class SubstrateRouterConfig(StrictBaseModel):
    """atenet-router data plane (traffic to actors)."""

    url: str = Field("https://atenet-router.ate-system.svc", description="atenet-router base URL.")
    execute_path: str = Field(
        "/execute", description="Path of the tool runtime's execute endpoint inside the actor (agent-sandbox runtime API)."
    )
    ca_path: Optional[str] = Field(None, description="CA bundle that verifies atenet-router.")
    cert_bundle_path: Optional[str] = Field(
        None, description="Pod certificate credential bundle (key + chain PEM) for mTLS to atenet-router."
    )


class SubstrateConfig(StrictBaseModel):
    """GKE Agent Substrate specifics: where actors live and how to reach the installation."""

    atespace: str = Field(..., description="Atespace that holds the actors.")
    actor_template: str = Field(..., description="ActorTemplate (in the same atespace) every actor is created from.")
    api: SubstrateApiConfig = Field(default_factory=SubstrateApiConfig, description="Control plane connection.")
    router: SubstrateRouterConfig = Field(default_factory=SubstrateRouterConfig, description="Data plane connection.")
    request_timeout_sec: float = Field(120.0, gt=0, description="Timeout for a single control or data plane call.")


class SandboxConfig(StrictBaseModel):
    """The sandbox that executes replayed tool calls (supported with tracelab_trace_replay)."""

    type: SandboxType = Field(SandboxType.FAKE_SUBSTRATE, description="Sandbox backend.")
    actor: ActorConfig = Field(default_factory=ActorConfig, description="Backend-independent actor behavior.")
    substrate: Optional[SubstrateConfig] = Field(None, description="Substrate settings (required for type=substrate).")
    fake: FakeSubstrateConfig = Field(default_factory=FakeSubstrateConfig, description="Fake backend latency model.")
    send_recorded_llm_timing: bool = Field(
        False,
        description=(
            "Send each LLM call's recorded duration, time to first token and prompt size as request headers "
            "(X-Replay-Duration-Ms, X-Replay-Ttft-Ms, X-Replay-Prompt-Tokens), for a fake model server that answers "
            "in the recorded time."
        ),
    )

    @model_validator(mode="after")
    def validate_backend(self) -> "SandboxConfig":
        if self.type == SandboxType.SUBSTRATE and self.substrate is None:
            raise ValueError("sandbox.substrate is required when sandbox.type is 'substrate'")
        return self
