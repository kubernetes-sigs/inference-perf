# Build stage - install dependencies
FROM python:3.12.11-alpine3.22 AS builder

# PyAV (multimodal extra) has no musl wheel; compile from source needs the
# ffmpeg headers + toolchain.
RUN apk add --no-cache build-base ffmpeg-dev pkgconf

# Install PDM
RUN pip install --no-cache-dir pdm

WORKDIR /workspace

# Copy dependency files
COPY pyproject.toml pdm.lock ./

# Copy source code (needed for PDM to resolve the project)
COPY inference_perf ./inference_perf

# Optional dependency groups to add, comma-separated, e.g.
# `docker build --build-arg PDM_GROUPS=otel .` for OpenTelemetry export, or
# `PDM_GROUPS=sandbox` for the sandbox's Substrate backend (grpcio, protobuf).
ARG PDM_GROUPS=""

# Install dependencies using PDM (this will create .venv and install all prod dependencies)
RUN pdm install --prod ${PDM_GROUPS:+-G ${PDM_GROUPS}} --no-lock --no-editable && \
    pip cache purge

# Runtime stage - minimal image
FROM python:3.12.11-alpine3.22

# PyAV links against libav* at runtime.
RUN apk add --no-cache ffmpeg-libs

WORKDIR /workspace

# Copy installed dependencies from builder (PDM's virtual environment)
COPY --from=builder /workspace/.venv /workspace/.venv

# Copy application code
COPY config.yml ./
COPY inference_perf ./inference_perf

# Set PYTHONPATH and PATH to use virtual environment
ENV PYTHONPATH=/workspace
ENV PATH="/workspace/.venv/bin:$PATH"

# Run inference-perf using the virtual environment's Python
CMD ["python", "inference_perf/main.py", "--config_file", "config.yml"]
