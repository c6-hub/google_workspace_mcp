FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv for faster dependency management
RUN pip install --no-cache-dir uv

COPY . .

# Install Python dependencies using uv sync
RUN uv sync --frozen --no-dev --extra disk

# Create non-root user for security
RUN useradd --create-home --shell /bin/bash app \
    && chown -R app:app /app

# Give read and write access to the store_creds volume
RUN mkdir -p /app/store_creds \
    && chown -R app:app /app/store_creds \
    && chmod 755 /app/store_creds

USER app

# Expose port (use default of 8000 if PORT not set)
EXPOSE 8000
# Expose additional port if PORT environment variable is set to a different value
ARG PORT
EXPOSE ${PORT:-8000}

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD sh -c 'curl -f http://localhost:${PORT:-8000}/health || exit 1'

# c6-hub SEC-07: tool selection is configured ONLY through the WORKSPACE_MCP_*
# env vars that main.py already reads (WORKSPACE_MCP_TOOL_TIER,
# WORKSPACE_MCP_TOOLS, WORKSPACE_MCP_PERMISSIONS, WORKSPACE_MCP_READ_ONLY) plus
# the WORKSPACE_MCP_MAX_TOOL_TIER ceiling. The legacy TOOL_TIER / TOOLS vars used
# to be expanded into --tool-tier / --tools CLI flags here, and a CLI flag beats
# WORKSPACE_MCP_TOOL_TIER: a stale TOOL_TIER=extended in a deploy .env silently
# widened production to 93 tools (audit 2026-09-15). They are no longer read.
ENTRYPOINT ["uv", "run", "main.py"]
CMD ["--transport", "streamable-http"]
