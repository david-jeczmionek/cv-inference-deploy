# CPU inference image.
#
# Build: docker build -t cv-inference .
# Run:   docker run -p 8080:8080 -e API_KEY=... cv-inference   (or -e AUTH_DISABLED=true locally)
#
# Notes:
# - torch and torchvision come from https://download.pytorch.org/whl/cpu (CPU
#   wheels, no CUDA libraries), pinned to the versions in requirements.txt.
# - Python 3.11, the version CI tests.
# - Runs as a non-root user (required or recommended by most platforms).
# - The model is loaded lazily on the first request; /healthz answers once
#   the torch import finishes, before the model is loaded.

FROM python:3.11-slim

WORKDIR /app

# Install dependencies first so the layer caches across code changes
COPY requirements.txt .
RUN TORCH=$(grep -E '^torch==' requirements.txt) \
    && TV=$(grep -E '^torchvision==' requirements.txt) \
    && pip install --no-cache-dir "$TORCH" "$TV" --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app/ ./app/

# Non-root user; give it a writable home for the torch checkpoint cache
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /home/appuser/.cache \
    && chown -R appuser:appuser /app /home/appuser
USER appuser
ENV HOME=/home/appuser

ENV PYTHONUNBUFFERED=1
EXPOSE 8080

# PORT is set by Cloud Run and similar platforms; 8080 otherwise. exec hands PID 1 (and SIGTERM)
# to uvicorn.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port \"${PORT:-8080}\""]
