# CPU inference image.
#
# Build: docker build -t cv-inference .
# Run:   docker run -p 8080:8080 cv-inference
#
# Notes:
# - CPU-only torch wheels are pulled from the official index; for a smaller
#   image, point pip at https://download.pytorch.org/whl/cpu instead.
# - Runs as a non-root user (required or recommended by most platforms).
# - The model is loaded lazily on the first request; the container is "up"
#   (and /healthz green) within a couple of seconds.

FROM python:3.12-slim

WORKDIR /app

# Install dependencies first so the layer caches across code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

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

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
