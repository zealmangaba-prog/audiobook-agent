FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8000

# Install ffmpeg (required by pydub for MP3 stitching and export)
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first to preserve Docker layer caching
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy only runtime files
COPY app ./app
COPY static ./static

# Run as a non-root user with write access restricted to /app/output
RUN useradd --create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /app/output \
    && chown -R appuser:appuser /app/output

USER appuser

EXPOSE 8000

# Uses stdlib urllib so curl does not need to be added to the image
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3)" || exit 1

# exec lets uvicorn receive SIGTERM directly; PORT works for both App Runner (8000) and Render ($PORT)
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
