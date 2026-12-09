FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    PORT=7860

# System runtime libraries required by rasterio (GDAL) and HTTPS /vsicurl/
RUN apt-get update && \
    apt-get install -y --no-install-recommends libexpat1 ca-certificates libgomp1 && \
    rm -rf /var/lib/apt/lists/* && \
    useradd -m -u 1000 appuser

WORKDIR /app

COPY api/requirements.txt /app/api/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/api/requirements.txt && \
    python -c "import rasterio, scipy, pandas, matplotlib, fastapi; from google import genai; print('Backend imports OK')"

COPY --chown=1000:1000 api /app/api
COPY --chown=1000:1000 processed_data /app/processed_data

USER 1000
WORKDIR /app/api

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"7860\")}/health', timeout=3)"

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}"]
