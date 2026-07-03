FROM mcr.microsoft.com/playwright/python:v1.58.0-noble

# ── Python settings ────────────────────────────────────────────────────
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# ── Dependencias Python ────────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Código de la aplicación ────────────────────────────────────────────
# La imagen es compartida por tres tasks ECS:
#   - tfm-scraper          (entrypoint: docker_entrypoint.py)
#   - tfm-silver-promoter  (entrypoint override: docker_entrypoint_silver.py)
#   - tfm-gold-promoter    (entrypoint override: docker_entrypoint_gold.py)
COPY scraping/                    ./scraping/
COPY processing/                  ./processing/
COPY docker/docker_entrypoint.py         .
COPY docker/docker_entrypoint_silver.py  .
COPY docker/docker_entrypoint_gold.py    .

# ── Directorio de salida ───────────────────────────────────────────────
RUN mkdir -p /app/data/raw

# ── Verificar que Playwright encuentra Chromium ─────────────────────────
RUN python -c "from playwright.sync_api import sync_playwright; pw=sync_playwright().start(); print('Chromium:', pw.chromium.executable_path); pw.stop()"

ENTRYPOINT ["python", "/app/docker_entrypoint.py"]
