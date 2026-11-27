# Nidan web application image (local docker compose and Azure App Service).
# Data is never baked in: /app/data is a volume locally and the Azure Files share on App Service.
FROM python:3.11.18-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# One list of pinned versions for every environment: requirements-hosted.txt = requirements.txt + model SDKs.
COPY requirements.txt requirements-hosted.txt /app/
RUN pip install --no-cache-dir -r requirements-hosted.txt

COPY nidan /app/nidan
RUN useradd --uid 10001 --create-home nidan && mkdir -p /app/data/runs && chown -R nidan:nidan /app/data

# The commit this image was built from, reported by /health so a deployment can confirm what is live.
ARG BUILD_SHA=""
ENV NIDAN_BUILD_SHA=${BUILD_SHA}
LABEL org.opencontainers.image.source="https://github.com/team-sarva-t12/nidan" \
      org.opencontainers.image.revision="${BUILD_SHA}"

USER nidan
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
# One worker: investigation and replay jobs live in this process's memory. --proxy-headers: behind App Service's
# front end, which terminates HTTPS.
CMD ["python", "-m", "uvicorn", "nidan.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", \
     "--proxy-headers", "--forwarded-allow-ips", "*"]
