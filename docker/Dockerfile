FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir \
    langgraph==1.0.4 pydantic==2.12.5 pydantic-settings==2.12.0 \
    pandas==2.3.3 numpy==2.2.6 rank-bm25==0.2.2 httpx==0.26.0 \
    fastapi==0.109.0 uvicorn==0.27.0 sse-starlette==2.0.0 structlog==26.1.0 \
    anthropic==2.14.0 openai==1.54.0
COPY nidan /app/nidan
RUN useradd --uid 10001 --create-home nidan && mkdir -p /app/data/runs && chown -R nidan:nidan /app/data
USER nidan
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["python", "-m", "uvicorn", "nidan.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
