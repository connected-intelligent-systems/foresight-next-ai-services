# syntax=docker/dockerfile:1
# Build with the repository root as the context.
FROM python:3.12-slim
ARG VARIANT=cpu

WORKDIR /app
RUN useradd -m appuser && apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY load-forecasting/requirements*.txt ./
RUN pip install --no-cache-dir -r "requirements-$VARIANT.txt" && pip check

COPY load-forecasting/models ./models
COPY load-forecasting/src ./src
COPY LICENSE NOTICE.md THIRD_PARTY_NOTICES.md /usr/share/doc/foresight-next-ai-services/
COPY licenses/ /usr/share/doc/foresight-next-ai-services/licenses/
COPY scripts/package-notices.py /usr/share/doc/foresight-next-ai-services/
RUN python3 /usr/share/doc/foresight-next-ai-services/package-notices.py
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=90s \
    CMD ["python3", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["gunicorn", "-b", "0.0.0.0:8000", "--timeout", "120", "src.flask_server:create_app()"]
