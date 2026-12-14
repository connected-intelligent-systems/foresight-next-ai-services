# syntax=docker/dockerfile:1
# Build with the repository root as the context.
FROM python:3.10-slim-bookworm AS models
WORKDIR /data
ADD --checksum=sha256:39b83984bb49179d96c047a07e2d33e6955c484aabcbd9298d956685c958687a https://cloud.dfki.de/owncloud/index.php/s/rB35AkfBsb8n275/download?path=%2F&files=models_data.tar.xz /models.tar.xz
RUN python -c "import tarfile; tarfile.open('/models.tar.xz').extractall(filter='data')"

FROM python:3.10-slim-bookworm
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

WORKDIR /app
RUN useradd -m appuser && apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY nilm/requirements.txt ./
RUN pip download --no-cache-dir --no-deps --dest /tmp torch==2.2.0 --index-url "$TORCH_INDEX_URL" && \
    pip install --no-cache-dir /tmp/torch-*.whl -r requirements.txt && rm /tmp/torch-*.whl && pip check

COPY --from=models /data/ /app/
COPY nilm/settings.json ./
COPY nilm/src ./src
COPY LICENSE NOTICE.md THIRD_PARTY_NOTICES.md /usr/share/doc/foresight-next-ai-services/
COPY licenses/ /usr/share/doc/foresight-next-ai-services/licenses/
COPY scripts/package-notices.py /usr/share/doc/foresight-next-ai-services/
RUN python3 /usr/share/doc/foresight-next-ai-services/package-notices.py
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=90s \
    CMD ["python3", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["gunicorn", "-b", "0.0.0.0:8000", "--timeout", "120", "src.app:create_app()"]
