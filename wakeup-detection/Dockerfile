# syntax=docker/dockerfile:1
# Build with the repository root as the context.
ARG BASE_IMAGE=python:3.10-slim-bookworm
FROM ${BASE_IMAGE}

WORKDIR /app
RUN useradd -m appuser && apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY wakeup-detection/requirements.txt ./
# The TensorFlow GPU base contains a distutils installation of blinker.
RUN pip3 install --no-cache-dir --ignore-installed blinker==1.9.0 && \
    pip3 install --no-cache-dir -r requirements.txt

COPY wakeup-detection/res/*.h5 ./res/
COPY wakeup-detection/src ./src
COPY LICENSE NOTICE.md THIRD_PARTY_NOTICES.md /usr/share/doc/foresight-next-ai-services/
COPY licenses/ /usr/share/doc/foresight-next-ai-services/licenses/
COPY scripts/package-notices.py /usr/share/doc/foresight-next-ai-services/
RUN python3 /usr/share/doc/foresight-next-ai-services/package-notices.py
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=90s \
    CMD ["python3", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["gunicorn", "-b", "0.0.0.0:8000", "--timeout", "120", "src.server.flask_server:create_app()"]
