# syntax=docker/dockerfile:1
# Build context: ai_assist/
FROM python:3.12-slim

ARG INSTALL=local
# Where PyTorch comes from: the CPU index keeps the image several GB smaller. compose.gpu.yml selects the CUDA one.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ROOT_USER_ACTION=ignore

WORKDIR /app
COPY backend/requirements-*.txt ./
RUN if [ "$INSTALL" != cloud ]; then pip install torch torchvision --index-url "$TORCH_INDEX"; fi
RUN pip install -r "requirements-${INSTALL}.txt"
# Ultralytics pulls in the desktop build of OpenCV, which needs libGL. Put the headless one in its place.
RUN if [ "$INSTALL" = full ]; then \
        pip uninstall -y opencv-python opencv-python-headless && pip install "opencv-python-headless>=4.10"; \
    fi
COPY plugins /app/plugins
RUN if [ -f plugins/requirements.txt ]; then pip install -r plugins/requirements.txt; fi
COPY backend/ls_ai ./ls_ai

ENV PYTHONPATH=/app:/app/plugins \
    AI_MODELS_FILE=/app/config/models.yaml \
    AI_WEIGHTS_DIR=/cache/weights \
    HF_HOME=/cache/huggingface \
    YOLO_CONFIG_DIR=/cache \
    YOLO_AUTOINSTALL=false

RUN useradd --create-home app && mkdir -p /cache/weights && chown -R app /cache
USER app
EXPOSE 9090
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=6 \
    CMD ["python", "-c", "import socket; socket.create_connection(('127.0.0.1', 9090), 3)"]
CMD ["uvicorn", "--factory", "ls_ai.server:build", "--host", "0.0.0.0", "--port", "9090"]
