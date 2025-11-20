FROM python:3.11-slim AS builder
WORKDIR /app

# Instalar dependencias del sistema
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    git \
    ffmpeg \
    build-essential \
    libsndfile1 \
    espeak-ng \
    && rm -rf /var/lib/apt/lists/*

# Actualizar pip
RUN python -m pip install --upgrade pip setuptools wheel

# Copiar e instalar dependencias
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Stage final
FROM python:3.11-slim
WORKDIR /app

# Instalar dependencias de runtime (incluyendo espeak-ng)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    espeak-ng \
    fontconfig \
    && rm -rf /var/lib/apt/lists/*

# Copiar paquetes instalados
COPY --from=builder /usr/local /usr/local

# Copiar código
COPY . .

# Crear directorios con permisos adecuados
RUN mkdir -p /app/results \
    /app/.cache \
    /app/pretrained_models \
    /tmp/fontconfig \
    /root/.cache \
    /root/.local/share/tts && \
    chmod -R 777 /app /tmp/fontconfig /root/.cache /root/.local

ENV PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    FONTCONFIG_PATH=/tmp/fontconfig \
    XDG_CACHE_HOME=/app/.cache

CMD ["python", "main.py"]