FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

WORKDIR /app

# torch CPU primero (≈200 MB en lugar de ≈2 GB con CUDA); requirements.txt fija la misma versión.
COPY requirements.txt .
RUN pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

COPY backend ./backend
COPY evaluation ./evaluation

EXPOSE 8000
