# FastAPI serving image (CPU only). GGUF inference runs in a separate container.
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

# Lean runtime deps for serving + teleconsultations imports used by Phase 1.
COPY requirements-serving.txt /tmp/requirements-serving.txt
RUN pip install --no-cache-dir -r /tmp/requirements-serving.txt \
    && rm /tmp/requirements-serving.txt

# Keep package import integrity (relative imports under teleconsultations/).
COPY teleconsultations/__init__.py teleconsultations/__init__.py
COPY teleconsultations/config.py teleconsultations/config.py
COPY teleconsultations/dataset.py teleconsultations/dataset.py
COPY teleconsultations/inference.py teleconsultations/inference.py
COPY teleconsultations/slm_benchmark_specialty_prompt.py teleconsultations/slm_benchmark_specialty_prompt.py
COPY teleconsultations/preprocessing teleconsultations/preprocessing
COPY teleconsultations/ontologies teleconsultations/ontologies

COPY serving /app/serving

EXPOSE 8000

CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
