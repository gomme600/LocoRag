FROM python:3.11-slim

WORKDIR /app

# System dependencies for document parsing
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code
COPY app.py config_mgr.py config.json ingestion.py llm.py orchestrator.py retrieval.py routes.py ./
COPY templates/ templates/

# Volumes for persistent data
VOLUME ["/docs", "/data/chroma"]

EXPOSE 5000

# Health check
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:5000/api/health', timeout=3)" || exit 1

CMD ["python", "app.py"]
