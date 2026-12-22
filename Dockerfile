FROM python:3.12-slim

WORKDIR /app

# Copy pinned dependencies first for better Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project code, web UI, datasets, and trained models
COPY src/ ./src/
COPY web/ ./web/
COPY app.py .
COPY data/ ./data/
COPY models/ ./models/

EXPOSE 8000 8501

# Default command runs FastAPI; override in docker-compose.yml for Streamlit
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
