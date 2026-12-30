FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src/ src/
COPY scripts/ scripts/
COPY api/ api/
COPY app/ app/
COPY reports/ reports/
COPY artifacts/ artifacts/

RUN pip install --no-cache-dir -e . --no-deps

EXPOSE 8000 8501

# Default runs the FastAPI service; override command to run Streamlit dashboard
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
