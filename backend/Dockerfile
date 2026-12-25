# Build context is the repository root (see docker-compose.yml) so the
# shared tepd_sim engine package can be copied alongside the API.
FROM python:3.12-slim

WORKDIR /app
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY tepd_sim tepd_sim
COPY backend/app backend/app

ENV TEPD_DB_PATH=/app/data/runs.db
RUN mkdir -p /app/data
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "8000"]
