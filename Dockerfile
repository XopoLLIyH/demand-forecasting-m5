FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[catboost,dashboard]"
COPY artifacts ./artifacts
EXPOSE 8000
CMD ["uvicorn", "demand_forecasting.api:app", "--host", "0.0.0.0", "--port", "8000"]
