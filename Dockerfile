FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY src /app/src
COPY app /app/app
COPY artifacts/model_metadata.json /app/artifacts/model_metadata.json
COPY artifacts/champion_model.joblib /app/artifacts/champion_model.joblib
COPY artifacts/reference_feature_stats.json /app/artifacts/reference_feature_stats.json
COPY artifacts/registry_evidence.json /app/artifacts/registry_evidence.json
COPY artifacts/drift_report.json /app/artifacts/drift_report.json
COPY artifacts/plots/drift_monitoring_simulation.png /app/artifacts/plots/drift_monitoring_simulation.png

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health')"

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
