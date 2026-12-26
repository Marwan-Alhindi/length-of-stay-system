# One image for all three services (api, worker, mlflow). They differ only in the command.
FROM python:3.13-slim

# libgomp1: the OpenMP runtime LightGBM needs
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY configs ./configs

ENV LOS_HOME=/app \
    LOS_DATA_DIR=/data \
    LOS_REPORTS_DIR=/reports \
    LOS_ARTIFACT_DIR=/mlartifacts \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    PYTHONUNBUFFERED=1

# run as a normal user, not root
RUN useradd --create-home --uid 1000 los && mkdir -p /data /reports /mlartifacts && chown -R los:los /app /data /reports /mlartifacts
USER los

EXPOSE 8000
CMD ["los", "serve", "--host", "0.0.0.0", "--port", "8000"]
