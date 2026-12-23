FROM python:3.11.14-slim-bookworm AS base

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/matplotlib
WORKDIR /project

FROM base AS ml-dependencies
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
ENV PATH="/opt/ml/bin:${PATH}"
COPY requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,id=lab5-pip,target=/root/.cache/pip python -m venv /opt/ml \
    && /opt/ml/bin/python -m pip install pip==25.3 \
    && /opt/ml/bin/python -m pip install --no-compile -r /tmp/requirements.txt \
    && /opt/ml/bin/python -m pip check

FROM ml-dependencies AS lab
COPY src ./src
COPY scripts ./scripts
COPY tests ./tests
COPY assets ./assets
COPY app.py .
RUN mkdir -p /state/data /state/models /state/logs /state/mlflow /project/reports

FROM base AS airflow-dependencies
RUN python -m venv /opt/airflow-venv \
    && /opt/airflow-venv/bin/python -m pip install --no-cache-dir pip==25.3 \
    && /opt/airflow-venv/bin/python -m pip install --no-cache-dir \
        "apache-airflow==2.10.5" psycopg2-binary \
        --constraint https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.11.txt \
    && /opt/airflow-venv/bin/python -m pip check

FROM lab AS airflow
COPY --from=airflow-dependencies /opt/airflow-venv /opt/airflow-venv
COPY dags /project/dags
ENV PATH="/opt/airflow-venv/bin:${PATH}" AIRFLOW_HOME=/opt/airflow ML_PYTHON=/opt/ml/bin/python
RUN mkdir -p /opt/airflow/logs
