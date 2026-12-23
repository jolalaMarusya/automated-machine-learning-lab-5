"""Daily drift check; ML work runs in its own Python environment."""
import json
import os
import subprocess
from datetime import timedelta

from pendulum import datetime

from airflow.decorators import dag, task
from airflow.models.param import Param
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import get_current_context


def run_step(step, scenario=None):
    cmd = [
        os.environ.get("ML_PYTHON", "/opt/ml/bin/python"), "-m", "src.retraining", step,
        "--run-id", get_current_context()["run_id"],
    ]
    if scenario is not None:
        cmd.extend(["--scenario", scenario])
    process = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
    print(process.stdout, flush=True)
    process.check_returncode()
    payload = next((line[len("STEP_RESULT "):] for line in reversed(process.stdout.splitlines())
                    if line.startswith("STEP_RESULT ")), None)
    if payload is None:
        raise RuntimeError(f"Missing output from retraining step {step}")
    return json.loads(payload)


@dag(
    dag_id="ml_retraining_pipeline",
    schedule="@daily",
    start_date=datetime(2024, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    max_active_tasks=1,
    default_args={"retries": 1, "retry_delay": timedelta(seconds=20)},
    params={"scenario": Param(os.getenv("DEFAULT_SCENARIO", "normal"), enum=["normal", "drift"])},
    tags=["lab5", "ml"],
)
def ml_retraining_pipeline():
    @task
    def load_current():
        run_step("load", get_current_context()["params"]["scenario"])

    @task
    def detect_drift():
        run_step("detect")

    @task.branch
    def branch_on_drift():
        branch = run_step("branch")
        return "train_candidate" if branch["decision"] == "retrain" else "skip_retraining"

    @task
    def train_candidate():
        run_step("train")

    @task.branch
    def validate_candidate():
        return "register_candidate" if run_step("validate")["passed"] else "reject_candidate"

    @task
    def register_candidate():
        run_step("register")

    @task
    def stage_candidate():
        run_step("stage")

    branch = branch_on_drift()
    load_current() >> detect_drift() >> branch
    validation = validate_candidate()
    branch >> train_candidate() >> validation
    branch >> EmptyOperator(task_id="skip_retraining")
    validation >> register_candidate() >> stage_candidate()
    validation >> EmptyOperator(task_id="reject_candidate")


pipeline = ml_retraining_pipeline()
