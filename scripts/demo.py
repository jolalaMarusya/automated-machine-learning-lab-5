import argparse
import os
from time import monotonic, sleep
from uuid import uuid4

import requests

from scripts.simulate_traffic import API_URL, EXPERIMENT, send, simulate
from src.ab_analysis import analyze
from src.ab_store import ABStore
from src.config import AB_TEST_PERCENT, REPORTS_DIR
from src.io_utils import read_json, write_json
from src.prepare_data import prepare, read_split
from src.promotion import promote
from src.retraining import run_directory
from src.schema import FEATURES

DAG_ID = "ml_retraining_pipeline"


def airflow_run(session, base, run_id, scenario):
    collection = f"{base}/dags/{DAG_ID}/dagRuns"
    url = f"{collection}/{run_id}"
    deadline = monotonic() + 720
    while True:
        response = session.get(f"{base}/dags/{DAG_ID}", timeout=15)
        if response.status_code != 404 or monotonic() >= deadline:
            response.raise_for_status()
            break
        sleep(3)
    response = session.get(url, timeout=15)
    if response.status_code == 404:
        start = session.post(collection, json={"dag_run_id": run_id, "conf": {"scenario": scenario}}, timeout=15)
        if start.status_code != 409:
            start.raise_for_status()
    else:
        response.raise_for_status()
    print(f"Airflow {scenario}: {run_id}", flush=True)

    while monotonic() < deadline:
        response = session.get(url, timeout=15)
        response.raise_for_status()
        state = response.json()["state"]
        if state == "success":
            response = session.get(f"{url}/taskInstances", timeout=15)
            response.raise_for_status()
            return {item["task_id"]: item["state"] for item in response.json()["task_instances"]}
        if state == "failed":
            raise RuntimeError(f"Airflow run {run_id} failed; inspect task logs in the Airflow UI")
        sleep(3)
    raise TimeoutError(f"Airflow run {run_id} did not finish in 12 minutes")


def show_dynamic_traffic(api_url):
    events = []
    features = read_split("current_normal").loc[:, list(FEATURES)].head(3).to_dict(orient="records")
    # These three probe users cover stable A, a route change, and stable B.
    users = ("traffic-probe-0", "traffic-probe-4", "traffic-probe-5")
    with requests.Session() as session:
        original = session.get(f"{api_url}/status", timeout=30)
        original.raise_for_status()
        original_percent = original.json()["configured_traffic_percent"]["B"]
        try:
            for percent in (50, 30):
                status = send(session, api_url, "/traffic", b_percent=percent)
                examples = []
                for user, row in zip(users, features):
                    reply = send(session, api_url, "/predict", user_id=user,
                                 request_id=str(uuid4()), features=row)
                    examples.append({"user_id": user, **reply})
                events.append({"configured": status["configured_traffic_percent"],
                               "effective": status["effective_traffic_percent"], "predictions": examples})
                print(f"Traffic A/B {100-percent}/{percent}; probe groups {[row['group'] for row in examples]}")
        finally:
            send(session, api_url, "/traffic", b_percent=original_percent)
    write_json(REPORTS_DIR / "traffic_demo.json", events)
    return events


def demo(api_url, airflow_url):
    from src.config import MODEL_NAME

    manifest = prepare()
    key = manifest["layout_sha256"][:12]
    summary = {"model_name": MODEL_NAME, "runs": {}}

    with requests.Session() as session:
        session.auth = (os.getenv("AIRFLOW_USER", "lab5"), os.getenv("AIRFLOW_PASSWORD", "lab5"))
        for scenario in ("normal", "drift"):
            run_id = f"lab5-{scenario}-{key}"
            states = airflow_run(session, airflow_url, run_id, scenario)
            directory = run_directory(run_id)
            drift = read_json(directory / "drift.json")
            summary["runs"][scenario] = {"run_id": run_id, "task_states": states, "drift": drift}
            if scenario == "normal" and (drift["drift"] or states["train_candidate"] != "skipped"):
                raise RuntimeError("Normal scenario did not skip retraining")
            if scenario == "drift" and not drift["drift"]:
                raise RuntimeError("Drift scenario did not trigger the configured PSI threshold")
            print(f"{scenario}: PSI={drift['features']['age']['psi']:.4f}; train={states['train_candidate']}")

    check_path = directory / "validation.json"
    if check_path.exists():
        summary["validation"] = read_json(check_path)
        if not summary["validation"]["passed"]:
            summary["result"] = "validation_rejected"
            write_json(REPORTS_DIR / "demo.json", summary)
            print(f"Candidate rejected on validation: {summary['validation']['checks']}")
            return

    existing = ABStore().experiment(EXPERIMENT)
    if existing is None:
        status = requests.get(f"{api_url}/status", params={"refresh": 1}, timeout=30)
        status.raise_for_status()
        if status.json()["versions"]["B"] is None:
            summary["result"] = "no_staging_candidate"
            write_json(REPORTS_DIR / "demo.json", summary)
            print("No candidate in Staging. Check the drift run and validation output.")
            return
        show_dynamic_traffic(api_url)
        with requests.Session() as session:
            send(session, api_url, "/traffic", b_percent=AB_TEST_PERCENT)
    demo_path = REPORTS_DIR / "traffic_demo.json"
    if demo_path.exists():
        summary["traffic_demo"] = read_json(demo_path)
    summary["simulation"] = simulate(EXPERIMENT, api_url)
    analyze(EXPERIMENT)
    summary["decision"] = promote(EXPERIMENT, api_url)
    summary["result"] = summary["decision"]["decision"]
    write_json(REPORTS_DIR / "demo.json", summary)
    print(f"Reports: {REPORTS_DIR / 'ab' / EXPERIMENT}; decision: {summary['result']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-url", default=API_URL)
    parser.add_argument("--airflow-url", default=os.environ.get("AIRFLOW_API_URL", "http://127.0.0.1:8085/api/v1"))
    args = parser.parse_args()
    demo(args.api_url.rstrip("/"), args.airflow_url.rstrip("/"))
