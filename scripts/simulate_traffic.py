import argparse
import json
from time import sleep

import requests

from src.ab_policy import default_policy
from src.ab_store import ABStore, assign_group, experiment_id, holdout_identity
from src.model_registry import registry_lock
from src.prepare_data import dataframe_bytes, prepare, read_split
from src.io_utils import sha256
from src.schema import FEATURES, LABELS, ROW_ID, TARGET

API_URL = "http://127.0.0.1:8000"
EXPERIMENT = "lab5-credit-ab"


def send(session, base_url, path, **body):
    for attempt in range(3):
        try:
            response = session.post(f"{base_url}{path}", json=body, timeout=20)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 2:
                raise
            sleep(attempt + 1)
            continue
        if response.status_code < 500 or attempt == 2:
            if not response.ok:
                raise RuntimeError(f"{path} returned {response.status_code}: {response.text}")
            return response.json()
        sleep(attempt + 1)


def simulate(name=EXPERIMENT, api_url=API_URL):
    experiment_id(name)
    prepare()
    frame = read_split("ab_test")
    batch_hash = sha256(dataframe_bytes(frame))
    store = ABStore()

    with requests.Session() as session:
        with registry_lock():
            experiment = store.experiment(name)
            if experiment is None:
                response = session.get(f"{api_url}/status", params={"refresh": 1}, timeout=30)
                response.raise_for_status()
                status = response.json()
                a, b = status["versions"]["A"], status["versions"]["B"]
                percent = status["configured_traffic_percent"]["B"]
                if not 1 <= percent <= 99:
                    raise ValueError("Set traffic to a split such as 50/50 before running the experiment")
                experiment = store.start_experiment(name, a, b, percent, batch_hash, len(frame), default_policy())

        if experiment["data_sha256"] != batch_hash or experiment["state"] == "aborted":
            raise ValueError("The experiment is aborted or belongs to a different holdout")
        if experiment["state"] == "running":
            existing, _ = store.observations(name)
            recorded_ids = {row["request_id"] for row in existing if row["true_label"] is not None}
            for record in frame.to_dict(orient="records"):
                user_id, request_id = holdout_identity(name, record[ROW_ID])
                if request_id in recorded_ids:
                    continue
                reply = send(
                    session, api_url, "/predict", user_id=user_id, request_id=request_id, experiment_id=name,
                    features={field: record[field] for field in FEATURES},
                )
                group = assign_group(user_id, experiment["b_percent"])
                if (
                    reply["request_id"] != request_id or reply["group"] != group or reply["experiment_id"] != name
                    or reply["model_version"] != experiment[f"version_{group.lower()}"]
                    or reply["predicted_class"] not in LABELS.values()
                    or not 0 <= reply["probability_good"] <= 1
                ):
                    raise RuntimeError(f"Prediction does not match the experiment snapshot: {reply}")
                store.attach_truth(name, request_id, record[TARGET])
            store.finish_experiment(name)
    observations, errors = store.observations(name)
    counts = {group: sum(row["ab_group"] == group for row in observations) for group in ("A", "B")}
    total = sum(counts.values())
    result = {
        "experiment_id": name, "total": total, "counts": counts,
        "actual_percent": {group: round(n / total * 100, 2) for group, n in counts.items()},
        "configured_b_percent": experiment["b_percent"], "technical_errors": errors,
    }
    print(json.dumps(result, ensure_ascii=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Send each held-out credit-g record exactly once")
    parser.add_argument("--experiment-id", default=EXPERIMENT)
    parser.add_argument("--api-url", default=API_URL)
    parser.add_argument("--abort", action="store_true", help="Close a stopped experiment and restore 100/0")
    args = parser.parse_args()
    if args.abort:
        ABStore().finish_experiment(experiment_id(args.experiment_id), abort=True)
    else:
        simulate(args.experiment_id, args.api_url.rstrip("/"))
