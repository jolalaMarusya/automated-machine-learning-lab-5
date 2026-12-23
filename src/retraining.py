import argparse
import json
import re
from shutil import copyfile

import joblib

from src.automl_train import train
from src.config import MODEL_NAME, MODELS_DIR, REPORTS_DIR, VAL_MAX_F1_DROP, VAL_MIN_AUC, VAL_MIN_F1
from src.drift_detection import compare, plot_drift
from src.io_utils import file_lock, read_json, sha256, write_bytes, write_json
from src.metrics import evaluate, scalar_metrics
from src.model_registry import PRODUCTION, STAGING, connect, ensure_version, live_versions, load_version, registry_lock, transition
from src.prepare_data import audit_splits, dataframe_bytes, prepare, read_batch, read_split


def run_directory(run_id):
    safe = re.sub(r"[^a-zA-Z0-9_-]+", "-", run_id)[:50]
    return REPORTS_DIR / "runs" / f"{safe}-{sha256(run_id.encode())[:10]}"


def candidate_directory(info):
    return MODELS_DIR / MODEL_NAME / "batches" / info["batch_sha256"]


def load_current(run, scenario):
    manifest = prepare()
    current = read_split(f"current_{scenario}")
    audit_splits({name: read_split(name) for name in ("reference", "validation", "ab_test")} | {"current": current})
    data = dataframe_bytes(current)
    write_bytes(run / "current.csv", data)
    return {"scenario": scenario, "rows": len(current), "batch_sha256": sha256(data),
            "data_layout_sha256": manifest["layout_sha256"]}


def detect_drift(run, info):
    report = {**info, **compare(read_split("reference"), read_batch(run / "current.csv"))}
    plot_drift(report, run / "age_distribution.png")
    return report


def branch_drift(run, info):
    report = read_json(run / "drift.json")
    completed = candidate_directory(info) / "outcome.json"
    if not report["drift"]:
        decision = "no_drift"
    elif completed.exists():
        decision = "already_processed"
    else:
        decision = "retrain"
    print(f"age PSI={report['features']['age']['psi']:.6f}; threshold={report['threshold']:.6f}; decision={decision}")
    return {"decision": decision}


def train_model(run, info):
    directory = candidate_directory(info)
    with file_lock(directory / ".train.lock"):
        marker = directory / "training.json"
        if marker.exists():
            result = read_json(marker)
            print(f"Reusing trained pipeline for batch {info['batch_sha256']}")
        else:
            result = train(read_batch(run / "current.csv"), directory,
                           info["batch_sha256"], info["data_layout_sha256"])
    copyfile(directory / "pycaret_comparison.csv", run / "pycaret_comparison.csv")
    return result


def validate_candidate(run, info):
    training = read_json(run / "training.json")
    client = connect()
    production = live_versions(client).get(PRODUCTION)
    if production is None:
        raise RuntimeError("No Production version to validate against")
    if client.get_model_version(MODEL_NAME, production).tags.get("data_layout_sha256") != info["data_layout_sha256"]:
        raise RuntimeError("Production and validation split belong to different data layouts")
    frame = read_split("validation")
    baseline = evaluate(load_version(production), frame)
    candidate = evaluate(joblib.load(training["model_file"]), frame)
    checks = {
        "minimum_f1": candidate["f1"] >= VAL_MIN_F1,
        "acceptable_f1_drop": baseline["f1"] - candidate["f1"] <= VAL_MAX_F1_DROP,
        "minimum_roc_auc": candidate["roc_auc"] is not None and candidate["roc_auc"] >= VAL_MIN_AUC,
    }
    result = {
        "rows": len(frame), "production_version": production, "candidate_run_id": training["run_id"],
        "production": baseline, "candidate": candidate, "checks": checks, "passed": all(checks.values()),
        "criteria": {"min_f1": VAL_MIN_F1, "max_f1_drop": VAL_MAX_F1_DROP, "min_roc_auc": VAL_MIN_AUC},
    }
    for key, value in scalar_metrics(candidate).items():
        client.log_metric(training["run_id"], f"validation_{key}", value)
    client.log_dict(training["run_id"], result, "validation.json")
    client.set_tag(training["run_id"], "validation_passed", str(result["passed"]).lower())
    if not result["passed"]:
        write_json(candidate_directory(info) / "outcome.json", {"result": "rejected", **result})
    return result


def register_candidate(run, info):
    check = read_json(run / "validation.json")
    if not check["passed"]:
        raise RuntimeError("Candidate did not pass the validation gate")
    training = read_json(run / "training.json")
    client = connect()
    with registry_lock():
        version = ensure_version(client, training["run_id"], {
            "role": "candidate", "batch_sha256": info["batch_sha256"],
            "data_layout_sha256": info["data_layout_sha256"],
            "validation_f1": check["candidate"]["f1"], "validation_auc": check["candidate"]["roc_auc"],
        })
    print(f"Registered {MODEL_NAME} version {version}")
    return {"version": version, "run_id": training["run_id"]}


def stage_candidate(run, info):
    registration = read_json(run / "registration.json")
    check = read_json(run / "validation.json")
    client = connect()
    version = registration["version"]
    with registry_lock():
        stages = live_versions(client)
        if stages.get(STAGING) != version:
            if stages.get(PRODUCTION) != check["production_version"]:
                raise RuntimeError("Production changed after validation; rerun the DAG to revalidate")
            transition(client, version, STAGING)
        result = {**registration, "result": "staged", "stage": STAGING}
        write_json(candidate_directory(info) / "outcome.json", result)
    print(f"{MODEL_NAME} version {version} is Staging")
    return result


STEPS = {
    "detect": (detect_drift, "drift.json"),
    "branch": (branch_drift, "branch.json"),
    "train": (train_model, "training.json"),
    "validate": (validate_candidate, "validation.json"),
    "register": (register_candidate, "registration.json"),
    "stage": (stage_candidate, "staging.json"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["load", *STEPS])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--scenario", choices=["normal", "drift"], default="normal")
    args = parser.parse_args()
    run = run_directory(args.run_id)
    if args.step == "load":
        result, output = load_current(run, args.scenario), "batch.json"
    else:
        function, output = STEPS[args.step]
        result = function(run, read_json(run / "batch.json"))
    write_json(run / output, result)
    print("STEP_RESULT " + json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
