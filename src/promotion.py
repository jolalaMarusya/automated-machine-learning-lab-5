import argparse
import json

import requests

from src.ab_analysis import collect_report
from src.ab_policy import decide
from src.ab_store import ABStore
from src.config import MODEL_NAME, REPORTS_DIR
from src.io_utils import write_json
from src.model_registry import ARCHIVED, PRODUCTION, STAGING, connect, live_versions, registry_lock, transition


def apply_decision(report, client, store):
    outcome, reasons = decide(report)
    a, b = report["version_a"], report["version_b"]
    result = {
        "experiment_id": report["experiment_id"], "decision": outcome, "reasons": reasons,
        "evaluated_versions": {"A": a, "B": b}, "policy": report["policy"],
    }
    with registry_lock(), store.transaction(write=True) as db:
        before = live_versions(client)
        result["registry_before"] = before
        if outcome == "promote":
            store.require_idle(db)
            if before.get(PRODUCTION) == b and client.get_model_version(MODEL_NAME, a).current_stage == ARCHIVED:
                store.write_percent(db, 0)
                result["applied"] = "already_promoted"
            elif before.get(PRODUCTION) == a and before.get(STAGING) == b:
                transition(client, b, PRODUCTION)
                if client.get_model_version(MODEL_NAME, a).current_stage != ARCHIVED:
                    raise RuntimeError("The previous Production model was not archived")
                store.write_percent(db, 0)
                result["applied"] = "promoted"
            else:
                result.update(decision="inconclusive", applied="retained", reasons=["registry_versions_changed"])
        else:
            result["applied"] = "retained"
        result["registry_after"] = live_versions(client)
    return result


def promote(name, api_url="http://127.0.0.1:8000"):
    store = ABStore()
    report, _ = collect_report(name, store)
    client = connect()
    result = apply_decision(report, client, store)
    output = REPORTS_DIR / "ab" / name / "decision.json"
    write_json(output, result)
    candidate = client.get_model_version(MODEL_NAME, report["version_b"])
    client.set_model_version_tag(MODEL_NAME, candidate.version, "ab_experiment", name)
    client.set_model_version_tag(MODEL_NAME, candidate.version, "ab_decision", result["decision"])
    client.log_dict(candidate.run_id, result, f"ab/{name}/decision.json")
    if result["applied"] in {"promoted", "already_promoted"}:
        response = requests.get(f"{api_url}/status", params={"refresh": 1}, timeout=30)
        response.raise_for_status()
        state = response.json()
        if state["versions"]["A"] != report["version_b"] or state["effective_traffic_percent"]["B"] != 0:
            raise RuntimeError("Flask has not observed the promoted Production version and traffic reset")
    print(json.dumps(result, ensure_ascii=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Apply the frozen policy to the logged A/B experiment")
    parser.add_argument("experiment_id")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    promote(args.experiment_id, args.api_url.rstrip("/"))
