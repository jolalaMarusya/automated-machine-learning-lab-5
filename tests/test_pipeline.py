import math
from types import SimpleNamespace

import numpy as np
import pytest
from mlflow import MlflowClient

import src.model_registry as registry
import src.prepare_data as data
from app import create_app
from src.ab_analysis import accuracy_test, group_metrics
from src.ab_policy import decide, default_policy
from src.ab_store import ABStore, assign_group
from src.drift_detection import compare, psi
from src.promotion import apply_decision
from src.schema import CATEGORICAL, NUMERIC


def test_openml_cache_splits_and_both_drift_paths(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        pytest.fail("The vendored credit-g snapshot should load without OpenML network access")

    monkeypatch.setattr("sklearn.datasets._openml.urlopen", offline)
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    monkeypatch.setattr(data, "SPLIT_DIR", tmp_path / "splits")
    manifest = data.prepare()
    assert manifest == data.prepare()
    assert [manifest["splits"][name]["rows"] for name in data.SPLITS] == [300, 100, 190, 100, 200, 110]
    frames = {name: data.read_split(name) for name in data.SPLITS}
    data.audit_splits(frames)
    assert not compare(frames["reference"], frames["current_normal"])["drift"]
    assert compare(frames["reference"], frames["current_drift"])["triggered"] == ["age"]


def test_psi_handles_empty_bins_and_values_outside_reference():
    assert psi([1, 2, 3], [1, 2, 3])["psi"] == 0
    report = psi([1, 2, 3, 4], [-100, 200], bins=5)
    assert math.isfinite(report["psi"]) and report["psi"] > 0
    assert sum(report["current_counts"]) == 2
    with pytest.raises(ValueError):
        psi([1, 2], [])


class DemoModel:
    def __init__(self, value):
        self.value = value
        self.classes_ = np.array([0, 1])

    def predict(self, frame):
        return [self.value] * len(frame)

    def predict_proba(self, frame):
        return [[.15, .85] if self.value else [.85, .15]] * len(frame)


class DemoCache:
    def __init__(self):
        self.stages = {"Production": "1"}
        self.models = {"1": DemoModel(1), "2": DemoModel(0), "3": DemoModel(1)}

    def live(self, refresh=False):
        return self.stages.copy()

    def get(self, version):
        return self.models[version]


def request_body(user="student", **extra):
    return {"user_id": user, "features": {**dict.fromkeys(NUMERIC, 30), **dict.fromkeys(CATEGORICAL, "sample")},
            **extra}


def test_flask_traffic_fallback_validation_and_replay(tmp_path):
    store = ABStore(tmp_path / "requests.db", initial_percent=0)
    cache = DemoCache()
    with create_app(store, cache).test_client() as client:
        assert client.get("/health").status_code == 200
        assert client.post("/traffic", json={"b_percent": 100}).json["effective_traffic_percent"]["B"] == 0
        assert client.post("/predict", json=request_body()).json["model_version"] == "1"
        cache.stages["Staging"] = "2"
        users = [f"demo-{index}" for index in range(7)]
        for percent in (0, 30, 50, 70, 100):
            assert client.post("/traffic", json={"b_percent": percent}).json["effective_traffic_percent"]["B"] == percent
            for user in users:
                prediction = client.post("/predict", json=request_body(user)).json
                assert prediction["group"] == assign_group(user, percent)
                assert prediction["model_version"] == ("2" if prediction["group"] == "B" else "1")
        payload = request_body(request_id="explicit")
        first = client.post("/predict", json=payload).json
        assert client.post("/predict", json=payload).json == first
        assert client.post("/predict", json=request_body("different", request_id="explicit")).status_code == 409
        payload["features"]["class"] = "good"
        assert client.post("/predict", json=payload).status_code == 400
        assert client.post("/traffic", json={"b_percent": True}).status_code == 400

    assert ABStore(store.path).traffic()[0] == 100
    with store.transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 37
        assert db.execute("SELECT COUNT(*) FROM http_requests WHERE status >= 400").fetchone()[0] == 3


def test_flask_pins_versions_and_freezes_traffic_during_active_experiment(tmp_path):
    store = ABStore(tmp_path / "requests.db", initial_percent=50)
    cache = DemoCache()
    store.start_experiment("explicit-test-only", "1", "2", 50, "synthetic-holdout", 1, default_policy())
    cache.stages = {"Production": "3"}
    with create_app(store, cache).test_client() as client:
        assert client.post("/traffic", json={"b_percent": 70}).status_code == 409
        user = next(f"demo-{i}" for i in range(100) if assign_group(f"demo-{i}", 50) == "B")
        response = client.post("/predict", json=request_body(user, experiment_id="explicit-test-only")).json
        assert (response["group"], response["model_version"], response["predicted_class"]) == ("B", "2", "bad")
        store.attach_truth("explicit-test-only", response["request_id"], 0)
        store.finish_experiment("explicit-test-only")
        assert client.post("/predict", json=request_body(user)).json["model_version"] == "3"
        assert store.observations("explicit-test-only")[0][0]["true_label"] == 0


def synthetic_group(tn, fp, fn, tp):
    rows = []
    for label, prediction, count in [(0, 0, tn), (0, 1, fp), (1, 0, fn), (1, 1, tp)]:
        rows.extend({"true_label": label, "predicted": prediction, "probability_good": .8 if prediction else .2,
                     "latency_ms": 1.5} for _ in range(count))
    return group_metrics(rows, 0.05)


def synthetic_report(a, b):
    return {
        "experiment_id": "synthetic-test-only",
        "state": "complete", "version_a": "1", "version_b": "2",
        "policy": default_policy(), "groups": {"A": a, "B": b}, "technical_errors": 0,
        "accuracy_test": accuracy_test(a, b),
    }


@pytest.fixture
def isolated_registry(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "MODELS_DIR", tmp_path / "models")
    uri = f"sqlite:///{tmp_path / 'registry.db'}"
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    client.create_registered_model(registry.MODEL_NAME)
    for version, stage in [(1, registry.PRODUCTION), (2, registry.STAGING)]:
        client.create_model_version(registry.MODEL_NAME, str(tmp_path / f"synthetic-{version}"))
        registry.transition(client, str(version), stage)
    return SimpleNamespace(client=client, store=ABStore(tmp_path / "api.db", initial_percent=30))


def test_synthetic_promotion_moves_staging_and_archives_production(isolated_registry):
    env = isolated_registry
    report = synthetic_report(synthetic_group(30, 20, 20, 30), synthetic_group(43, 7, 7, 43))
    assert decide(report) == ("promote", [])
    result = apply_decision(report, env.client, env.store)
    assert result["applied"] == "promoted"
    assert result["registry_after"] == {"Production": "2"}
    assert env.client.get_model_version(registry.MODEL_NAME, "1").current_stage == "Archived"
    assert env.store.traffic()[0] == 0
    assert apply_decision(report, env.client, env.store)["applied"] == "already_promoted"


def test_synthetic_rejection_retains_production_and_staging(isolated_registry):
    env = isolated_registry
    report = synthetic_report(synthetic_group(40, 10, 10, 40), synthetic_group(25, 25, 20, 30))
    result = apply_decision(report, env.client, env.store)
    assert result["decision"] == "retain"
    assert result["applied"] == "retained"
    assert result["registry_after"] == {"Production": "1", "Staging": "2"}


def test_synthetic_sparse_or_uncertain_accuracy():
    a, b = synthetic_group(4, 1, 1, 4), synthetic_group(5, 0, 1, 4)
    small = synthetic_report(a, b)
    assert small["accuracy_test"]["method"] == "fisher_exact"
    assert decide(small)[0] == "inconclusive"
    a, b = synthetic_group(35, 15, 15, 35), synthetic_group(36, 14, 15, 35)
    near_tie = synthetic_report(a, b)
    assert near_tie["accuracy_test"]["method"] == "chi_square"
    assert decide(near_tie)[0] == "inconclusive"
