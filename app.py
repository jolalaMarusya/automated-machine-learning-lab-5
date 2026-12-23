import json
from threading import RLock
from time import monotonic, perf_counter
from uuid import uuid4

import pandas as pd
from flask import Flask, g, jsonify, request
from werkzeug.exceptions import HTTPException

from src.ab_store import ABStore, Conflict, assign_group, experiment_id
from src.config import MODEL_CACHE_TTL_SEC, MODEL_NAME
from src.io_utils import utc_now
from src.metrics import predict_probabilities
from src.model_registry import PRODUCTION, STAGING, connect, live_versions, load_version
from src.schema import FEATURES, LABELS, validate_features


class ModelCache:
    def __init__(self):
        self.client = connect()
        self.lock = RLock()
        self.stages = {}
        self.expires = 0.0
        self.models = {}

    def live(self, refresh=False):
        with self.lock:
            if refresh or monotonic() >= self.expires:
                self.stages = live_versions(self.client)
                self.expires = monotonic() + MODEL_CACHE_TTL_SEC
            return self.stages.copy()

    def get(self, version):
        with self.lock:
            if version in self.models:
                model = self.models.pop(version)
            else:
                model = load_version(version)
            self.models[version] = model
            if len(self.models) > 4:
                self.models.pop(next(iter(self.models)))
            return model


def create_app(store=None, cache=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
    store = store if store is not None else ABStore()
    cache = cache if cache is not None else ModelCache()

    def latency():
        return (perf_counter() - g.started) * 1000

    @app.before_request
    def initialize_request():
        g.started = perf_counter()
        g.request_id = str(uuid4())
        g.experiment_id = None

    @app.after_request
    def log_request(response):
        response.headers["X-Request-ID"] = g.request_id
        store.record_http(g.request_id, request.method, request.path, response.status_code, latency(), g.experiment_id)
        return response

    def error_response(message, code):
        return jsonify(error=message, request_id=g.request_id), code

    @app.errorhandler(ValueError)
    def invalid_input(error):
        return error_response(str(error), 409 if isinstance(error, Conflict) else 400)

    @app.errorhandler(HTTPException)
    def http_error(error):
        return error_response(error.description, error.code)

    def parse_json():
        body = request.get_json()
        if not isinstance(body, dict):
            raise ValueError("JSON body must be an object")
        return body

    def id_string(value, key):
        if not isinstance(value, str) or not value.strip() or len(value) > 128:
            raise ValueError(f"{key} must be a non-empty string of at most 128 characters")
        if any(ord(char) < 32 or ord(char) == 127 for char in value):
            raise ValueError(f"{key} must contain printable characters")
        return value

    def registry_status():
        stages = cache.live(refresh=request.args.get("refresh") == "1")
        a, b = stages.get(PRODUCTION), stages.get(STAGING)
        for version in (a, b):
            if version is not None:
                cache.get(version)
        configured, active = store.traffic()
        effective = configured if b else 0
        return {
            "model_name": MODEL_NAME,
            "versions": {"A": a, "B": b},
            "configured_traffic_percent": {"A": 100 - configured, "B": configured},
            "effective_traffic_percent": {"A": 100 - effective, "B": effective},
            "active_experiment": {
                key: active[key] for key in ("experiment_id", "version_a", "version_b", "b_percent")
            } if active else None,
        }

    @app.get("/health")
    def health():
        try:
            version = cache.live().get(PRODUCTION)
            if version is None:
                return error_response("Production model is unavailable", 503)
            cache.get(version)
        except Exception:
            app.logger.exception("Production readiness check failed")
            return error_response("Production model is unavailable", 503)
        return jsonify(status="ok", production_version=version)

    @app.get("/status")
    def status():
        try:
            return jsonify(registry_status())
        except Exception:
            app.logger.exception("Could not load registry status")
            return error_response("Registry status is unavailable", 503)

    @app.post("/traffic")
    def traffic():
        body = parse_json()
        percent = body.get("b_percent")
        if body.keys() != {"b_percent"} or type(percent) is not int or not 0 <= percent <= 100:
            raise ValueError("Send one integer b_percent from 0 to 100")
        store.set_percent(percent)
        return status()

    def prediction_response(row):
        return jsonify(
            request_id=row["request_id"], group=row["ab_group"], model_version=row["model_version"],
            predicted_class=LABELS[row["predicted"]], probability_good=row["probability_good"],
            experiment_id=row["experiment_id"],
        )

    @app.post("/predict")
    def predict():
        body = parse_json()
        if body.keys() - {"user_id", "request_id", "features", "experiment_id"}:
            raise ValueError("Unknown request fields")
        if body.get("request_id") is not None:
            request_id = id_string(body["request_id"], "request_id")
            if not request_id.isascii():
                raise ValueError("request_id must be ASCII")
            g.request_id = request_id
        if body.get("experiment_id") is not None:
            g.experiment_id = experiment_id(body["experiment_id"])
        user_id = id_string(body.get("user_id"), "user_id")
        features = validate_features(body.get("features"))
        serialized = json.dumps(features, ensure_ascii=False, sort_keys=True)
        existing = store.get_prediction(g.request_id)
        if existing:
            store.check_replay(existing, user_id, serialized, g.experiment_id)
            return prediction_response(existing)

        if g.experiment_id:
            frozen = store.experiment(g.experiment_id)
            if not frozen or frozen["state"] != "running":
                raise Conflict("Experiment is closed or unknown")
            a, b, percent = frozen["version_a"], frozen["version_b"], frozen["b_percent"]
        else:
            try:
                stages = cache.live()
            except Exception:
                app.logger.exception("Could not resolve registry stages")
                return error_response("Registry status is unavailable", 503)
            a, b = stages.get(PRODUCTION), stages.get(STAGING)
            percent, _ = store.traffic()
        group = assign_group(user_id, percent if b is not None else 0)
        version = b if group == "B" else a
        if version is None:
            return error_response("Production model is unavailable", 503)
        try:
            model = cache.get(version)
            frame = pd.DataFrame([features], columns=FEATURES)
            predicted = int(model.predict(frame)[0])
            probability = float(predict_probabilities(model, frame)[0])
        except Exception:
            app.logger.exception("Prediction failed")
            return error_response("Model inference failed", 503)
        row = store.record_prediction({
            "request_id": g.request_id, "timestamp": utc_now(), "user_id": user_id, "ab_group": group,
            "model_version": version, "features": serialized, "predicted": predicted,
            "probability_good": probability, "latency_ms": latency(), "experiment_id": g.experiment_id,
        })
        return prediction_response(row)

    return app
