import re
from importlib.metadata import version

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature

from src.config import MODEL_NAME, MODELS_DIR, TRACKING_URI
from src.io_utils import file_lock
from src.schema import FEATURES

PRODUCTION = "Production"
STAGING = "Staging"
ARCHIVED = "Archived"


def connect():
    if not re.fullmatch(r"[A-Za-z0-9._-]+", MODEL_NAME):
        raise ValueError("MODEL_NAME must consist of letters, digits, dot, underscore or hyphen")
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(TRACKING_URI)
    return MlflowClient(tracking_uri=TRACKING_URI, registry_uri=TRACKING_URI)


def registry_lock():
    return file_lock(MODELS_DIR / f".{MODEL_NAME}.registry.lock")


def live_versions(client):
    try:
        models = client.get_latest_versions(MODEL_NAME, stages=[PRODUCTION, STAGING])
    except MlflowException as error:
        if error.error_code == "RESOURCE_DOES_NOT_EXIST":
            return {}
        raise
    return {entry.current_stage: str(entry.version) for entry in models}


def load_version(version_number):
    return mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version_number}")


def log_pipeline(model, training_frame, pycaret=False):
    sample = training_frame.loc[:, list(FEATURES)].head(5)
    packages = ["mlflow", "scikit-learn", "numpy", "pandas", "scipy", "cloudpickle"]
    if pycaret:
        packages += ["pycaret", "imbalanced-learn", "category-encoders", "joblib", "lightgbm"]
    mlflow.sklearn.log_model(
        model, "model", input_example=sample,
        signature=infer_signature(sample, model.predict(sample)),
        pip_requirements=[f"{name}=={version(name)}" for name in packages],
    )


def ensure_version(client, run_id, tags):
    versions = client.search_model_versions(f"name = '{MODEL_NAME}'", max_results=1000)
    existing = next((entry for entry in versions if entry.run_id == run_id), None)
    if existing is None:
        existing = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME, await_registration_for=60)
    if existing.status != "READY":
        raise RuntimeError(f"Registry version {existing.version} is {existing.status}")
    for key, value in tags.items():
        client.set_model_version_tag(MODEL_NAME, existing.version, key, str(value))
    return str(existing.version)


def transition(client, version_number, target_stage):
    return client.transition_model_version_stage(
        name=MODEL_NAME, version=version_number, stage=target_stage, archive_existing_versions=True
    )
