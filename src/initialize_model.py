import json

import joblib
import mlflow
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import MODEL_NAME, MODELS_DIR, RANDOM_STATE, REPORTS_DIR
from src.io_utils import code_tags, read_json, write_json
from src.metrics import evaluate, scalar_metrics
from src.model_registry import PRODUCTION, connect, ensure_version, live_versions, log_pipeline, registry_lock, transition
from src.prepare_data import prepare, read_split
from src.schema import CATEGORICAL, FEATURES, NUMERIC, TARGET

BASELINE_EXPERIMENT = "Lab 5 / Production baseline"


def initialize():
    manifest = prepare()
    write_json(REPORTS_DIR / "dataset.json", manifest)
    client = connect()
    layout = manifest["layout_sha256"]
    with registry_lock():
        active = live_versions(client).get(PRODUCTION)
        if active:
            tags = client.get_model_version(MODEL_NAME, active).tags
            if tags.get("data_layout_sha256") != layout:
                raise RuntimeError("The existing Production model belongs to another data split")
            print(f"Production version {active} already exists")
            return active

        baseline_path = MODELS_DIR / "baseline_run.json"
        if baseline_path.exists():
            result = read_json(baseline_path)
            if result["data_layout_sha256"] != layout:
                raise RuntimeError("Baseline artifacts belong to another data split")
        else:
            reference, validation = read_split("reference"), read_split("validation")
            preprocessing = ColumnTransformer([
                ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), list(NUMERIC)),
                ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                              OneHotEncoder(handle_unknown="ignore")), list(CATEGORICAL)),
            ])
            classifier = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
            model = make_pipeline(preprocessing, classifier)
            model.fit(reference.loc[:, list(FEATURES)], reference[TARGET])
            result = {
                "data_layout_sha256": layout, "algorithm": "LogisticRegression",
                "training_rows": len(reference), "validation_rows": len(validation),
                "validation": evaluate(model, validation),
            }
            mlflow.set_experiment(BASELINE_EXPERIMENT)
            with mlflow.start_run(run_name="Logistic Regression / Reference", tags=code_tags()) as run:
                result["run_id"] = run.info.run_id
                mlflow.set_tag("data_layout_sha256", layout)
                mlflow.log_params(classifier.get_params())
                mlflow.log_metrics({f"validation_{k}": v for k, v in scalar_metrics(result["validation"]).items()})
                mlflow.log_dict(manifest, "dataset.json")
                mlflow.log_dict(result, "baseline_validation.json")
                log_pipeline(model, reference)
            joblib.dump(model, MODELS_DIR / "baseline.pkl")
            write_json(baseline_path, result)

        version = ensure_version(client, result["run_id"], {
            "role": "baseline", "data_layout_sha256": layout,
            "validation_f1": result["validation"]["f1"], "validation_auc": result["validation"]["roc_auc"],
        })
        result.update(version=version, stage=PRODUCTION)
        write_json(REPORTS_DIR / "baseline.json", result)
        transition(client, version, PRODUCTION)
        print(json.dumps(result, ensure_ascii=False))
        return version


if __name__ == "__main__":
    initialize()
