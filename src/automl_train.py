import mlflow

from src.config import CV_FOLDS, RANDOM_STATE
from src.io_utils import code_tags, write_json
from src.model_registry import connect, log_pipeline
from src.schema import CATEGORICAL, FEATURES, NUMERIC, TARGET

AUTOML_EXPERIMENT = "Lab 5 / PyCaret"
ALGORITHMS = ["lr", "rf", "et", "dt"]


def train(frame, directory, batch_hash, layout):
    from pycaret.classification import ClassificationExperiment

    connect()
    directory.mkdir(parents=True, exist_ok=True)
    data = frame.loc[:, [*FEATURES, TARGET]]
    tags = {**code_tags(), "batch_sha256": batch_hash, "data_layout_sha256": layout}
    experiment = ClassificationExperiment()
    experiment.setup(
        data=data, target=TARGET, session_id=RANDOM_STATE, train_size=0.8, data_split_stratify=True,
        numeric_features=list(NUMERIC), categorical_features=list(CATEGORICAL),
        fold=CV_FOLDS, fold_strategy="stratifiedkfold", fold_shuffle=True, n_jobs=1, use_gpu=False,
        log_experiment=True, experiment_name=AUTOML_EXPERIMENT,
        experiment_custom_tags=tags, log_plots=False, log_profile=False, log_data=False,
        system_log=str(directory / "pycaret.log"), html=False, verbose=False,
    )
    best = experiment.compare_models(
        include=ALGORITHMS, sort="F1", n_select=1, errors="raise",
        experiment_custom_tags=tags, verbose=False,
    )
    table = experiment.pull()
    if len(table) != len(ALGORITHMS):
        raise RuntimeError(f"Expected {len(ALGORITHMS)} comparison results; found {len(table)}")
    table_path = directory / "pycaret_comparison.csv"
    table.to_csv(table_path, index_label="algorithm")
    print(table.to_string())
    finalized = experiment.finalize_model(best, experiment_custom_tags=tags)
    pipeline, filename = experiment.save_model(finalized, str(directory / "best_model"), verbose=False)
    result = {
        "batch_sha256": batch_hash, "data_layout_sha256": layout,
        "algorithm_id": str(table.index[0]), "algorithm": type(best).__name__,
        "cv_f1": float(table.iloc[0]["F1"]), "cv_folds": CV_FOLDS,
        "training_rows": len(data), "cv_pool_rows": len(experiment.get_config("X_train")),
        "model_file": str(filename),
    }
    # PyCaret keeps its setup run active even after saving the refitted pipeline.
    if mlflow.active_run() is not None:
        mlflow.end_run()
    # This separate run holds the deployable pipeline and external validation results.
    mlflow.set_experiment(AUTOML_EXPERIMENT)
    with mlflow.start_run(run_name="Candidate / refitted pipeline", tags=tags) as run:
        result["run_id"] = run.info.run_id
        mlflow.log_params({
            "algorithm": result["algorithm"], "folds": CV_FOLDS, "session_id": RANDOM_STATE,
            "selection_metric": "F1", **{f"estimator.{key}": val for key, val in best.get_params().items()},
        })
        mlflow.log_metric("cv_f1", result["cv_f1"])
        mlflow.log_artifact(str(table_path))
        log_pipeline(pipeline, data, pycaret=True)
    write_json(directory / "training.json", result)
    print(f"Selected {result['algorithm']}; CV F1={result['cv_f1']:.4f}; MLflow run={result['run_id']}")
    return result
