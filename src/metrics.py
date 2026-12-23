import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from src.schema import FEATURES, TARGET


def predict_probabilities(model, features):
    positive_index = list(model.classes_).index(1)
    probabilities = np.asarray(model.predict_proba(features))[:, positive_index]
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Invalid probabilities from model")
    return probabilities


def scores(y, predicted, probabilities):
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probabilities)) if len(np.unique(y)) == 2 else None,
        "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
    }


def evaluate(model, frame):
    features = frame.loc[:, list(FEATURES)]
    return scores(frame[TARGET], model.predict(features), predict_probabilities(model, features))


def scalar_metrics(report):
    return {name: value for name, value in report.items() if isinstance(value, (int, float))}
