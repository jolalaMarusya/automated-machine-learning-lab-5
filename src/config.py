import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def setting(name, default, minimum, maximum):
    value = type(default)(os.getenv(name, str(default)))
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")
    return value


TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5005")
MODEL_NAME = os.getenv("MODEL_NAME", "credit_scoring_model")
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT / "models"))
LOGS_DIR = Path(os.getenv("LOGS_DIR", ROOT / "logs"))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", ROOT / "reports"))
RANDOM_STATE = setting("RANDOM_STATE", 42, 0, 2**32 - 1)
PSI_THRESHOLD = setting("PSI_THRESHOLD", 0.2, 0.0, 100.0)
PSI_BINS = setting("PSI_BINS", 5, 2, 25)
CV_FOLDS = setting("CV_FOLDS", 3, 2, 10)
VAL_MIN_F1 = setting("VAL_MIN_F1", 0.70, 0.0, 1.0)
VAL_MAX_F1_DROP = setting("VAL_MAX_F1_DROP", 0.08, 0.0, 1.0)
VAL_MIN_AUC = setting("VAL_MIN_AUC", 0.60, 0.0, 1.0)
AB_TRAFFIC_PERCENT = setting("AB_TRAFFIC_PERCENT", 0, 0, 100)
AB_TEST_PERCENT = setting("AB_TEST_PERCENT", 50, 1, 99)
AB_ALPHA = setting("AB_ALPHA", 0.05, 0.0001, 0.20)
AB_MIN_PER_GROUP = setting("AB_MIN_PER_GROUP", 40, 2, 200)
AB_MAX_BAD_RECALL_DROP = setting("AB_MAX_BAD_RECALL_DROP", 0.05, 0.0, 1.0)
AB_MAX_BAD_APPROVAL_SHARE_INCREASE = setting("AB_MAX_BAD_APPROVAL_SHARE_INCREASE", 0.05, 0.0, 1.0)
MODEL_CACHE_TTL_SEC = setting("MODEL_CACHE_TTL_SEC", 3.0, 0.0, 60.0)
