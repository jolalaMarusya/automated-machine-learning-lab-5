from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from src.config import DATA_DIR, RANDOM_STATE, ROOT
from src.io_utils import file_lock, read_json, sha256, write_bytes, write_json
from src.schema import CATEGORICAL, FEATURES, NUMERIC, ROW_ID, TARGET

SOURCE = "https://www.openml.org/d/31"
SEED_ARCHIVE = ROOT / "assets" / "credit-g-openml-cache.zip"
SPLIT_DIR = DATA_DIR / f"credit-g-v1-seed-{RANDOM_STATE}"
SPLITS = ("reference", "current_normal", "current_drift", "validation", "ab_test", "reserve")


def dataframe_bytes(frame):
    return frame.sort_values(ROW_ID).loc[:, [ROW_ID, *FEATURES, TARGET]].to_csv(
        index=False, lineterminator="\n"
    ).encode()


def fetch_credit():
    cache = DATA_DIR / "openml-cache"
    if SEED_ARCHIVE.exists():
        with ZipFile(SEED_ARCHIVE) as seed:
            for filename in seed.namelist():
                path = cache / "openml" / filename
                if not path.exists():
                    write_bytes(path, seed.read(filename))
    dataset = fetch_openml(
        "credit-g", version=1, as_frame=True, data_home=cache, parser="liac-arff", n_retries=1
    )
    frame = dataset.data.loc[:, list(FEATURES)].copy()
    frame[list(NUMERIC)] = frame[list(NUMERIC)].astype("int64")
    frame[list(CATEGORICAL)] = frame[list(CATEGORICAL)].astype(str)
    frame[TARGET] = dataset.target.map({"bad": 0, "good": 1}).astype("int64")
    frame.insert(0, ROW_ID, np.arange(len(frame), dtype=np.int64))
    if len(frame) != 1000 or frame.isna().any().any():
        raise ValueError("Unexpected credit-g snapshot")
    return frame


def audit_splits(frames):
    seen = set()
    seen_features = set()
    for name, frame in frames.items():
        ids = set(frame[ROW_ID])
        features = set(frame.loc[:, list(FEATURES)].itertuples(index=False, name=None))
        if (len(ids) != len(frame) or len(features) != len(frame)
                or seen & ids or seen_features & features):
            raise ValueError(f"Duplicate or overlapping records in {name}")
        seen |= ids
        seen_features |= features


def split_credit(frame):
    def split_at(data, n):
        return train_test_split(data, test_size=n, random_state=RANDOM_STATE, stratify=data[TARGET])

    development, ab_test = split_at(frame, 200)
    development, validation = split_at(development, 100)
    pool_and_normal, reference = split_at(development, 300)
    pool, normal = split_at(pool_and_normal, 100)
    weights = np.where(pool["age"] >= 31, 30.0, 1.0)
    drift = pool.sample(n=190, weights=weights, random_state=RANDOM_STATE, replace=False)
    reserve = pool.drop(drift.index)
    frames = dict(zip(SPLITS, (reference, normal, drift, validation, ab_test, reserve)))
    audit_splits(frames)
    return frames


def prepare():
    marker = SPLIT_DIR / "manifest.json"
    with file_lock(DATA_DIR / ".prepare.lock"):
        if marker.exists() and all((SPLIT_DIR / f"{name}.csv").exists() for name in SPLITS):
            return read_json(marker)
        frame = fetch_credit()
        frames = split_credit(frame)
        manifest = {
            "source": SOURCE, "rows": len(frame), "random_state": RANDOM_STATE,
            "positive_class": "good", "features": {"numeric": list(NUMERIC), "categorical": list(CATEGORICAL)},
            "source_sha256": sha256(dataframe_bytes(frame)), "splits": {},
        }
        for name, split in frames.items():
            body = dataframe_bytes(split)
            write_bytes(SPLIT_DIR / f"{name}.csv", body)
            manifest["splits"][name] = {
                "rows": len(split), "good": int(split[TARGET].sum()), "sha256": sha256(body),
                "age_mean": float(split["age"].mean()),
            }
        locked = ("reference", "validation", "ab_test")
        manifest["layout_sha256"] = sha256(
            "".join(manifest["splits"][name]["sha256"] for name in locked).encode()
        )
        write_json(marker, manifest)
        return manifest


def read_batch(path):
    frame = pd.read_csv(path, dtype={key: "int64" for key in (*NUMERIC, ROW_ID, TARGET)},
                        keep_default_na=False)
    if (
        set(frame.columns) != {ROW_ID, *FEATURES, TARGET}
        or frame.empty or frame[ROW_ID].duplicated().any()
        or not set(frame[TARGET]).issubset({0, 1})
    ):
        raise ValueError(f"Invalid dataset: {path}")
    if not all(
        frame[field].map(lambda value: isinstance(value, str) and bool(value.strip())).all()
        for field in CATEGORICAL
    ):
        raise ValueError(f"Invalid categorical data: {path}")
    return frame.sort_values(ROW_ID).reset_index(drop=True)


def read_split(name):
    if name not in SPLITS:
        raise ValueError(f"Unknown split: {name}")
    frame = read_batch(SPLIT_DIR / f"{name}.csv")
    if name in {"reference", "validation", "ab_test"}:
        manifest = read_json(SPLIT_DIR / "manifest.json")
        if sha256(dataframe_bytes(frame)) != manifest["splits"][name]["sha256"]:
            raise ValueError(f"Immutable split changed: {name}")
    return frame


if __name__ == "__main__":
    print(prepare())
