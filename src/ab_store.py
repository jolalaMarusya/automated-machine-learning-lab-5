import hashlib
import json
import re
import sqlite3
from contextlib import contextmanager
from uuid import NAMESPACE_URL, uuid5

from src.config import AB_TRAFFIC_PERCENT, LOGS_DIR
from src.io_utils import utc_now


class Conflict(ValueError):
    pass


def experiment_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", value):
        raise ValueError("experiment_id must use 1–64 letters, digits, hyphens or underscores")
    return value


def assign_group(user_id, b_percent):
    bucket = int.from_bytes(hashlib.sha256(user_id.encode()).digest()[:8], "big") % 100
    return "B" if bucket < b_percent else "A"


def holdout_identity(name, row_id):
    user = f"openml-31-v1-user-{row_id}"
    return user, str(uuid5(NAMESPACE_URL, f"lab5/{name}/{user}"))


class ABStore:
    def __init__(self, path=LOGS_DIR / "traffic.sqlite3", initial_percent=AB_TRAFFIC_PERCENT):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.transaction() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS traffic (
                    id INTEGER PRIMARY KEY CHECK(id = 1),
                    b_percent INTEGER NOT NULL CHECK(b_percent BETWEEN 0 AND 100)
                );
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    version_a TEXT NOT NULL,
                    version_b TEXT NOT NULL,
                    b_percent INTEGER NOT NULL CHECK(b_percent BETWEEN 1 AND 99),
                    data_sha256 TEXT NOT NULL UNIQUE,
                    expected_n INTEGER NOT NULL,
                    policy_json TEXT NOT NULL,
                    state TEXT NOT NULL CHECK(state IN ('running', 'complete', 'aborted')),
                    started_at TEXT NOT NULL,
                    finished_at TEXT
                );
                CREATE TABLE IF NOT EXISTS predictions (
                    request_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    ab_group TEXT NOT NULL CHECK(ab_group IN ('A', 'B')),
                    model_version TEXT NOT NULL,
                    features TEXT NOT NULL,
                    predicted INTEGER NOT NULL CHECK(predicted IN (0, 1)),
                    probability_good REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    experiment_id TEXT REFERENCES experiments(experiment_id),
                    true_label INTEGER CHECK(true_label IN (0, 1)),
                    UNIQUE(experiment_id, user_id)
                );
                CREATE TABLE IF NOT EXISTS http_requests (
                    id INTEGER PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    method TEXT NOT NULL,
                    path TEXT NOT NULL,
                    status INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    experiment_id TEXT
                );
            """)
            db.execute("INSERT OR IGNORE INTO traffic VALUES (1, ?)", (initial_percent,))

    @contextmanager
    def transaction(self, write=False):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            if write:
                db.execute("BEGIN IMMEDIATE")
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def require_idle(db):
        active = db.execute("SELECT experiment_id FROM experiments WHERE state='running'").fetchone()
        if active:
            raise Conflict(f"Traffic is frozen for experiment {active['experiment_id']}")

    @staticmethod
    def write_percent(db, percent):
        db.execute("UPDATE traffic SET b_percent=? WHERE id=1", (percent,))

    def set_percent(self, percent):
        with self.transaction(write=True) as db:
            self.require_idle(db)
            self.write_percent(db, percent)

    def traffic(self):
        with self.transaction() as db:
            percent = db.execute("SELECT b_percent FROM traffic WHERE id=1").fetchone()[0]
            active = db.execute("SELECT * FROM experiments WHERE state='running'").fetchone()
            return percent, dict(active) if active else None

    def experiment(self, name):
        with self.transaction() as db:
            row = db.execute("SELECT * FROM experiments WHERE experiment_id=?", (name,)).fetchone()
            return dict(row) if row else None

    def start_experiment(self, name, version_a, version_b, percent, data_sha, n, policy):
        if not version_a or not version_b or version_a == version_b:
            raise ValueError("An experiment requires distinct Production and Staging versions")
        with self.transaction(write=True) as db:
            self.require_idle(db)
            if db.execute("SELECT 1 FROM experiments WHERE data_sha256=?", (data_sha,)).fetchone():
                raise Conflict("An experiment for this holdout already exists; resume its original ID")
            configured = db.execute("SELECT b_percent FROM traffic WHERE id=1").fetchone()[0]
            if percent != configured:
                raise Conflict("Traffic changed before the experiment started")
            db.execute(
                """INSERT INTO experiments (
                    experiment_id, version_a, version_b, b_percent, data_sha256, expected_n,
                    policy_json, state, started_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'running', ?)""",
                (name, version_a, version_b, percent, data_sha, n, json.dumps(policy), utc_now()),
            )
        return self.experiment(name)

    def get_prediction(self, request_id):
        with self.transaction() as db:
            row = db.execute("SELECT * FROM predictions WHERE request_id=?", (request_id,)).fetchone()
            return dict(row) if row else None

    @staticmethod
    def check_replay(record, user_id, features, experiment):
        if (record["user_id"], record["features"], record["experiment_id"]) != (user_id, features, experiment):
            raise Conflict("request_id already belongs to a different prediction")

    def record_prediction(self, row):
        with self.transaction(write=True) as db:
            existing = db.execute("SELECT * FROM predictions WHERE request_id=?", (row["request_id"],)).fetchone()
            if existing:
                self.check_replay(existing, row["user_id"], row["features"], row["experiment_id"])
                return dict(existing)
            if row["experiment_id"]:
                experiment = db.execute(
                    "SELECT state FROM experiments WHERE experiment_id=?", (row["experiment_id"],)
                ).fetchone()
                if not experiment or experiment["state"] != "running":
                    raise Conflict("Experiment is closed or unknown")
            try:
                db.execute(
                    """INSERT INTO predictions (request_id, timestamp, user_id, ab_group, model_version,
                           features, predicted, probability_good, latency_ms, experiment_id)
                       VALUES (:request_id, :timestamp, :user_id, :ab_group, :model_version,
                           :features, :predicted, :probability_good, :latency_ms, :experiment_id)""", row,
                )
            except sqlite3.IntegrityError as error:
                raise Conflict("user_id already has a prediction in this experiment") from error
            return row

    def record_http(self, request_id, method, path, status, latency_ms, experiment):
        with self.transaction() as db:
            db.execute(
                """INSERT INTO http_requests
                   (request_id, timestamp, method, path, status, latency_ms, experiment_id)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (request_id, utc_now(), method, path, status, latency_ms, experiment),
            )

    def attach_truth(self, name, request_id, label):
        with self.transaction(write=True) as db:
            changed = db.execute(
                """UPDATE predictions SET true_label=? WHERE request_id=? AND experiment_id=?
                   AND (true_label IS NULL OR true_label=?)""", (label, request_id, name, label),
            )
            if changed.rowcount != 1:
                raise ValueError("Prediction missing or conflicting ground truth")

    def finish_experiment(self, name, abort=False):
        with self.transaction(write=True) as db:
            row = db.execute("SELECT * FROM experiments WHERE experiment_id=?", (name,)).fetchone()
            if not row or row["state"] not in ("running", "aborted" if abort else "complete"):
                raise ValueError("Experiment is unavailable for this action")
            if row["state"] != "running":
                return
            n, labelled = db.execute(
                "SELECT COUNT(*), COUNT(true_label) FROM predictions WHERE experiment_id=?", (name,)
            ).fetchone()
            if not abort and (n != labelled or n != row["expected_n"]):
                raise ValueError(f"Expected {row['expected_n']} labelled predictions; got {labelled}/{n}")
            db.execute("UPDATE experiments SET state=?, finished_at=? WHERE experiment_id=?",
                       ("aborted" if abort else "complete", utc_now(), name))
            self.write_percent(db, 0)

    def observations(self, name):
        with self.transaction() as db:
            rows = db.execute(
                "SELECT * FROM predictions WHERE experiment_id=? ORDER BY user_id", (name,)
            ).fetchall()
            errors = db.execute(
                "SELECT COUNT(*) FROM http_requests WHERE experiment_id=? AND status >= 400", (name,)
            ).fetchone()[0]
            return [dict(row) for row in rows], errors
