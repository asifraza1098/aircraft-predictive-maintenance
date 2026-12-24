"""Rebuild the demo from trusted local model exports and NASA FD001."""

import json
import sqlite3
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from features import engineer_features

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "assets"
DB = ROOT / "engines.db"
FEATURES = [
    "cycle",
    *(f"setting_{i}" for i in range(1, 4)),
    *(f"sensor_{i}" for i in range(1, 22)),
]
policy = (
    json.loads((DATA / "policy.json").read_text())
    if (DATA / "policy.json").exists()
    else {"input_features": FEATURES}
)
assert policy["input_features"] == FEATURES


def read_cycles(name):
    return pd.read_csv(
        DATA / f"{name}_FD001.txt",
        sep=r"\s+",
        names=["unit_id", *policy["input_features"]],
    )


@threadpool_limits.wrap(limits=2)
def build():
    raw = read_cycles("train")
    audit = raw[raw.unit_id.isin(policy["test_engine_ids"])].copy()
    audit["remaining"] = audit.groupby("unit_id").cycle.transform("max") - audit.cycle
    classifier = joblib.load(DATA / "risk.joblib")
    scores = classifier.decision_function(audit[policy["input_features"]])
    audit["risk"] = expit(
        scores * policy["calibration_coefficient"] + policy["calibration_intercept"]
    )
    alert = audit.risk >= policy["threshold"]
    event = audit.remaining <= 30
    counts = (
        int((alert & event).sum()),
        int((alert & ~event).sum()),
        int((~alert & event).sum()),
        int((~alert & ~event).sum()),
    )
    print("TP FP FN TN", counts)
    baseline = pd.read_csv(DATA / "baseline.csv").iloc[1]
    assert counts[1] == baseline.false_alerts and counts[2] == baseline.misses

    life = joblib.load(DATA / "life.joblib")
    cycles = engineer_features(read_cycles("test"))
    last = cycles.groupby("unit_id").tail(1).copy()
    last["prediction"] = life["pipeline"].predict(last[life["model_features"]]).clip(0)
    last["actual"] = np.loadtxt(DATA / "RUL_FD001.txt")
    ref = pd.read_csv(DATA / "reference.csv").set_index("unit_id").loc[last.unit_id]
    np.testing.assert_array_equal(last.actual, ref.True_RUL)
    np.testing.assert_allclose(last.prediction, ref.Selected_Predicted_RUL, atol=1e-7)
    print("MAE", (last.prediction - last.actual).abs().mean())
    with sqlite3.connect(DB) as db:
        audit.to_sql("audit", db, index=False, if_exists="replace")
        last[["unit_id", "cycle", "prediction", "actual"]].to_sql(
            "life", db, index=False, if_exists="replace"
        )


if __name__ == "__main__":
    build()
