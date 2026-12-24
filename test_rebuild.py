"""Cross-check the policy, validation decisions, baseline and displayed scores."""

import hashlib
import numpy as np
import pandas as pd
from train import DATA, policy, partitions, joblib, read_cycles
from store import query, metrics
from scipy.special import expit

train, val, test = partitions()
assert (
    hashlib.sha256((DATA / "split.csv").read_bytes()).hexdigest()
    == policy["split_sha256"]
)
assert (
    set(train.fold) == set(range(5))
    and train.groupby("unit_id").fold.nunique().max() == 1
)
assert val.fold.isna().all() and test.fold.isna().all()
ranks = pd.read_csv(DATA / "validation.csv")
assert len(ranks) == 12 and ranks.groupby("family").size().eq(4).all()
assert ranks.sort_values(["cost", "mae", "candidate"]).iloc[0].family == "Random_Forest"
saved = joblib.load(DATA / "risk.joblib")
audit = query("SELECT * FROM audit ORDER BY unit_id,cycle")
scores = saved.decision_function(audit[policy["input_features"]])
np.testing.assert_allclose(
    audit.risk,
    expit(scores * policy["calibration_coefficient"] + policy["calibration_intercept"]),
)
base = pd.read_csv(DATA / "baseline.csv")
assert base.cutoff.iloc[0] == 117
assert base.cost.tolist() == [1247, 464]
assert metrics(audit, policy["threshold"])["cost"] == base.cost.iloc[1]
assert metrics(audit.assign(risk=audit.cycle), 117)["cost"] == 1247
ref = pd.read_csv(DATA / "reference.csv")
assert ref.shape[0] == 100
np.testing.assert_allclose(ref.Selected_Predicted_RUL, ref.Random_Forest_Predicted_RUL)
pd.testing.assert_frame_equal(
    pd.read_csv(DATA.parent / "sample.csv"), read_cycles("test").query("unit_id==1")
)
print("Policy, sample, baseline and model selection passed")
from features import engineer_features

checkpoint = joblib.load(DATA / "life.joblib")
winner = ranks.sort_values(["cost", "mae", "candidate"]).iloc[0]
assert checkpoint["model_name"] == winner.family
v = engineer_features(val)
err = (
    checkpoint["pipeline"].predict(v[checkpoint["model_features"]]).clip(0)
    - v.life.to_numpy()
)
np.testing.assert_allclose(
    [np.mean(3 * np.maximum(err, 0) + np.maximum(-err, 0)), np.mean(abs(err))],
    [winner.cost, winner.mae],
)
for name, expected in {
    "Median": 38.74,
    "Random_Forest": 18.071,
    "Ridge": 23.794,
    "Gradient_Boosting": 16.535,
}.items():
    actual = (ref[name + "_Predicted_RUL"] - ref.True_RUL).abs().mean()
    np.testing.assert_allclose(actual, expected, atol=0.001)
print("Validation score and four official benchmark MAEs passed")
