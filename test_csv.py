from inputs import score_csv
from store import ROOT
import pandas as pd

data = pd.read_csv(ROOT / "sample.csv")


def check(df):
    return score_csv(df.to_csv(index=False).encode())


uid, cycle, out = check(data)
print(uid, cycle, out)
assert abs(out["remaining_cycles"] - 162.294443) < 0.001
from build import policy, DATA, joblib, expit

score = joblib.load(DATA / "risk.joblib").decision_function(
    data[policy["input_features"]].tail(1)
)[0]
expected = expit(
    score * policy["calibration_coefficient"] + policy["calibration_intercept"]
)
assert abs(out["risk_30"] - expected) < 1e-10
for bad in [
    data.drop(index=20),
    data.assign(unit_id=data.cycle),
    data.tail(10),
    data.assign(sensor_1=float("nan")),
    data.drop(columns="sensor_2"),
]:
    try:
        check(bad)
    except ValueError:
        continue
    raise AssertionError("Invalid input accepted")
print("CSV checks passed")
