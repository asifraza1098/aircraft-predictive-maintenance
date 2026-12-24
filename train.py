"""Download FD001, fit both models and rebuild the local application."""

import os

for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
import hashlib, io, json, zipfile, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import ParameterGrid, PredefinedSplit, cross_val_predict
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor,
    HistGradientBoostingClassifier,
)
from features import engineer_features, rolling_sensors, windows
from build import DATA, ROOT, read_cycles, policy

URL = "https://zenodo.org/records/15346912/files/CMAPSSData.zip?download=1"
SHA = "74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f"


def download(archive=None):
    if archive:
        blob = Path(archive).read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=120) as response:
            blob = response.read()
    if hashlib.sha256(blob).hexdigest() != SHA:
        raise ValueError("Unexpected NASA archive checksum")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for stem in ["train", "test", "RUL"]:
            name = stem + "_FD001.txt"
            (DATA / name).write_bytes(z.read(name))
    sample = read_cycles("test").query("unit_id==1")
    sample.to_csv(ROOT / "sample.csv", index=False)
    rows = [
        dict(cycle=int(r[1]), settings=r[2:5].tolist(), sensors=r[5:].tolist())
        for r in sample.tail(20).values
    ]
    (ROOT / "example.json").write_text(json.dumps(rows, indent=2))


def partitions():
    split = pd.read_csv(DATA / "split.csv")
    raw = read_cycles("train")
    df = raw.merge(split, on="unit_id", how="left", validate="many_to_one")
    df["life"] = df.groupby("unit_id").cycle.transform("max") - df.cycle
    train, val, test = [
        df[df.partition == k].copy() for k in ("train", "validation", "test")
    ]
    assert len(df) == len(train) + len(val) + len(test)
    assert train.fold.notna().all() and set(train.fold) == set(range(5))
    assert val.fold.isna().all() and test.fold.isna().all()
    assert [g.unit_id.nunique() for g in (train, val, test)] == [70, 15, 15]
    return train, val, test


def compare_life(train, val):
    exclude = {
        "setting_3",
        "sensor_1",
        "sensor_5",
        "sensor_10",
        "sensor_16",
        "sensor_18",
        "sensor_19",
    }
    cols = [c for c in policy["input_features"] if c not in exclude] + [
        f"{s}_{stat}_{w}"
        for s in rolling_sensors
        for w in windows
        for stat in ["mean", "std", "slope"]
    ]
    x = engineer_features(train)
    v = engineer_features(val)
    specs = [
        (
            "Random_Forest",
            RandomForestRegressor(n_estimators=200, random_state=655, n_jobs=4),
            dict(max_depth=[12, None], min_samples_leaf=[3, 10]),
        ),
        ("Ridge", Ridge(), dict(alpha=[0.1, 1.0, 10.0, 100.0])),
        (
            "Gradient_Boosting",
            HistGradientBoostingRegressor(
                learning_rate=0.05, max_iter=250, early_stopping=False, random_state=655
            ),
            dict(max_leaf_nodes=[15, 31], l2_regularization=[1.0, 10.0]),
        ),
    ]
    from sklearn.base import clone

    best = {}
    records = []
    for name, est, grid in specs:
        for i, params in enumerate(ParameterGrid(grid), 1):
            steps = [("imputer", SimpleImputer(strategy="median"))]
            if name == "Ridge":
                steps.append(("scale", StandardScaler()))
            steps.append(("model", clone(est).set_params(**params)))
            model = Pipeline(steps).fit(x[cols], x.life)
            error = model.predict(v[cols]).clip(0) - v.life.to_numpy()
            key = (
                np.mean(3 * np.maximum(error, 0) + np.maximum(-error, 0)),
                np.abs(error).mean(),
                f"{name}_{i}",
            )
            records.append(
                dict(
                    family=name,
                    candidate=key[2],
                    parameters=json.dumps(params),
                    cost=key[0],
                    mae=key[1],
                )
            )
            print(key, flush=True)
            if name not in best or key < best[name][0]:
                best[name] = (key, model)
    chosen = min(best, key=lambda name: best[name][0])
    ranks = pd.DataFrame(records).sort_values(["cost", "mae", "candidate"])
    return ranks, best, chosen, cols


def evaluate_life(train, best, chosen, cols):
    last = engineer_features(read_cycles("test")).groupby("unit_id").tail(1)
    ref = pd.DataFrame(
        dict(
            unit_id=last.unit_id,
            True_RUL=np.loadtxt(DATA / "RUL_FD001.txt"),
            Median_Predicted_RUL=train.life.median(),
        )
    )
    for name, (_, model) in best.items():
        ref[name + "_Predicted_RUL"] = model.predict(last[cols]).clip(0)
    ref["Selected_Predicted_RUL"] = ref[chosen + "_Predicted_RUL"]
    return ref


def fit_life(train, val):
    ranks, best, chosen, cols = compare_life(train, val)
    ranks.to_csv(DATA / "validation.csv", index=False)
    ref = evaluate_life(train, best, chosen, cols)
    ref.to_csv(DATA / "reference.csv", index=False)
    joblib.dump(
        dict(pipeline=best[chosen][1], model_features=cols, model_name=chosen),
        DATA / "life.joblib",
        compress=3,
    )


def policy_search(y, p):
    y = np.asarray(y, dtype=bool)

    def key(t):
        fn = int((y & (p < t)).sum())
        fp = int((~y & (p >= t)).sum())
        return 20 * fn + fp, fn, float(t)

    return min(key(t) for t in np.unique(np.r_[0.0, 0.5, p, np.nextafter(1.0, 2.0)]))


def compare_risk(train, val, test):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import average_precision_score, brier_score_loss

    fields = policy["input_features"]
    X = train[fields]
    y = train.life.le(30).astype(int)
    validation = val.life.le(30)
    models = {
        "Logistic": LogisticRegression(max_iter=10000, random_state=655),
        "Random forest": RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=655,
            n_jobs=2,
        ),
        "Boosting": HistGradientBoostingClassifier(
            class_weight="balanced",
            early_stopping=False,
            learning_rate=0.05,
            max_depth=5,
            max_leaf_nodes=15,
            random_state=655,
        ),
    }
    comparisons = []

    def record(label, scores):
        cost, missed, t = policy_search(validation, scores)
        comparisons.append(
            dict(
                model=label,
                AP=average_precision_score(validation, scores),
                Brier=brier_score_loss(validation, scores),
                threshold=t,
                cost=cost,
                missed=missed,
            )
        )
        return t

    for label, estimator in models.items():
        steps = [
            ("imputer", SimpleImputer(strategy="median")),
            ("variance_filter", VarianceThreshold()),
        ]
        if label == "Logistic":
            steps.append(("scale", StandardScaler()))
        model = Pipeline(steps + [("model", estimator)]).fit(X, y)
        record(label, model.predict_proba(val[fields])[:, 1])
        if label == "Boosting":
            booster = model
    split = PredefinedSplit(train.fold.astype(int).to_numpy())
    oof = cross_val_predict(booster, X, y, cv=split, method="decision_function")
    cal = LogisticRegression(max_iter=10000, random_state=655).fit(oof[:, None], y)

    def probability(df):
        return cal.predict_proba(booster.decision_function(df[fields])[:, None])[:, 1]

    threshold = record("Calibrated boosting", probability(val))

    def counts(df, alert):
        positive = df.life <= 30
        fn = int((positive & ~alert).sum())
        fp = int((~positive & alert).sum())
        return dict(misses=fn, false_alerts=fp, cost=20 * fn + fp)

    cutoff = min(
        range(1, int(train.cycle.max()) + 2),
        key=lambda c: counts(train, train.cycle >= c)["cost"],
    )
    result = pd.DataFrame(
        [
            dict(rule="Cycle", cutoff=cutoff, **counts(test, test.cycle >= cutoff)),
            dict(
                rule="Calibrated boosting",
                cutoff=threshold,
                **counts(test, probability(test) >= threshold),
            ),
        ]
    )
    return booster, cal, threshold, pd.DataFrame(comparisons), result


def fit_risk(train, val, test):
    model, cal, t, comparison, baseline = compare_risk(train, val, test)
    comparison.to_csv(DATA / "classifiers.csv", index=False)
    baseline.to_csv(DATA / "baseline.csv", index=False)
    print(comparison, baseline, sep="\n")
    joblib.dump(model, DATA / "risk.joblib")

    def digest(name):
        return hashlib.sha256((DATA / name).read_bytes()).hexdigest()

    new = dict(
        input_features=policy["input_features"],
        test_engine_ids=sorted(test.unit_id.unique().tolist()),
        calibration_coefficient=float(cal.coef_[0, 0]),
        calibration_intercept=float(cal.intercept_[0]),
        threshold=t,
        calibration="Sigmoid on out-of-fold scores using assets/split.csv fold",
        cost_fn=20,
        cost_fp=1,
        seed=655,
        split_sha256=digest("split.csv"),
        data_sha256=digest("train_FD001.txt"),
        holdout_status="Previously evaluated historical engines",
    )
    policy.clear()
    policy.update(new)
    (DATA / "policy.json").write_text(json.dumps(new, indent=2) + "\n")


if __name__ == "__main__":
    import argparse
    from build import build

    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", help="Local copy of the original CMAPSSData.zip")
    args = parser.parse_args()
    download(args.archive)
    train, val, test = partitions()
    fit_risk(train, val, test)
    fit_life(train, val)
    build()
