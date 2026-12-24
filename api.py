from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, FiniteFloat
from build import DATA, policy, joblib, pd, expit, engineer_features

app = FastAPI(title="FD001 simulation")
classifier = joblib.load(DATA / "risk.joblib")
regressor = joblib.load(DATA / "life.joblib")
regressor["pipeline"].steps[-1][1].n_jobs = 1


class Cycle(BaseModel):
    cycle: int = Field(gt=0, strict=True)
    settings: list[FiniteFloat] = Field(min_length=3, max_length=3)
    sensors: list[FiniteFloat] = Field(min_length=21, max_length=21)


@app.post("/predict")
def predict(history: list[Cycle]):
    """One engine, last 20 consecutive cycles or full history if shorter."""
    if (
        not history
        or len(history) > 20
        or len(history) != min(20, history[-1].cycle)
        or any(b.cycle != a.cycle + 1 for a, b in zip(history, history[1:]))
    ):
        raise HTTPException(
            422,
            "Provide the last 20 consecutive cycles or all cycles from 1 if shorter.",
        )
    df = pd.DataFrame(
        [[1, r.cycle, *r.settings, *r.sensors] for r in history],
        columns=["unit_id", *policy["input_features"]],
    )
    score = classifier.decision_function(df[policy["input_features"]].tail(1))[0]
    risk = expit(
        score * policy["calibration_coefficient"] + policy["calibration_intercept"]
    )
    x = engineer_features(df)[regressor["model_features"]].tail(1)
    return {
        "risk_30": float(risk),
        "alert": bool(risk >= policy["threshold"]),
        "remaining_cycles": max(0.0, float(regressor["pipeline"].predict(x)[0])),
    }
