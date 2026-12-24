from io import BytesIO
import numpy as np
import pandas as pd
from build import policy


def score_csv(blob):
    if len(blob) > 2_000_000:
        raise ValueError("File exceeds 2 MB.")
    fields = ["unit_id", *policy["input_features"]]
    df = pd.read_csv(BytesIO(blob), nrows=10001)
    if set(df.columns) != set(fields) or not isinstance(df.index, pd.RangeIndex):
        raise ValueError("Use the exact headers in the sample CSV.")
    if not 1 <= len(df) <= 10000:
        raise ValueError("Supply 1 to 10,000 rows.")
    df = df[fields].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(df.values).all() or (df.abs() > 1e9).any().any():
        raise ValueError(
            "Every field needs a finite numeric reading within ±1 billion."
        )
    if (
        df.unit_id.nunique() != 1
        or (df[fields[:2]] % 1 != 0).any().any()
        or (df[fields[:2]] < 1).any().any()
    ):
        raise ValueError("Use one engine and positive integer IDs and cycles.")
    if not df.cycle.diff().dropna().eq(1).all() or len(df) < min(20, df.cycle.iloc[-1]):
        raise ValueError(
            "Use consecutive cycles in order. Include at least 20 rows or start at cycle 1."
        )
    from api import Cycle, predict

    rows = [
        Cycle(cycle=int(r[1]), settings=r[2:5].tolist(), sensors=r[5:].tolist())
        for r in df.tail(20).values
    ]
    return int(df.unit_id.iloc[0]), rows[-1].cycle, predict(rows)
