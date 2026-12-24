import json
import sqlite3
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
LOCKED = json.loads((ROOT / "assets/policy.json").read_text())["threshold"]


def query(sql, args=()):
    with sqlite3.connect((ROOT / "engines.db").as_uri() + "?mode=ro", uri=True) as db:
        return pd.read_sql_query(sql, db, params=args)


def metrics(data, threshold):
    alert = data.risk >= threshold
    event = data.remaining <= 30
    tp = int((alert & event).sum())
    fp = int((alert & ~event).sum())
    fn = int(event.sum()) - tp
    return dict(
        recall=tp / int(event.sum()),
        precision=tp / max(1, tp + fp),
        false_alerts=fp,
        missed=fn,
        cost=20 * fn + fp,
    )
