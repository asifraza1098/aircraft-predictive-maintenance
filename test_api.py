from fastapi.testclient import TestClient
from api import app
from build import read_cycles
import json

client = TestClient(app)
rows = read_cycles("test").query("unit_id == 1").tail(20).to_numpy()
sample = [
    dict(cycle=int(r[1]), settings=r[2:5].tolist(), sensors=r[5:].tolist())
    for r in rows
]
response = client.post("/predict", json=sample)
print(response.text)
assert abs(response.json()["remaining_cycles"] - 162.294443) < 0.001
assert client.post("/predict", json=sample[1:]).status_code == 422
