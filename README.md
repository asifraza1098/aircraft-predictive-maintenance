# Aircraft Predictive Maintenance

**464 vs. 1,247 cost points** on 3,200 simulated cycles from 15 held-out engines. Compared with a rule that alerts from **cycle 117** onward, calibrated boosting missed six fewer positive cycles and produced 663 fewer false alerts. That reduced the hypothetical cost by **62.8%**.

![Fleet overview with warning thresholds, the cycle-only baseline and forecast errors](docs/fleet.png)

| Historical warning policy | Missed positive cycles | False alerts | Cost |
| --- | ---: | ---: | ---: |
| Alert from cycle 117 | 12 | 1,007 | 1,247 |
| Calibrated boosting at 1.883% | 6 | 344 | 464 |

A cycle is positive when the simulated engine has 30 cycles or fewer remaining. Each miss costs 20 points and each false alert costs one. The counts include repeat alerts on the same engine. These are illustrative costs on a previously evaluated holdout, with no claim of financial savings or real-world safety.

## Run from a fresh clone

Use Python 3.12 and run the following in the repository root on macOS or Linux. The training step downloads the NASA archive, checks its SHA-256 digest, extracts only FD001, fits the classifiers and all 12 regression candidates, then builds SQLite and the prediction examples. Allow several minutes for the forests.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```

If you already have the [original archive](https://zenodo.org/records/15346912/files/CMAPSSData.zip?download=1), substitute `python train.py --archive /path/to/CMAPSSData.zip`. The Git checkout includes the sample, engine split, policy, validation summaries and screenshot. It excludes raw trajectories, fitted models, individual test forecasts and the database. The separate local bundle includes those generated files and can skip training. Only load joblib files from a trusted source.

## Check the decisions

[Failure warnings notebook](notebooks/01_failure_warnings.ipynb) · [Life forecasting notebook](notebooks/02_remaining_life.ipynb) · [Training script](train.py)

The notebooks contain the comparison code. By default they audit the generated tables. Set `REFIT = True` and run all cells to repeat training in memory. To launch them, install JupyterLab in the same environment with `python -m pip install jupyterlab` and run `python -m jupyterlab`.

### Failure warnings

The [engine split](assets/split.csv) assigns 70 training engines to five fixed calibration folds. Validation and historical test engines have blank folds. All cycles of an engine stay together. The sigmoid calibrator uses out-of-fold decision scores. The historical booster remains the subject of the audit. In the [fixed classifier comparison](assets/classifiers.csv), random forest scored 351 validation points and calibrated boosting scored 358. The booster was not selected by this comparison.

The cycle rule minimizes training cost over integer cutoffs, breaking ties toward earlier alerts. The probability threshold minimizes validation cost across distinct scores with ties resolved by fewer misses, then lower threshold. See the [holdout comparison](assets/baseline.csv).

The earlier policy used 1.815%. The recorded folds give 1.883% and the same holdout counts at the selected operating point. The original fold assignments were unavailable. Tied engine lengths are a possible explanation for the calibration difference, which remains unconfirmed. Other thresholds can yield different counts. At 50% the rebuilt classifier missed 62 positive cycles and generated 43 false alerts.

### Remaining life

[Validation ranking](assets/validation.csv) covers four configurations each for ridge regression, random forest and histogram gradient boosting. Each uses the same 63 predictors. A cycle of overestimation costs three times as much as a cycle of underestimation. Mean cost across validation cycles determines the winner, followed by MAE and candidate name for ties. The training median is a separate baseline.

The official test uses one final observed cycle per engine on 100 different engines. Random forest won on validation with a mean cost of 48.417 points, ahead of the next configuration at 48.442. It averaged 18.07 cycles of absolute error. It overestimated remaining life for 70 engines. Gradient boosting had lower official MAE. The selection remained fixed before test scoring. Engine IDs are local to each dataset.

## Test the application

```bash
python test_rebuild.py
python test_demo.py
python test_api.py
python test_csv.py
```

The first test checks fold integrity, policy inputs, model choice, sample and baseline. The others check the seven dashboard pages, API and CSV handling. Use `python build.py` to refresh SQLite after training. Restart the application after rebuilding.

To test the API, run `python -m uvicorn api:app` and open [the local API documentation](http://127.0.0.1:8000/docs). In a second terminal in the project directory run

```bash
curl -H 'Content-Type: application/json' --data-binary @example.json http://127.0.0.1:8000/predict
```

The API expects the last 20 consecutive readings from one engine or the entire history for a younger engine. The dashboard accepts longer CSV histories and scores the latest cycle. Match the headers and units in [sample.csv](sample.csv). The sample should yield 162.29 predicted cycles. Numeric validation cannot verify measurement units.

## Optional container

The Docker build trains from source and requires internet access.

```bash
docker build -t engine-health .
docker run --rm -p 127.0.0.1:8501:8501 engine-health
```

## Data credit

NASA Ames Prognostics Center of Excellence, [PCoE Turbofan Engine Degradation Simulation, v2](https://zenodo.org/records/15346912), 2008. National Aeronautics and Space Administration. [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). This project extracts FD001, converts the first official test engine to a labeled CSV, adds partition and fold labels and produces derived predictions, metrics and charts. NASA does not endorse this project.

Asif Raza · University of Maryland Eastern Shore
