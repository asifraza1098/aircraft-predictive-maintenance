from html import escape
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
)
from store import ROOT, LOCKED, query, metrics

st.set_page_config(
    page_title="Aircraft Predictive Maintenance | Asif Raza",
    page_icon="✈",
    layout="wide",
)
st.html("""<style>
.block-container{padding-top:3.5rem;max-width:1500px}
h1{font-size:2.05rem!important;letter-spacing:-.035em}
.tile{background:white;border:1px solid #dbe6ec;border-radius:14px;padding:17px;min-height:120px;box-shadow:0 3px 9px #12345606}
.tile b{font-size:clamp(21px,2vw,32px);display:block;letter-spacing:-.04em}
.tile small{color:#50677b;font-size:13px}
.kicker{color:#00776e;letter-spacing:2px;font-weight:700;font-size:12px}
</style>""")
teal, navy, amber, blue = "#007E79", "#102C46", "#BF541B", "#416ABD"
pages = [
    "Fleet overview",
    "Engine monitoring",
    "Failure prediction",
    "Remaining useful life",
    "Model performance",
    "CSV predictions",
    "About the project",
]
with st.sidebar:
    st.header("Aircraft Predictive Maintenance")
    st.caption("NASA C-MAPSS   /   FD001")
    icons = [
        "dashboard",
        "monitor_heart",
        "warning",
        "schedule",
        "analytics",
        "upload_file",
        "info",
    ]

    def navigate(i):
        st.session_state.section = i

    idx = st.session_state.get("section", 0)
    for i, label in enumerate(pages):
        st.button(
            label,
            icon=f":material/{icons[i]}:",
            type="primary" if i == idx else "tertiary",
            width="stretch",
            on_click=navigate,
            args=(i,),
        )
    page = pages[idx]
    st.divider()
    st.write("**Asif Raza**")

    st.caption("Simulated turbofans only. Unsuitable for operational decisions.")

st.html(
    f'<div class="kicker">FD001 &nbsp; / &nbsp; 0{idx+1} &nbsp; • &nbsp; SIMULATION</div>'
)
st.title(page)
if not (ROOT / "engines.db").exists():
    st.info(
        "Run python train.py from the repository root to build the models and database, then restart Streamlit."
    )
    st.stop()
a = query("SELECT * FROM audit ORDER BY unit_id,cycle")
d = query("SELECT *,prediction-actual AS error FROM life ORDER BY unit_id")
event = a.remaining <= 30
m = metrics(a, LOCKED)
positives = int(event.sum())
hits = positives - m["missed"]
n = a.unit_id.nunique()
over = int((d.error > 0).sum())
mae = d.error.abs().mean()
reference = metrics(a, 0.5)
ranks = pd.read_csv(ROOT / "assets/validation.csv").sort_values(
    ["cost", "mae", "candidate"]
)
winner = ranks.family.iloc[0].replace("_", " ")
baseline = pd.read_csv(ROOT / "assets/baseline.csv").iloc[0]


def cards(*items):
    for col, (name, val, note) in zip(st.columns(len(items)), items):
        with col:
            st.html(
                f'<div class="tile"><small>{escape(name)}</small><b>{escape(str(val))}</b><small>{escape(note)}</small></div>'
            )


def chart(fig, title, x="", y="", height=335):
    fig.update_layout(
        template="plotly_white",
        height=height,
        title=dict(text=title, font_size=17),
        margin=dict(t=60, b=45, l=55, r=25),
        font_color=navy,
        colorway=[teal, amber, blue],
        xaxis_title=x,
        yaxis_title=y,
        legend=dict(orientation="h", y=-0.22),
        hoverlabel_bgcolor="white",
    )
    st.plotly_chart(fig, theme=None, config={"displaylogo": False}, width="stretch")


def trade():
    rows = []
    for t in [LOCKED, 0.05, 0.1, 0.25, 0.5]:
        r = metrics(a, t)
        rows.append([f"{t:.3%}", r["missed"], r["false_alerts"], r["cost"]])
    return pd.DataFrame(
        rows, columns=["Threshold", "Missed cycles", "False alerts", "Cost"]
    )


def gauge(p, t, status=False):
    f = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=p * 100,
            number={"suffix": "%", "valueformat": ".3f"},
            gauge=dict(
                axis=dict(range=[0, 100]),
                bar=dict(color=amber if p >= t else teal),
                threshold=dict(value=t * 100, line=dict(color=navy, width=4)),
                bgcolor="#EEF3F7",
            ),
        )
    )
    chart(f, "Probability of ≤30 cycles remaining", height=270)
    if not status:
        return
    st.write(
        ("**Alert**" if p >= t else "**Below threshold**") + f" · Threshold {t:.3%}"
    )


if idx == 0:
    st.write(
        f"Compare warnings on {n} historical engines and remaining life on {len(d)} separate test engines."
    )
    cards(
        ("Recall", f"{m['recall']:.2%}", f"{hits} of {positives} positive cycles"),
        ("Precision", f"{m['precision']:.2%}", f"{m['false_alerts']} false alerts"),
        (
            "Mean absolute error",
            f"{d.error.abs().mean():.2f}",
            f"Cycles · {winner}",
        ),
        ("Overestimates", int((d.error > 0).sum()), f"Of {len(d)} test engines"),
    )
    st.write(
        f"**Holdout cost** · {m['cost']:,} points with the classifier versus {int(baseline.cost):,} for alerts starting at cycle {int(baseline.cutoff)}. A miss costs 20 points and a false alert costs one."
    )
    left, right = st.columns(2)
    with left:
        r = trade()
        f = go.Figure()
        for key in r.columns[1:3]:
            f.add_bar(x=r.Threshold, y=r[key], name=key, text=r[key])
        chart(f, "Warning tradeoffs", "Alert threshold", "Cycles")
        st.write(
            f"Lowering the threshold from 50% to {LOCKED:.3%} caught {reference['missed']-m['missed']} more positive cycles and added {m['false_alerts']-reference['false_alerts']} false alerts."
        )
    with right:
        f = go.Figure(
            go.Histogram(
                x=d.error, xbins=dict(start=-70, end=70, size=10), marker_color=blue
            )
        )
        f.add_vline(x=0, line_dash="dot")
        chart(f, "Forecast errors", "Predicted minus actual life (cycles)", "Engines")
        st.write(
            "Positive errors mean the model overestimated remaining life. Open Remaining useful life to inspect individual engines."
        )
    st.info(
        f"The historical warning set contains {len(a):,} observations. Multiple alerts can refer to the same engine. IDs are local to each dataset."
    )

elif idx in (1, 2):
    st.caption(f"Historical holdout · {n} engines · {len(a):,} cycles")
    t = LOCKED
    if idx == 2:
        mode = st.radio(
            "Alert policy",
            ["Validation threshold", "50% reference", "Explore"],
            horizontal=True,
        )
        if mode == "Explore":
            t = st.slider("Threshold (%)", 0.0, 100.0, 10.0, 0.01) / 100
        elif mode.startswith("50"):
            t = 0.5
        m = metrics(a, t)
        cards(
            ("Recall", f"{m['recall']:.2%}", "Positive cycles detected"),
            (
                "Precision",
                f"{m['precision']:.2%}" if (a.risk >= t).any() else "N/A",
                "Alerts confirmed",
            ),
            ("Missed cycles", m["missed"], "20 points each"),
            ("False alerts", m["false_alerts"], "1 point each"),
        )
        st.write(
            f"**{m['cost']:,} points** at {t:.3%}. These hypothetical costs apply across all {n} engines. Changing the threshold here is exploratory."
        )
    unit = st.selectbox("Engine", a.unit_id.unique())
    h = a[a.unit_id == unit]
    end = int(h.cycle.max())
    if idx == 1:
        sensor = st.selectbox(
            "Sensor", ["sensor_11"] + [f"sensor_{i}" for i in range(1, 22) if i != 11]
        )
        y = h[sensor]
        cards(
            ("Observed cycles", end, "Full simulation"),
            ("Lowest reading", f"{y.min():.3f}", sensor),
            ("Highest reading", f"{y.max():.3f}", sensor),
        )
        f = go.Figure(go.Scatter(x=h.cycle, y=y, name="Reading", line_color=blue))
        f.add_scatter(
            x=h.cycle,
            y=y.rolling(10, min_periods=1).mean(),
            name="Trailing 10-cycle mean",
            line_color=navy,
        )
        span = max(float(y.max() - y.min()), 0.01)
        f.update_yaxes(range=[y.min() - 0.1 * span, y.max() + 0.1 * span])
        f.add_vrect(x0=end - 30, x1=end, fillcolor=amber, opacity=0.1, line_width=0)
        chart(
            f,
            sensor.replace("_", " ").title() + " history",
            "Operating cycle",
            "Reading",
        )
    else:
        cycle = st.slider("Inspect cycle", 1, end, end - 30)
        panel, detail = st.columns(2)
        with panel:
            gauge(float(h.loc[h.cycle == cycle, "risk"].iloc[0]), t)
        with detail:
            row = h.loc[h.cycle == cycle].iloc[0]
            with st.container(border=True):
                st.subheader(f"Engine {unit} · Cycle {cycle}")
                st.write(
                    f"Estimated risk **{row.risk:.3%}** · Alert threshold **{t:.3%}**"
                )
                if row.risk >= t:
                    st.warning("Alert triggered for this cycle.")
                else:
                    st.info("No alert at this threshold.")
                outcome = (
                    ("Correct warning" if row.risk >= t else "Missed warning")
                    if row.remaining <= 30
                    else ("False alert" if row.risk >= t else "Correct rejection")
                )
                st.write(
                    f"**{outcome}** · The simulation had {int(row.remaining)} cycles remaining."
                )
                st.caption(
                    "The outcome is known retrospectively. The model uses readings available at this cycle."
                )
        st.caption(
            "The gauge shows one cycle. The metrics above summarize the full historical set."
        )
    f = go.Figure(
        go.Scatter(x=h.cycle, y=h.risk, name="Risk", fill="tozeroy", line_color=teal)
    )
    f.add_hline(y=t, line_dash="dash", line_color=amber, annotation_text=f"{t:.3%}")
    f.add_vrect(x0=end - 30, x1=end, fillcolor=amber, opacity=0.12, line_width=0)
    if idx == 2:
        f.add_vline(x=cycle, line_dash="dot")
    f.update_yaxes(tickformat=".0%")
    chart(f, "Failure probability", "Operating cycle", "Probability")
    st.caption(
        "Shading marks the known event window, from 30 remaining cycles through failure. It is shown retrospectively."
    )
elif idx == 3:
    st.caption(f"Official NASA test · One final observation per engine · {winner}")
    cards(
        ("Mean absolute error", f"{mae:.2f}", "Cycles"),
        ("Median absolute error", f"{d.error.abs().median():.2f}", "Cycles"),
        ("Overestimates", over, f"Of {len(d)} engines"),
    )
    f = go.Figure()
    f.add_scatter(
        x=[0, 200],
        y=[0, 200],
        mode="lines",
        name="Perfect prediction",
        line=dict(color=navy, dash="dot"),
    )
    for label, s, color, symbol in [
        ("Overestimate", d[d.error > 0], amber, "triangle-up"),
        ("Underestimate", d[d.error < 0], teal, "circle"),
        ("Exact", d[d.error == 0], navy, "diamond"),
    ]:
        if len(s):
            f.add_scatter(
                x=s.actual,
                y=s.prediction,
                mode="markers",
                name=label,
                marker=dict(color=color, size=10, symbol=symbol),
                customdata=s[["unit_id", "error"]].values,
                hovertemplate="Engine %{customdata[0]}<br>Actual %{x}<br>Predicted %{y:.2f}<br>Error %{customdata[1]:+.2f}<extra></extra>",
            )
    chart(
        f,
        "Forecast accuracy",
        "Actual cycles remaining",
        "Predicted cycles remaining",
        455,
    )
    st.write(
        "Points above the dotted line overestimate remaining life. The table highlights the ten largest absolute errors."
    )
    view = d.loc[d.error.abs().sort_values(ascending=False).index].copy()
    view.columns = ["Engine", "Last cycle", "Predicted", "Actual", "Signed error"]
    st.dataframe(
        view.round(2)
        .style.apply(
            lambda row: [
                "background-color: #FFE8D4" if row.name in view.index[:10] else ""
            ]
            * 5,
            axis=1,
        )
        .format({"Predicted": "{:.2f}", "Signed error": "{:+.2f}"}),
        hide_index=True,
    )
    st.download_button("Download forecasts", view.to_csv(index=False), "forecasts.csv")

elif idx == 4:
    st.caption(
        "Histogram gradient boosting · Sigmoid calibration · Previously evaluated holdout"
    )
    cards(
        ("ROC AUC", f"{roc_auc_score(event,a.risk):.4f}", "Ranking"),
        (
            "Average precision",
            f"{average_precision_score(event,a.risk):.4f}",
            "Precision and recall",
        ),
        ("Threshold", f"{LOCKED:.3%}", "Selected on validation"),
    )
    l, r = st.columns(2)
    with l:
        x, y, _ = roc_curve(event, a.risk)
        f = go.Figure(go.Scatter(x=x, y=y, mode="lines"))
        f.add_shape(type="line", x0=0, x1=1, y0=0, y1=1, line_dash="dot")
        chart(f, "ROC curve", "False positive rate", "True positive rate")
    with r:
        p, rec, _ = precision_recall_curve(event, a.risk)
        f = go.Figure(go.Scatter(x=rec, y=p, mode="lines"))
        f.add_hline(y=event.mean(), line_dash="dot")
        chart(f, "Precision and recall", "Recall", "Precision")
    st.subheader("Confusion matrix at the validation threshold")
    from sklearn.metrics import confusion_matrix

    counts = confusion_matrix(event, a.risk >= LOCKED)
    names = [
        ["Correct rejection", "False alert"],
        ["Missed warning", "Correct warning"],
    ]
    annotations = [
        [f"{names[i][j]}<br><b>{counts[i,j]:,}</b>" for j in range(2)] for i in range(2)
    ]
    heat = go.Figure(
        go.Heatmap(
            z=counts / counts.sum(axis=1, keepdims=True),
            x=["No alert", "Alert"],
            y=["More than 30 cycles", "30 cycles or fewer"],
            text=annotations,
            texttemplate="%{text}",
            xgap=4,
            ygap=4,
            showscale=False,
            colorscale=[[0, "#EDF5F7"], [1, teal]],
            zmin=0,
            zmax=1,
            hovertemplate="%{text}<br>%{z:.2%} of row<extra></extra>",
        )
    )
    heat.update_yaxes(autorange="reversed", automargin=True)
    chart(heat, "Observed cycle counts", "Model decision")
    st.caption(
        "Darker cells account for a larger share of their row. Each row groups cycles by actual remaining life."
    )
    with st.expander("Warning models and holdout baseline"):
        st.caption("Validation results for fixed classifier configurations")
        st.dataframe(pd.read_csv(ROOT / "assets/classifiers.csv"), hide_index=True)
        st.caption(
            "Holdout results for the training-only cycle cutoff and validation-selected probability threshold"
        )
        st.dataframe(pd.read_csv(ROOT / "assets/baseline.csv"), hide_index=True)
    st.subheader("Remaining life benchmarks")
    with st.expander("Validation ranking · lowest cost first"):
        st.dataframe(ranks, hide_index=True)
    ref = pd.read_csv(ROOT / "assets/reference.csv")
    scores = {
        k.split("_Predicted")[0].replace("_", " "): (ref[k] - ref.True_RUL).abs().mean()
        for k in ref
        if "_Predicted" in k and not k.startswith("Selected")
    }
    chart(
        go.Figure(
            go.Bar(
                x=list(scores),
                y=list(scores.values()),
                text=[f"{v:.2f}" for v in scores.values()],
                marker_color=[teal if k == winner else blue for k in scores],
            )
        ),
        "Official test error",
        "Model",
        "MAE (cycles)",
    )
    st.write(
        f"{winner} was selected on validation cost. {min(scores,key=scores.get)} had the lowest official test MAE. Test results did not influence selection."
    )
elif idx == 5:
    st.write(
        "Estimate remaining life and 30-cycle risk for one simulated FD001 engine."
    )
    sample = (ROOT / "sample.csv").read_bytes()
    st.download_button("Download example CSV", sample, "sample.csv", "text/csv")
    st.caption(
        "Use the sample headers and units. Include one engine, three settings and 21 sensors in consecutive cycle order. Both models score the latest cycle. The life model uses up to 20 rows of history."
    )
    source = st.radio("Input", ["Example engine", "Upload CSV"], horizontal=True)
    blob = sample if source == "Example engine" else None
    if blob is None:
        file = st.file_uploader("CSV · 2 MB maximum", type=["csv"])
        if file is not None:
            blob = file.getvalue()
    if blob is not None:
        from inputs import score_csv

        try:
            uid, cycle, result = score_csv(blob)
        except (ValueError, OverflowError) as exc:
            st.error(str(exc))
        else:
            cards(
                ("Engine", uid, "Simulation"),
                ("Latest cycle", cycle, "Observed"),
                (
                    "Remaining life",
                    f"{result['remaining_cycles']:.2f}",
                    "Predicted cycles",
                ),
            )
            gauge(result["risk_30"], LOCKED, status=True)
            st.download_button(
                "Download prediction",
                pd.DataFrame([dict(unit_id=uid, cycle=cycle, **result)]).to_csv(
                    index=False
                ),
                "prediction.csv",
            )
    st.caption(
        "Files are processed in memory. Input validation cannot verify sensor units or whether an engine matches the training population."
    )

else:
    st.write(
        "**Asif Raza** · Data Science and Analytics Engineering · University of Maryland Eastern Shore"
    )
    st.subheader("When should an engine trigger a warning?")
    st.write(
        "NASA C-MAPSS FD001 simulates turbofan degradation. Each row records an operating cycle, three settings and 21 sensors. This project estimates the probability of failure within 30 cycles and forecasts how many cycles remain."
    )
    left, right = st.columns(2)
    with left:
        st.subheader("Failure warnings")
        st.write(
            "I trained a histogram gradient boosting classifier and calibrated it using scores from five groups of held-out training engines. The validation rule assigns 20 points to a missed positive cycle and one to a false alert."
        )
        st.write(
            f"On {n} previously evaluated engines, the selected threshold caught {hits} of {positives} positive cycles. It also triggered {m['false_alerts']} false alerts. Several alerts can describe the same engine."
        )
    with right:
        st.subheader("Remaining life")
        st.write(
            "I built 63 predictors using current readings and trailing windows of 5, 10 and 20 cycles. Validation penalized optimistic errors three times as heavily as pessimistic ones."
        )
        st.write(
            f"{winner} overestimated life for {over} of {len(d)} official test engines. Its average absolute error of {mae:.2f} cycles hides the direction of these errors."
        )
    st.subheader("How to explore")
    st.write(
        "Compare thresholds in Failure prediction, inspect an engine history, then run the example in CSV predictions. The historical and official test sets use separate engine IDs."
    )
    st.caption("Python · pandas · scikit-learn · SQLite · Plotly · Streamlit · FastAPI")
    st.info(
        "The results apply to a simulated benchmark. The threshold costs are illustrative. No real aircraft or maintenance decisions were evaluated."
    )
