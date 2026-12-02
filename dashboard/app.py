"""CairoGo dashboard starter (V4, Streamlit).  Run from the team folder:   streamlit run dashboard/app.py
Reads the team's own files (results.json, holdout_predictions.csv, decisions.csv, segments.csv, dashboard/summary.json).
Replace every TODO with your team's real content. Allowed alternatives: Gradio (dashboard/app.py) or static HTML (dashboard/index.html).
Graded (0.30): the app starts (0.10), dashboard/summary.json matches decisions.csv (0.05), screenshot checklist (0.15)."""
import json, os
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rd = lambda f: os.path.join(ROOT, f)
res = json.load(open(rd("results.json"))) if os.path.exists(rd("results.json")) else {}
dec = pd.read_csv(rd("decisions.csv")) if os.path.exists(rd("decisions.csv")) else pd.DataFrame(columns=["trip_id", "action", "p_fail", "est_benefit"])
summ = json.load(open(rd("dashboard/summary.json"))) if os.path.exists(rd("dashboard/summary.json")) else {}

st.set_page_config(page_title="CairoGo Operations", layout="wide")
st.title("CairoGo Operations - risk and recommended actions")
st.warning("All money figures are ESTIMATES under the published decision assumptions (simulated, not observed profit).")

a, b, c, d = st.columns(4)
a.metric("Requests", summ.get("n_requests", len(dec)))
b.metric("Actions used / capacity", f"{summ.get('n_actions', 0)} / {summ.get('capacity', '?')}")
c.metric("Budget used (EGP)", f"{summ.get('total_cost', 0):,.0f} / {summ.get('budget', 0):,.0f}")
d.metric("Estimated benefit (EGP)", f"{summ.get('est_benefit_total', 0):,.0f}")

st.header("1. Failure-risk summary and model comparison")

# Risk summary using the team's holdout predictions
hp_path = rd("holdout_predictions.csv")

if os.path.exists(hp_path):
    hp = pd.read_csv(hp_path)

    if len(hp) and "p_fail" in hp.columns:
        hp["p_fail"] = pd.to_numeric(hp["p_fail"], errors="coerce")
        risks = hp["p_fail"].dropna()

        if len(risks):
            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Holdout requests", f"{len(hp):,}")
            c2.metric("Mean failure risk", f"{risks.mean():.1%}")
            c3.metric(
                "High risk (p >= 0.5)",
                f"{(risks >= 0.5).mean():.1%}"
            )
            c4.metric(
                "Top-15% risk cut-off",
                f"{risks.quantile(0.85):.3f}"
            )
        else:
            st.info("No valid probability predictions found.")
    else:
        st.info("holdout_predictions.csv is empty or missing p_fail.")
else:
    st.info("holdout_predictions.csv not found - run predict.py first.")

# Model comparison on the time-based validation split
v = res.get("validation", {})

rows = [
    {
        "model": k,
        "AUC": round(m.get("auc", float("nan")), 4),
        "recall@15%": round(m.get("recall_at_15", float("nan")), 4),
        "Brier (lower better)": round(m["brier"], 4) if "brier" in m else "n/a",
        "note": "Final model" if k == "hgb" else "",
    }
    for k, m in v.items()
    if isinstance(m, dict) and "auc" in m
]

if rows:
    st.dataframe(pd.DataFrame(rows), hide_index=True)
else:
    st.info("Validation model comparison is not available.")

st.caption(
    "Validation uses the last 20% of trips in time order "
    "(5,393 requests, 1,044 failures). "
    "Recall@15% measures the share of failures caught among "
    "the riskiest 15% of requests. Brier = prediction error; lower is better."
)


st.header("2. Requests to act on first")
st.dataframe(dec[dec.action != "NO_ACTION"].sort_values("est_benefit", ascending=False).head(15))

st.header("3. Recommended actions and budget")
st.bar_chart(dec.action.value_counts())
eb = (res.get("decision", {}).get("public_holdout", {}) or {}).get("est_benefit", {})
st.dataframe(pd.DataFrame([eb]).T.rename(columns={0: "estimated benefit (EGP)"})) if eb else st.info("TODO: baselines vs your policy")

st.header("4. Customer segments")
st.info("TODO: show your segments (size, profile) and whether they helped the decisions")

st.header("5. Recommendation")
st.success("TODO: one operational recommendation a manager could act on")
