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
if eb:
    st.dataframe(pd.DataFrame([eb]).T.rename(columns={0: "estimated benefit (EGP)"}))
else:
    st.info("TODO: baselines vs your policy")
st.header("4. Customer segments")
seg = pd.read_csv(rd("segments.csv")) if os.path.exists(rd("segments.csv")) else pd.DataFrame(columns=["customer_id", "cluster"])
interp = res.get("segment_interpretations", {})
seg_info = res.get("segmentation", {})

if len(seg):
    sizes = seg.groupby("cluster").agg(customers=("customer_id", "size")).reset_index()
    sizes["share"] = (sizes["customers"] / sizes["customers"].sum()).map("{:.1%}".format)
    sizes["profile"] = sizes["cluster"].astype(str).map(interp)
    st.dataframe(sizes, hide_index=True)
    st.caption(
        f"K-means, k={seg_info.get('k', '?')}, silhouette={seg_info.get('silhouette', float('nan')):.3f}, "
        f"stability (mean ARI)={seg_info.get('stability_ari', float('nan')):.4f}; "
        f"every cluster holds 2%-80% of the {len(seg):,} customers."
    )
else:
    st.info("segments.csv not found - run the Task 4 notebook cells first.")

# "Did they help the decisions?" - only shown once the Check C experiment has really run
sa = res.get("decision", {}).get("segments_analysis", {}) or {}
if sa.get("validation"):
    st.write(f"**Segments test:** the policy **{sa.get('claim')}** "
             f"(difference {sa.get('difference'):+.4f} ± {sa.get('difference_std'):.4f} estimated EGP, 2-std rule).")
else:
    st.caption("Segments policy test (policy with vs without segments): appears here once the decision policy runs.")

st.header("5. Recommendation")
st.success(
    "Give new-city requests their own, more conservative rule: the model misses 80% of "
    "new-city failures outside the riskiest 15% (miss rate 0.80 vs 0.14 at airports). "
    "Hold extra outreach capacity for new_city until the model catches up on that area."
)