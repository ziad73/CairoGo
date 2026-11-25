from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from prep import (
    LEAKY_COLUMNS,
    REQUEST_TIME_COLUMNS,
    TARGET,
    add_zone_features,
    fix_distance_units,
    fix_zone_columns,
)


def recall_at_top_frac(y_true: np.ndarray, y_prob: np.ndarray, frac: float = 0.15) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n_top = max(1, int(np.ceil(len(y_true) * frac)))
    top_idx = np.argsort(-y_prob)[:n_top]
    total_pos = np.sum(y_true == 1)
    if total_pos == 0:
        return 0.0
    return float(np.sum(y_true[top_idx] == 1) / total_pos)


def classification_cost(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.20,
    fn_cost: float = 4.0,
    fp_cost: float = 1.0,
) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)
    fn = np.sum((y_true == 1) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    return float((fn_cost * fn + fp_cost * fp) / len(y_true))


def compute_mnar_stats(trips: pd.DataFrame, drivers: pd.DataFrame) -> dict:
    """Task 2: Missingness analysis for weather (in trips) and rating_avg (in drivers)."""
    df = trips.merge(drivers[["driver_id", "rating_avg"]], on="driver_id", how="left")

    w_miss = df["weather"].isna()
    r_miss = df["rating_avg"].isna()

    weather_missing_share = float(w_miss.mean())
    weather_missing_fail_diff = float(
        df.loc[w_miss, TARGET].mean() - df.loc[~w_miss, TARGET].mean()
    )

    rating_missing_share = float(r_miss.mean())
    rating_missing_fail_diff = float(
        df.loc[r_miss, TARGET].mean() - df.loc[~r_miss, TARGET].mean()
    )

    # إذا كان هناك فرق واضح في معدل الفشل بين المفقود والموجود نعتبره informative
    is_informative = (
        abs(weather_missing_fail_diff) >= 0.02 or abs(rating_missing_fail_diff) >= 0.02
    )
    interpretation = "informative" if is_informative else "random"

    return {
        "weather_missing_share": weather_missing_share,
        "weather_missing_fail_diff": weather_missing_fail_diff,
        "rating_missing_share": rating_missing_share,
        "rating_missing_fail_diff": rating_missing_fail_diff,
        "interpretation": interpretation,
    }


def prepare_features_df(
    df: pd.DataFrame,
    zones: pd.DataFrame,
    drivers: pd.DataFrame,
    apply_unit_fix: bool = True,
) -> pd.DataFrame:
    """Apply Task 1 repairs and attach request-time driver/zone attributes without leakage."""
    out = df.copy()
    if apply_unit_fix:
        out = fix_distance_units(out, date_col="request_ts")
    out = add_zone_features(out, zones)
    out = out.merge(
        drivers[["driver_id", "rating_avg", "experience_months"]],
        on="driver_id",
        how="left",
    )
    out["request_ts"] = pd.to_datetime(out["request_ts"], errors="coerce")
    out["request_hour"] = out["request_ts"].dt.hour.fillna(-1).astype(int)
    out["request_dayofweek"] = out["request_ts"].dt.dayofweek.fillna(-1).astype(int)

    # استبعاد أي عمود تسريب (leakage) وأي عمود غير متاح وقت الطلب
    forbidden = set(LEAKY_COLUMNS) | {TARGET, "trip_id", "request_ts"}
    allowed_cols = [c for c in out.columns if c not in forbidden]
    return out[allowed_cols]


def time_split(df: pd.DataFrame, ts_col: str = "request_ts", train_frac: float = 0.80):
    ordered = df.copy()
    ordered[ts_col] = pd.to_datetime(ordered[ts_col], errors="coerce")
    ordered = ordered.sort_values(ts_col).reset_index(drop=True)
    cut = int(len(ordered) * train_frac)
    return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()


def _make_preprocessor(num_cols: list[str], cat_cols: list[str], scale_num: bool) -> ColumnTransformer:
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_num:
        num_steps.append(("scaler", StandardScaler()))
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def train_and_compare_models(
    trips: pd.DataFrame,
    zones: pd.DataFrame,
    drivers: pd.DataFrame,
    knn_k: int = 25,
):
    """Task 3: Chronological split + Logistic, HGB, KNN (scaled vs unscaled), MLP (scaled vs unscaled)."""
    train_raw, val_raw = time_split(trips, ts_col="request_ts", train_frac=0.80)

    X_train = prepare_features_df(train_raw, zones, drivers, apply_unit_fix=True)
    y_train = train_raw[TARGET].astype(int).to_numpy()

    X_val = prepare_features_df(val_raw, zones, drivers, apply_unit_fix=True)
    y_val = val_raw[TARGET].astype(int).to_numpy()

    num_cols = [c for c in X_train.columns if pd.api.types.is_numeric_dtype(X_train[c])]
    cat_cols = [c for c in X_train.columns if c not in num_cols]

    models = {
        "logistic": Pipeline([
            ("prep", _make_preprocessor(num_cols, cat_cols, scale_num=True)),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "hgb": Pipeline([
            ("prep", _make_preprocessor(num_cols, cat_cols, scale_num=False)),
            ("clf", HistGradientBoostingClassifier(random_state=42)),
        ]),
        "knn_scaled": Pipeline([
            ("prep", _make_preprocessor(num_cols, cat_cols, scale_num=True)),
            ("clf", KNeighborsClassifier(n_neighbors=knn_k, n_jobs=-1)),
        ]),
        "knn_unscaled": Pipeline([
            ("prep", _make_preprocessor(num_cols, cat_cols, scale_num=False)),
            ("clf", KNeighborsClassifier(n_neighbors=knn_k, n_jobs=-1)),
        ]),
        "mlp_scaled": Pipeline([
            ("prep", _make_preprocessor(num_cols, cat_cols, scale_num=True)),
            ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, random_state=42, max_iter=200)),
        ]),
        "mlp_unscaled": Pipeline([
            ("prep", _make_preprocessor(num_cols, cat_cols, scale_num=False)),
            ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, random_state=42, max_iter=200)),
        ]),
    }

    fitted = {}
    probs_val = {}
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        probs_val[name] = np.clip(pipe.predict_proba(X_val)[:, 1], 0.0, 1.0)

    # اختيار أفضل KNN وأفضل MLP حسب AUC على validation
    best_knn_key = "knn_scaled" if roc_auc_score(y_val, probs_val["knn_scaled"]) >= roc_auc_score(y_val, probs_val["knn_unscaled"]) else "knn_unscaled"
    knn_scaling_label = "scaled" if best_knn_key == "knn_scaled" else "unscaled"

    auc_mlp_scaled = float(roc_auc_score(y_val, probs_val["mlp_scaled"]))
    auc_mlp_unscaled = float(roc_auc_score(y_val, probs_val["mlp_unscaled"]))
    best_mlp_key = "mlp_scaled" if auc_mlp_scaled >= auc_mlp_unscaled else "mlp_unscaled"

    best_non_nn_auc = max(
        float(roc_auc_score(y_val, probs_val["logistic"])),
        float(roc_auc_score(y_val, probs_val["hgb"])),
        float(roc_auc_score(y_val, probs_val[best_knn_key])),
    )
    best_mlp_auc = max(auc_mlp_scaled, auc_mlp_unscaled)
    nn_decision = "deploy" if best_mlp_auc > best_non_nn_auc + 0.01 else "do_not_deploy"

    validation_block = {
        "logistic": {
            "auc": float(roc_auc_score(y_val, probs_val["logistic"])),
            "recall_at_15": recall_at_top_frac(y_val, probs_val["logistic"], 0.15),
            "brier": float(brier_score_loss(y_val, probs_val["logistic"])),
            "cost": classification_cost(y_val, probs_val["logistic"]),
        },
        "hgb": {
            "auc": float(roc_auc_score(y_val, probs_val["hgb"])),
            "recall_at_15": recall_at_top_frac(y_val, probs_val["hgb"], 0.15),
            "brier": float(brier_score_loss(y_val, probs_val["hgb"])),
            "cost": classification_cost(y_val, probs_val["hgb"]),
        },
        "knn_fixed": {
            "k": int(knn_k),
            "auc": float(roc_auc_score(y_val, probs_val[best_knn_key])),
            "recall_at_15": recall_at_top_frac(y_val, probs_val[best_knn_key], 0.15),
            "brier": float(brier_score_loss(y_val, probs_val[best_knn_key])),
            "cost": classification_cost(y_val, probs_val[best_knn_key]),
        },
        "nn": {
            "auc": float(best_mlp_auc),
            "recall_at_15": recall_at_top_frac(y_val, probs_val[best_mlp_key], 0.15),
            "hidden_layers": [64, 32],
            "early_stopping": True,
        },
    }

    # نختار hgb كنموذج نهائي افتراضي (ويمكن تغييره إذا تفوق نموذج آخر بوضوح)
    final_model_name = "mlp_scaled" if nn_decision == "deploy" else "hgb"
    final_model = fitted[final_model_name]
    self_reported_holdout_recall = validation_block[final_model_name if final_model_name in validation_block else "hgb"]["recall_at_15"]

    return {
        "fitted_models": fitted,
        "final_model": final_model,
        "final_model_name": final_model_name,
        "validation_block": validation_block,
        "knn_scaling": knn_scaling_label,
        "nn_scaling": {
            "auc_scaled": auc_mlp_scaled,
            "auc_unscaled": auc_mlp_unscaled,
        },
        "nn_decision": nn_decision,
        "self_reported_holdout_recall": float(self_reported_holdout_recall),
    }


def evaluate_recent_and_repair(
    model,
    recent_df: pd.DataFrame,
    zones: pd.DataFrame,
    drivers: pd.DataFrame,
) -> dict:
    """Task 6: Recall@15 on recent_labelled before and after unit/zone repair."""
    y_true = recent_df[TARGET].astype(int).to_numpy()

    # قبل إصلاح الوحدات (مع الاحتفاظ بإصلاح أسماء المناطق حتى لا تفشل المطابقة)
    X_before = prepare_features_df(recent_df, zones, drivers, apply_unit_fix=False)
    probs_before = np.clip(model.predict_proba(X_before)[:, 1], 0.0, 1.0)
    recall_before = recall_at_top_frac(y_true, probs_before, 0.15)

    # بعد إصلاح الوحدات (تحويل distance_km من miles إلى km من SHIFT_START)
    X_after = prepare_features_df(recent_df, zones, drivers, apply_unit_fix=True)
    probs_after = np.clip(model.predict_proba(X_after)[:, 1], 0.0, 1.0)
    recall_after = recall_at_top_frac(y_true, probs_after, 0.15)

    return {
        "recall_before_fix": float(recall_before),
        "recall_after_fix": float(recall_after),
    }


def save_holdout_predictions(
    model,
    holdout_df: pd.DataFrame,
    zones: pd.DataFrame,
    drivers: pd.DataFrame,
    out_csv: Path,
    model_artifact_path: Path,
) -> pd.DataFrame:
    """Task 3b: Save model artifact and write holdout_predictions.csv (trip_id,p_fail)."""
    model_artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model}, model_artifact_path)

    X_holdout = prepare_features_df(holdout_df, zones, drivers, apply_unit_fix=True)
    probs = np.clip(model.predict_proba(X_holdout)[:, 1], 0.0, 1.0)

    pred_df = pd.DataFrame({
        "trip_id": holdout_df["trip_id"].values,
        "p_fail": probs,
    })
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(out_csv, index=False)
    return pred_df


def run_m2_all(
    pack_dir: Path = Path("data/CairoGo_pack_v02"),
    results_path: Path = Path("results.json"),
    holdout_out_path: Path = Path("holdout_predictions.csv"),
    model_out_path: Path = Path("models/cairogo_model.joblib"),
) -> dict:
    trips = pd.read_csv(pack_dir / "trips.csv", parse_dates=["request_ts"])
    recent = pd.read_csv(pack_dir / "recent_labelled.csv", parse_dates=["request_ts"])
    holdout = pd.read_csv(pack_dir / "holdout_inputs.csv", parse_dates=["request_ts"])
    zones = pd.read_csv(pack_dir / "zones.csv")
    drivers = pd.read_csv(pack_dir / "drivers.csv")

    mnar_res = compute_mnar_stats(trips, drivers)
    comp_res = train_and_compare_models(trips, zones, drivers, knn_k=25)
    recent_res = evaluate_recent_and_repair(comp_res["final_model"], recent, zones, drivers)
    save_holdout_predictions(
        comp_res["final_model"],
        holdout,
        zones,
        drivers,
        out_csv=holdout_out_path,
        model_artifact_path=model_out_path,
    )

    with open(results_path, encoding="utf-8") as f:
        R = json.load(f)

    R["self_reported_holdout_recall"] = comp_res["self_reported_holdout_recall"]
    R["mnar"] = mnar_res
    R["validation"]["logistic"] = comp_res["validation_block"]["logistic"]
    R["validation"]["hgb"] = comp_res["validation_block"]["hgb"]
    R["validation"]["knn_fixed"] = comp_res["validation_block"]["knn_fixed"]
    R["validation"]["nn"] = comp_res["validation_block"]["nn"]
    R["knn_scaling"] = comp_res["knn_scaling"]
    R["nn_scaling"] = comp_res["nn_scaling"]
    R["nn_decision"] = comp_res["nn_decision"]
    R["investigation"] = recent_res

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(R, f, indent=2)

    return R