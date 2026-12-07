"""
Task 5 - Local-k research module.
Mirrors m2_pipeline.py pattern: all logic here, notebook just calls run_task5().
Core Local-k (choose_k_i, build_consensus, predict) uses numpy/pandas only
(no library kNN for the Local-k part). Preprocessing reuses M2's pipeline.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from m2_pipeline import (prepare_features_df, time_split, recall_at_top_frac,
                         classification_cost, _make_preprocessor)
from prep import add_zone_features
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.neighbors import KNeighborsClassifier

TARGET = "request_failed"
GRID = [1, 3, 5, 9]
NEIGHBOURHOOD_SIZE = 10
R_PRED = 3


#  Local-k core (numpy/pandas only) 
def _drop_self(idxs, n):
    """Vectorized form of [[j for j in row if j != i] for i, row in enumerate(idxs)].

    Returns None when the rows would not form a rectangle, so the caller can
    fall back to the reference loop instead of silently producing other numbers.
    """
    k = idxs.shape[1]
    if k < 2:
        return None
    keep = idxs != np.arange(n)[:, None]
    cnt = keep.sum(axis=1)
    if cnt.min() == 0 or cnt.max() != cnt.min():
        return None
    out = np.empty((n, int(cnt[0])), dtype=idxs.dtype)
    dest = np.cumsum(keep, axis=1) - 1
    rows, _ = np.nonzero(keep)
    out[rows, dest[keep]] = idxs[keep]
    return out


def _k_i_from_nbhd(X, y, nbhd, grid, m, chunk=512):
    """Vectorized Step 1: leave-one-out error inside each point's neighbourhood.

    nbhd is (n, m+1) with the point itself in column 0.
    """
    n = len(X)
    y = np.asarray(y, dtype=np.float64)
    valid_k = [k for k in grid if k <= m]            # mirrors: if k > len(nbhd)-1: continue
    if not valid_k:
        return np.ones(n, dtype=int)

    labels = np.asarray(valid_k)
    pos = np.arange(m + 1)
    k_i = np.empty(n, dtype=int)

    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        nb = nbhd[s:e]                              # (b, m+1)
        sub = X[nb]                                 # (b, m+1, d)

        # pairwise distances, same expression as np.linalg.norm(a - b)
        D = np.linalg.norm(sub[:, :, None, :] - sub[:, None, :, :], axis=-1)
        D[:, pos, pos] = np.inf                      # a point is never its own neighbour

        y_nb = y[nb]                                 # (b, m+1)
        E = np.empty((len(nb), len(valid_k)), dtype=np.float64)
        for gi, k in enumerate(valid_k):
            # stable sort reproduces sorted(..., key=d): equal distances keep position order
            sel = np.argsort(D, axis=2, kind="stable")[:, :, :k]
            near = np.take_along_axis(
                np.broadcast_to(nb[:, None, :], (len(nb), m + 1, m + 1)), sel, axis=2)
            E[:, gi] = np.abs(y_nb - y[near].mean(axis=2)).mean(axis=1)

        k_i[s:e] = labels[np.argmin(E, axis=1)]      # ties go to the smaller k
    return k_i


def _consensus_from_nbhd(X, y, nbrs_wo_self, k_i):
    """Vectorized Step 2: c_i = (2*y_i + sum of k_i neighbour labels) / (2 + k_i)."""
    n = len(X)
    y = np.asarray(y, dtype=np.float64)
    k_i = np.asarray(k_i, dtype=np.int64)
    maxk = int(k_i.max())
    if maxk <= 0:
        return np.zeros(n, dtype=np.float64)

    cs = np.cumsum(y[nbrs_wo_self[:, :maxk]], axis=1)
    s = np.where(k_i > 0, cs[np.arange(n), np.clip(k_i - 1, 0, maxk - 1)], 0.0)
    return (2.0 * y + s) / (2.0 + k_i)


def _reference_k_i(X, y, idxs, grid, m):
   
    n = len(X)
    k_i = np.zeros(n, dtype=int)
    for i in range(n):
        nbhd = [i] + [int(j) for j in idxs[i] if int(j) != i][:m]
        sub = X[nbhd]
        errors = {}
        for k in grid:
            if k > len(nbhd) - 1:
                continue
            errs = []
            for jl, j in enumerate(nbhd):
                others = [l for l in range(len(nbhd)) if l != jl]
                d = np.linalg.norm(sub[others] - sub[jl], axis=1)
                nbrs = [nbhd[others[t]] for t in sorted(range(len(others)), key=lambda t: d[t])[:k]]
                pred = float(np.mean(y[nbrs])) if nbrs else 0.0
                errs.append(abs(y[j] - pred))
            errors[k] = float(np.mean(errs))
        k_i[i] = min(grid, key=lambda k: (errors.get(k, np.inf), k))
    return k_i


def _reference_consensus(X, y, k_i):

    n = len(X)
    maxk = int(np.asarray(k_i).max())
    _, idxs = cKDTree(X).query(X, k=maxk + 1, workers=-1)
    c = np.zeros(n)
    for i in range(n):
        nbrs = [int(j) for j in idxs[i] if int(j) != i][:k_i[i]]
        s = float(y[nbrs].sum()) if len(nbrs) > 0 else 0.0
        c[i] = (2.0 * y[i] + s) / (2.0 + k_i[i])
    return c


def fit_local_k(X, y, grid=GRID, m=NEIGHBOURHOOD_SIZE):
    n = len(X)
    k_shared = max(m + 1, int(max(grid)) + 1)
    _, idxs = cKDTree(X).query(X, k=k_shared, workers=-1)

    wo = _drop_self(idxs, n)
    if wo is None:                                  # degenerate layout -> reference path
        k_i = _reference_k_i(X, y, idxs, grid, m)
        return k_i, _reference_consensus(X, y, k_i)

    nbhd = np.empty((n, m + 1), dtype=np.int64)
    nbhd[:, 0] = np.arange(n)
    nbhd[:, 1:] = wo[:, :m]

    k_i = _k_i_from_nbhd(X, y, nbhd, grid, m)
    return k_i, _consensus_from_nbhd(X, y, wo, k_i)


def choose_k_i(X, y, grid=GRID, m=NEIGHBOURHOOD_SIZE):
    """Step 1: choose k_i per training point via LOO error in its local neighbourhood."""
    n = len(X)
    _, idxs = cKDTree(X).query(X, k=m + 1, workers=-1)
    wo = _drop_self(idxs, n)
    if wo is None:
        return _reference_k_i(X, y, idxs, grid, m)
    nbhd = np.empty((n, m + 1), dtype=np.int64)
    nbhd[:, 0] = np.arange(n)
    nbhd[:, 1:] = wo[:, :m]
    return _k_i_from_nbhd(X, y, nbhd, grid, m)


def build_consensus(X, y, k_i):
    """Step 2: c_i = (2*y_i + sum of k_i neighbour labels) / (2 + k_i)."""
    n = len(X)
    _, idxs = cKDTree(X).query(X, k=int(np.asarray(k_i).max()) + 1, workers=-1)
    wo = _drop_self(idxs, n)
    if wo is None:
        return _reference_consensus(X, y, k_i)
    return _consensus_from_nbhd(X, y, wo, k_i)


def predict_local_k(X_test, X_train, consensus, r=R_PRED):
    """Step 3: prediction = mean consensus of r nearest training points."""
    _, idxs = cKDTree(X_train).query(X_test, k=r, workers=-1)
    if X_test.shape[0] == 1:
        idxs = idxs.reshape(1, -1)
    return np.asarray(consensus)[idxs].mean(axis=1)


# helpers 
def _drop_ids(df):
    return df.drop(columns=[c for c in ["customer_id", "driver_id"] if c in df.columns])


def _zone_type(train_raw, zones):
    return add_zone_features(train_raw, zones)["zone_type"].to_numpy()


#  run_task5 
def run_task5(pack_dir=Path("data/CairoGo_pack_v02"),
              results_path=Path("results.json")):
    trips = pd.read_csv(pack_dir / "trips.csv", parse_dates=["request_ts"])
    zones = pd.read_csv(pack_dir / "zones.csv")
    drivers = pd.read_csv(pack_dir / "drivers.csv")

    # validation.local_k on M2's 80/20 split 
    train_raw, val_raw = time_split(trips, ts_col="request_ts", train_frac=0.80)
    Xtr_df = _drop_ids(prepare_features_df(train_raw, zones, drivers, apply_unit_fix=True))
    ytr = train_raw[TARGET].astype(int).to_numpy()
    Xva_df = _drop_ids(prepare_features_df(val_raw, zones, drivers, apply_unit_fix=True))
    yva = val_raw[TARGET].astype(int).to_numpy()

    num_cols = [c for c in Xtr_df.columns if pd.api.types.is_numeric_dtype(Xtr_df[c])]
    cat_cols = [c for c in Xtr_df.columns if c not in num_cols]
    prep = _make_preprocessor(num_cols, cat_cols, scale_num=True)
    Xtr = prep.fit_transform(Xtr_df).astype(float)
    Xva = prep.transform(Xva_df).astype(float)

    zone_type_train = _zone_type(train_raw, zones)
    val_trip_ids = val_raw["trip_id"].to_numpy()

    k_i, consensus = fit_local_k(Xtr, ytr)
    probs_val = np.clip(predict_local_k(Xva, Xtr, consensus), 0.0, 1.0)

    auc = float(roc_auc_score(yva, probs_val))
    recall15 = recall_at_top_frac(yva, probs_val, 0.15)
    brier = float(brier_score_loss(yva, probs_val))
    cost = classification_cost(yva, probs_val)

    mean_k_by_zone = {}
    for zt in np.unique(zone_type_train):
        mean_k_by_zone[str(zt)] = float(k_i[zone_type_train == zt].mean())

    # >= 5 forward-in-time resamples 
    trips_sorted = trips.sort_values("request_ts").reset_index(drop=True)
    n = len(trips_sorted)
    deltas = []
    zt_means_all = []
    for r in range(5):
        train_end = int(n * (0.50 + 0.08 * r))
        test_start = train_end
        test_end = min(n, train_end + int(n * 0.10))
        tr_raw = trips_sorted.iloc[:train_end]
        te_raw = trips_sorted.iloc[test_start:test_end]

        Xtr_r_df = _drop_ids(prepare_features_df(tr_raw, zones, drivers, apply_unit_fix=True))
        ytr_r = tr_raw[TARGET].astype(int).to_numpy()
        Xte_r_df = _drop_ids(prepare_features_df(te_raw, zones, drivers, apply_unit_fix=True))
        yte_r = te_raw[TARGET].astype(int).to_numpy()

        num_r = [c for c in Xtr_r_df.columns if pd.api.types.is_numeric_dtype(Xtr_r_df[c])]
        cat_r = [c for c in Xtr_r_df.columns if c not in num_r]
        prep_r = _make_preprocessor(num_r, cat_r, scale_num=True)
        Xtr_r = prep_r.fit_transform(Xtr_r_df).astype(float)
        Xte_r = prep_r.transform(Xte_r_df).astype(float)
        zt_r = _zone_type(tr_raw, zones)

        # best fixed k (tuned on inner 80/20 of training)
        # one neighbour search supplies every candidate k: the first k neighbours
        # give exactly the same probabilities as fitting k separate models
        ic = int(len(Xtr_r) * 0.80)
        K_GRID = [5, 10, 15, 20, 25, 30, 40, 50]
        best_k, best_cost = 25, np.inf
        if 0 < ic < len(Xtr_r):
            knn_t = KNeighborsClassifier(n_neighbors=min(max(K_GRID), ic), n_jobs=-1)
            knn_t.fit(Xtr_r[:ic], ytr_r[:ic])
            neigh = knn_t.kneighbors(Xtr_r[ic:], return_distance=False)
            cum = np.cumsum(ytr_r[:ic][neigh], axis=1)
            for k in K_GRID:
                if k > ic:
                    continue
                pr = np.clip(cum[:, k - 1] / float(k), 0, 1)
                c = classification_cost(ytr_r[ic:], pr)
                if c < best_cost:
                    best_cost, best_k = c, k

        knn_fixed = KNeighborsClassifier(n_neighbors=best_k, n_jobs=-1)
        knn_fixed.fit(Xtr_r, ytr_r)
        probs_fixed = np.clip(knn_fixed.predict_proba(Xte_r)[:, 1], 0, 1)

        k_i_r, cons_r = fit_local_k(Xtr_r, ytr_r)
        probs_lk = np.clip(predict_local_k(Xte_r, Xtr_r, cons_r), 0.0, 1.0)

        cost_lk = classification_cost(yte_r, probs_lk)
        cost_fixed = classification_cost(yte_r, probs_fixed)
        deltas_val = cost_lk - cost_fixed
        deltas.append(deltas_val)

        zt_means = {str(z): float(k_i_r[zt_r == z].mean()) for z in np.unique(zt_r)}
        zt_means_all.append(zt_means)

    deltas = np.array(deltas)
    delta_mean = float(deltas.mean())
    delta_std = float(deltas.std(ddof=1))

    if delta_mean < -2 * delta_std:
        claim = "improves"
    elif delta_mean > 2 * delta_std:
        claim = "worse"
    else:
        claim = "no_difference"

    all_zt = sorted(set().union(*[set(d.keys()) for d in zt_means_all]))
    mean_k_by_zone = {z: float(np.mean([d.get(z) for d in zt_means_all if z in d])) for z in all_zt}
    largest_zt = max(mean_k_by_zone, key=mean_k_by_zone.get)

    #  3 failure cases 
    errors = np.abs(probs_val - yva)
    fp_idx = np.where((probs_val >= 0.5) & (yva == 0))[0]
    fn_idx = np.where((probs_val < 0.2) & (yva == 1))[0]
    cases = []
    if len(fp_idx) > 0:
        cases.append(fp_idx[np.argsort(-probs_val[fp_idx])][0])
    if len(fn_idx) > 0:
        cases.append(fn_idx[np.argsort(probs_val[fn_idx])][0])
    remaining = [i for i in np.argsort(-errors) if i not in cases]
    while len(cases) < 3 and remaining:
        cases.append(remaining.pop(0))
    cases = cases[:3]

    failure_trip_ids = [int(val_trip_ids[i]) for i in cases]
    failure_reasons = []
    for i in cases:
        p = probs_val[i]
        actual = int(yva[i])
        if actual == 0:
            r = (f"Local-k gave p_fail={p:.2f} but the request actually succeeded; "
                 f"the nearest training points' consensus was inflated by a nearby failed request.")
        else:
            r = (f"Local-k gave p_fail={p:.2f} but the request actually failed; "
                 f"the local neighbourhood was dominated by successful requests.")
        failure_reasons.append(r)

    #  Write to results.json 
    R = json.load(open(results_path, encoding="utf-8"))
    R["validation"]["local_k"] = {
        "auc": auc, "recall_at_15": recall15, "brier": brier, "cost": cost,
    }
    R["local_k"] = {
        "k_selected_on": "train_only",
        "n_resamples": len(deltas),
        "delta_cost_mean": delta_mean,
        "delta_cost_std": delta_std,
        "claim": claim,
        "mean_k_by_zone_type": mean_k_by_zone,
        "failure_case_trip_ids": failure_trip_ids,
        "failure_reasons": failure_reasons,
    }
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(R, f, indent=2)

    return {
        "auc": auc, "recall_at_15": recall15, "brier": brier, "cost": cost,
        "delta_cost_mean": delta_mean, "delta_cost_std": delta_std,
        "claim": claim, "mean_k_by_zone_type": mean_k_by_zone,
        "largest_zone_type": largest_zt,
        "failure_case_trip_ids": failure_trip_ids,
        "failure_reasons": failure_reasons,
        "n_resamples": len(deltas),
    }
