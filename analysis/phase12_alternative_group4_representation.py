"""Test a quantile-based alternative representation for Content Style."""
import json
import sys
import time
import warnings
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import spearmanr
import shap

warnings.filterwarnings("ignore")

DATASET_PATH = Path("TIDES_Phase3/phase3_outputs/analytical_dataset_video_level.parquet")
FEATURE_DICT_PATH = Path("TIDES_Phase3/phase3_outputs/feature_dictionary.csv")
OUTPUT_DIR = Path("./phase12_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
SHAP_SAMPLE_SIZE = 5000
N_JOBS = 4
N_QUANTILE_BINS = 5
LEAKAGE_FLAGGED_COLS = ["total_likes_LEAKAGE_FLAGGED", "videos_liked_LEAKAGE_FLAGGED"]

BASELINE_M4_LGB = {"R2": 0.6008, "MAE": 2.6419, "Spearman": 0.7583}
BASELINE_GROUPED_SHAP = {"Group 1": 5.15, "Group 2": 20.61, "Group 3": 15.16, "Group 4": 59.08}

LGB_PARAMS = dict(
    objective="regression", n_estimators=500, learning_rate=0.05, num_leaves=31,
    max_depth=8, min_child_samples=30, subsample=0.8, colsample_bytree=0.8,
    random_state=RANDOM_STATE, n_jobs=N_JOBS, verbosity=-1,
)

LOG_LINES = []


def log(msg):
    line = f"[PHASE12] {msg}"
    print(line)
    LOG_LINES.append(line)


def classify_feature_group(col, feature_dict_lookup):
    if col in feature_dict_lookup:
        return feature_dict_lookup[col]
    if any(col.startswith(p) for p in ["RGB_", "AU_", "demog_", "emot_", "ADV_"]):
        return "Group 4: Creator Multimodal Content Style (author-level broadcast)"
    if col.startswith("CapEmoticon_") or col.startswith("caption") or col.startswith("hashtag") \
       or col in ["mention_count", "has_mentions", "has_caption", "has_hashtags",
                   "has_capemoticon_features"]:
        return "Group 3: Text & Emotional Communication"
    if col in ["followers", "following", "follower_following_ratio", "total_videos",
               "tier", "verified", "continent", "language", "commerceUser",
               "commerceButton", "commerceCategory", "followers_log1p",
               "following_log1p", "total_videos_log1p"] or "LEAKAGE_FLAGGED" in col:
        return "Group 2: Creator Influence"
    return "Group 1: Video Content Characteristics"


def get_group_feature_lists(df, feature_dict_lookup):
    exclude = {"video_id", "authorId", "viral_score", "views", "likes", "comments", "shares"}
    all_predictor_cols = [c for c in df.columns if c not in exclude]
    groups = {"Group 1": [], "Group 2": [], "Group 3": [], "Group 4": []}
    for col in all_predictor_cols:
        g = classify_feature_group(col, feature_dict_lookup)
        groups[g.split(":")[0]].append(col)
    for g, cols in groups.items():
        log(f"{g}: {len(cols)} features")
    return groups


def prepare_features_for_lgb(X, category_levels=None):
    X = X.copy()
    fitted_levels = {} if category_levels is None else category_levels
    for col in X.columns:
        is_cat_like = (
            X[col].dtype.name == "category" or X[col].dtype == object or
            pd.api.types.is_string_dtype(X[col]) or
            (not pd.api.types.is_numeric_dtype(X[col]) and
             X[col].dtype.name != "boolean" and X[col].dtype != bool)
        )
        if is_cat_like:
            if category_levels is not None and col in category_levels:
                X[col] = X[col].astype(category_levels[col])
            else:
                X[col] = X[col].astype("category")
                fitted_levels[col] = X[col].dtype
        elif X[col].dtype.name == "boolean" or X[col].dtype == bool:
            X[col] = X[col].astype("float64")
    return (X, fitted_levels) if category_levels is None else X


def discretize_group4_train_only(df, group4_cols, train_idx, val_idx, n_bins=N_QUANTILE_BINS):
    """Fit quantile bin edges on the TRAINING partition only for each Group 4
    feature, then apply (not refit) those edges to both train and
    validation, returning a new DataFrame with the same column names
    holding integer bin codes (0..n_bins-1) instead of continuous values.
    No leakage: bin edges never see validation rows."""
    out = pd.DataFrame(index=df.index)
    degenerate_cols = []
    for col in group4_cols:
        train_vals = df.loc[train_idx, col]
        try:
            _, edges = pd.qcut(train_vals, q=n_bins, retbins=True, duplicates="drop")
        except ValueError:
            edges = None
        if edges is None or len(edges) < 3:
            # Fewer than 2 distinct bins possible (near-constant feature) --
            # fall back to a single constant bin rather than erroring.
            out[col] = 0
            degenerate_cols.append(col)
            continue
        edges = edges.copy()
        edges[0] = -np.inf
        edges[-1] = np.inf
        binned = pd.cut(df[col], bins=edges, labels=False, include_lowest=True)
        out[col] = binned.fillna(-1).astype(int)
    if degenerate_cols:
        log(f"NOTE: {len(degenerate_cols)} Group 4 feature(s) had too few distinct "
            f"train-partition values for {n_bins}-quantile binning and were assigned "
            f"a single constant bin (0): {degenerate_cols[:5]}"
            f"{'...' if len(degenerate_cols) > 5 else ''}")
    return out


def run_experiment(exp_name, X_train, X_val, y_train, y_val, groups):
    t0 = time.time()
    X_train_lgb, category_levels = prepare_features_for_lgb(X_train)
    X_val_lgb = prepare_features_for_lgb(X_val, category_levels=category_levels)

    lgb_model = lgb.LGBMRegressor(**LGB_PARAMS)
    lgb_model.fit(X_train_lgb, y_train, eval_set=[(X_val_lgb, y_val)], eval_metric="mae",
                  callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)])
    pred = lgb_model.predict(X_val_lgb)
    metrics = {"R2": r2_score(y_val, pred), "MAE": mean_absolute_error(y_val, pred),
               "Spearman": spearmanr(y_val, pred).correlation}
    log(f"{exp_name}: R2={metrics['R2']:.4f} MAE={metrics['MAE']:.4f} "
        f"Spearman={metrics['Spearman']:.4f} ({time.time()-t0:.1f}s)")

    shap_n = min(SHAP_SAMPLE_SIZE, len(X_val_lgb))
    shap_sample_idx = X_val_lgb.sample(n=shap_n, random_state=RANDOM_STATE).index
    X_shap = X_val_lgb.loc[shap_sample_idx]
    explainer = shap.TreeExplainer(lgb_model)
    shap_values = explainer.shap_values(X_shap)
    imp = pd.Series(np.abs(shap_values).mean(axis=0), index=X_shap.columns)
    total = imp.sum()

    grouped_rows = []
    for gname, gcols in groups.items():
        present = [c for c in gcols if c in imp.index]
        gsum = imp.reindex(present).sum() if present else 0.0
        grouped_rows.append({
            "experiment": exp_name, "feature_group": gname,
            "n_features_in_group": len(present),
            "pct_of_total_shap": round(gsum / total * 100, 2) if total > 0 else 0.0,
        })
    return metrics, pd.DataFrame(grouped_rows)


def main():
    log("=== PHASE 12: ALTERNATIVE GROUP 4 REPRESENTATION START ===")
    df = pd.read_parquet(DATASET_PATH)
    log(f"Loaded dataset: {df.shape[0]:,} rows x {df.shape[1]} columns")
    feature_dict_lookup = {}
    if FEATURE_DICT_PATH.exists():
        fd = pd.read_csv(FEATURE_DICT_PATH)
        feature_dict_lookup = dict(zip(fd["feature_name"], fd["feature_group"]))
    groups = get_group_feature_lists(df, feature_dict_lookup)

    m2_no_leak = [c for c in groups["Group 2"] if c not in LEAKAGE_FLAGGED_COLS]
    m4_features = groups["Group 1"] + m2_no_leak + groups["Group 3"] + groups["Group 4"]
    log(f"M4 feature set: {len(m4_features)} features "
        f"(Group 4 = {len(groups['Group 4'])} continuous features being discretized)")

    target_col = "viral_score"
    stratify_col = "commerceUser"
    strat = df[stratify_col].astype(str) + "_" + \
        pd.qcut(df[target_col], q=5, labels=False, duplicates="drop").astype(str)
    train_idx, val_idx = train_test_split(
        df.index, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=strat
    )
    log(f"Split (identical convention to Phase 4 M4 baseline): "
        f"train={len(train_idx):,}, val={len(val_idx):,}")

    y_train = df.loc[train_idx, target_col]
    y_val = df.loc[val_idx, target_col]

    # --- Continuous representation (this run's own baseline, apples-to-apples) ---
    X_train_cont = df.loc[train_idx, m4_features]
    X_val_cont = df.loc[val_idx, m4_features]
    cont_metrics, cont_shap = run_experiment("M4_continuous_Group4", X_train_cont, X_val_cont,
                                              y_train, y_val, groups)

    # --- Discretized (quantile-binned) Group 4 representation ---
    log(f"\nDiscretizing {len(groups['Group 4'])} Group 4 features into "
        f"{N_QUANTILE_BINS}-quantile bins (fit on train partition only) ...")
    g4_binned_all = discretize_group4_train_only(df, groups["Group 4"], train_idx, val_idx)
    df_binned = df.copy()
    for col in groups["Group 4"]:
        df_binned[col] = g4_binned_all[col].astype("category")

    X_train_bin = df_binned.loc[train_idx, m4_features]
    X_val_bin = df_binned.loc[val_idx, m4_features]
    bin_metrics, bin_shap = run_experiment("M4_discretized_Group4", X_train_bin, X_val_bin,
                                            y_train, y_val, groups)

    metric_rows = [
        {"experiment": "M4_baseline_row_level_verified", "model": "LightGBM", **BASELINE_M4_LGB},
        {"experiment": "M4_continuous_Group4_this_run", "model": "LightGBM",
         **{k: round(v, 4) for k, v in cont_metrics.items()}},
        {"experiment": "M4_discretized_Group4", "model": "LightGBM",
         **{k: round(v, 4) for k, v in bin_metrics.items()}},
    ]
    pd.DataFrame(metric_rows).to_csv(OUTPUT_DIR / "phase12_metric_comparison.csv", index=False)
    log("Wrote phase12_metric_comparison.csv")

    grouped_comparison = pd.concat([cont_shap, bin_shap], ignore_index=True)
    grouped_comparison.to_csv(OUTPUT_DIR / "phase12_grouped_shap_comparison.csv", index=False)
    log("Wrote phase12_grouped_shap_comparison.csv")

    cont_pct = dict(zip(cont_shap["feature_group"], cont_shap["pct_of_total_shap"]))
    bin_pct = dict(zip(bin_shap["feature_group"], bin_shap["pct_of_total_shap"]))
    rank_rows = []
    for gname in ["Group 1", "Group 2", "Group 3", "Group 4"]:
        rank_rows.append({"feature_group": gname,
                           "pct_shap_continuous": cont_pct.get(gname),
                           "pct_shap_discretized": bin_pct.get(gname)})
    rank_df = pd.DataFrame(rank_rows)
    rank_df["rank_continuous"] = rank_df["pct_shap_continuous"].rank(ascending=False).astype(int)
    rank_df["rank_discretized"] = rank_df["pct_shap_discretized"].rank(ascending=False).astype(int)
    rank_df["rank_changed"] = rank_df["rank_continuous"] != rank_df["rank_discretized"]
    rank_df.to_csv(OUTPUT_DIR / "phase12_rank_stability_check.csv", index=False)
    log("Wrote phase12_rank_stability_check.csv")

    rank_stable = not rank_df["rank_changed"].any()
    log(f"\nRANK STABILITY RESULT (continuous vs. discretized Group 4): "
        f"{'STABLE' if rank_stable else 'NOT STABLE'}")
    log(f"R2: continuous={cont_metrics['R2']:.4f}, discretized={bin_metrics['R2']:.4f} "
        f"(delta={bin_metrics['R2']-cont_metrics['R2']:+.4f})")
    log(f"Group 4 SHAP share: continuous={cont_pct.get('Group 4'):.2f}%, "
        f"discretized={bin_pct.get('Group 4'):.2f}%")

    config_snapshot = {
        "random_state": RANDOM_STATE, "test_size": TEST_SIZE,
        "shap_sample_size": SHAP_SAMPLE_SIZE, "n_quantile_bins": N_QUANTILE_BINS,
        "n_features_m4": len(m4_features), "n_group4_features": len(groups["Group 4"]),
        "rank_stable_continuous_vs_discretized": bool(rank_stable),
    }
    with open(OUTPUT_DIR / "phase12_config_snapshot.json", "w") as f:
        json.dump(config_snapshot, f, indent=2, default=str)
    log("Wrote phase12_config_snapshot.json")

    log("\n=== PHASE 12 PIPELINE COMPLETE ===")
    with open(OUTPUT_DIR / "phase12_training_log.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(LOG_LINES))
    print(f"[PHASE12] Wrote phase12_training_log.txt")


if __name__ == "__main__":
    main()
