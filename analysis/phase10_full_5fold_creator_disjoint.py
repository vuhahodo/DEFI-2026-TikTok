"""Evaluate five creator-disjoint folds with GroupKFold."""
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
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import spearmanr
import shap

warnings.filterwarnings("ignore")

DATASET_PATH = Path("TIDES_Phase3/phase3_outputs/analytical_dataset_video_level.parquet")
FEATURE_DICT_PATH = Path("TIDES_Phase3/phase3_outputs/feature_dictionary.csv")
OUTPUT_DIR = Path("./phase10_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SHAP_SAMPLE_SIZE = 5000
N_JOBS = 4
N_SPLITS = 5
LEAKAGE_FLAGGED_COLS = ["total_likes_LEAKAGE_FLAGGED", "videos_liked_LEAKAGE_FLAGGED"]

LGB_PARAMS = dict(
    objective="regression", n_estimators=500, learning_rate=0.05, num_leaves=31,
    max_depth=8, min_child_samples=30, subsample=0.8, colsample_bytree=0.8,
    random_state=RANDOM_STATE, n_jobs=N_JOBS, verbosity=-1,
)
RF_PARAMS = dict(n_estimators=300, max_depth=14, min_samples_leaf=10,
                  n_jobs=N_JOBS, random_state=RANDOM_STATE)

LOG_LINES = []


def log(msg):
    line = f"[PHASE10] {msg}"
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


def prepare_features_for_rf(X, fitted_encoders=None, fit=True):
    X = X.copy()
    if fitted_encoders is None:
        fitted_encoders = {}
    for col in X.columns:
        if X[col].dtype.name == "category" or X[col].dtype == object or \
           pd.api.types.is_string_dtype(X[col]):
            X[col] = X[col].astype(str).astype(object)
        elif X[col].dtype.name == "boolean" or X[col].dtype == bool:
            X[col] = X[col].astype(float)
    cat_cols = [c for c in X.columns if X[c].dtype == object]
    if fit:
        X_encoded = pd.get_dummies(X, columns=cat_cols, dummy_na=True)
        fitted_encoders["columns_after_dummies"] = X_encoded.columns.tolist()
    else:
        X_encoded = pd.get_dummies(X, columns=cat_cols, dummy_na=True)
        X_encoded = X_encoded.reindex(columns=fitted_encoders["columns_after_dummies"], fill_value=0)
    numeric_cols = X_encoded.select_dtypes(include=[np.number]).columns
    if fit:
        medians = X_encoded[numeric_cols].median()
        fitted_encoders["medians"] = medians
    else:
        medians = fitted_encoders["medians"]
    X_encoded[numeric_cols] = X_encoded[numeric_cols].fillna(medians)
    return X_encoded, fitted_encoders


def run_fold(fold_idx, df, feature_cols, train_idx, val_idx, groups, target_col="viral_score"):
    t0 = time.time()
    X_train_raw = df.loc[train_idx, feature_cols]
    X_val_raw = df.loc[val_idx, feature_cols]
    y_train = df.loc[train_idx, target_col]
    y_val = df.loc[val_idx, target_col]

    train_creators = set(df.loc[train_idx, "authorId"].unique())
    val_creators = set(df.loc[val_idx, "authorId"].unique())
    overlap = train_creators & val_creators
    if len(overlap) > 0:
        raise AssertionError(f"Fold {fold_idx}: {len(overlap)} creators overlap between train/val.")

    X_train_lgb, category_levels = prepare_features_for_lgb(X_train_raw)
    X_val_lgb = prepare_features_for_lgb(X_val_raw, category_levels=category_levels)

    lgb_model = lgb.LGBMRegressor(**LGB_PARAMS)
    lgb_model.fit(X_train_lgb, y_train, eval_set=[(X_val_lgb, y_val)], eval_metric="mae",
                  callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)])
    lgb_pred = lgb_model.predict(X_val_lgb)
    lgb_metrics = {"R2": r2_score(y_val, lgb_pred), "MAE": mean_absolute_error(y_val, lgb_pred),
                    "Spearman": spearmanr(y_val, lgb_pred).correlation}

    X_train_rf, rf_encoders = prepare_features_for_rf(X_train_raw, fit=True)
    X_val_rf, _ = prepare_features_for_rf(X_val_raw, fitted_encoders=rf_encoders, fit=False)
    rf_model = RandomForestRegressor(**RF_PARAMS)
    rf_model.fit(X_train_rf, y_train)
    rf_pred = rf_model.predict(X_val_rf)
    rf_metrics = {"R2": r2_score(y_val, rf_pred), "MAE": mean_absolute_error(y_val, rf_pred),
                  "Spearman": spearmanr(y_val, rf_pred).correlation}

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
            "fold": fold_idx, "feature_group": gname,
            "n_features_in_group": len(present),
            "pct_of_total_shap": round(gsum / total * 100, 4) if total > 0 else 0.0,
        })

    log(f"Fold {fold_idx}: train={len(train_idx):,} ({len(train_creators):,} creators), "
        f"val={len(val_idx):,} ({len(val_creators):,} creators) | "
        f"LightGBM R2={lgb_metrics['R2']:.4f} Spearman={lgb_metrics['Spearman']:.4f} | "
        f"RF R2={rf_metrics['R2']:.4f} ({time.time()-t0:.1f}s)")

    return lgb_metrics, rf_metrics, grouped_rows


def main():
    log("=== PHASE 10: FULL 5-FOLD CREATOR-DISJOINT VALIDATION START ===")
    df = pd.read_parquet(DATASET_PATH)
    log(f"Loaded dataset: {df.shape[0]:,} rows x {df.shape[1]} columns")
    feature_dict_lookup = {}
    if FEATURE_DICT_PATH.exists():
        fd = pd.read_csv(FEATURE_DICT_PATH)
        feature_dict_lookup = dict(zip(fd["feature_name"], fd["feature_group"]))
    groups = get_group_feature_lists(df, feature_dict_lookup)

    m2_no_leak = [c for c in groups["Group 2"] if c not in LEAKAGE_FLAGGED_COLS]
    m4_features = groups["Group 1"] + m2_no_leak + groups["Group 3"] + groups["Group 4"]
    log(f"M4 feature set: {len(m4_features)} features")

    data = df[m4_features + ["viral_score", "authorId"]].copy()
    gkf = GroupKFold(n_splits=N_SPLITS)
    splits = list(gkf.split(data, groups=data["authorId"]))

    metric_rows, grouped_shap_rows = [], []
    for fold_idx, (tr, va) in enumerate(splits):
        train_idx = data.index[tr]
        val_idx = data.index[va]
        lgb_m, rf_m, gshap_rows = run_fold(fold_idx, df, m4_features, train_idx, val_idx, groups)
        metric_rows.append({"fold": fold_idx, "model": "LightGBM", "n_train": len(train_idx),
                             "n_val": len(val_idx), **{k: round(v, 4) for k, v in lgb_m.items()}})
        metric_rows.append({"fold": fold_idx, "model": "RandomForest", "n_train": len(train_idx),
                             "n_val": len(val_idx), **{k: round(v, 4) for k, v in rf_m.items()}})
        grouped_shap_rows.extend(gshap_rows)

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(OUTPUT_DIR / "phase10_per_fold_metrics.csv", index=False)
    log("Wrote phase10_per_fold_metrics.csv")

    gshap_df = pd.DataFrame(grouped_shap_rows)
    gshap_df.to_csv(OUTPUT_DIR / "phase10_per_fold_grouped_shap.csv", index=False)
    log("Wrote phase10_per_fold_grouped_shap.csv")

    pivot = gshap_df.pivot(index="fold", columns="feature_group", values="pct_of_total_shap")
    pivot = pivot[["Group 1", "Group 2", "Group 3", "Group 4"]]
    rank_pivot = pivot.rank(axis=1, ascending=False)

    summary_rows = []
    for gname in ["Group 1", "Group 2", "Group 3", "Group 4"]:
        vals = pivot[gname]
        ranks = rank_pivot[gname]
        summary_rows.append({
            "feature_group": gname,
            "mean_pct_of_total_shap": round(vals.mean(), 4),
            "std_pct_of_total_shap": round(vals.std(ddof=1), 4),
            "min_pct_of_total_shap": round(vals.min(), 4),
            "max_pct_of_total_shap": round(vals.max(), 4),
            "rank_per_fold": ",".join(f"{f}:{int(r)}" for f, r in zip(pivot.index, ranks)),
            "rank_stable_across_all_5_folds": bool(ranks.nunique() == 1),
        })
    stability_df = pd.DataFrame(summary_rows).sort_values(
        "mean_pct_of_total_shap", ascending=False).reset_index(drop=True)
    stability_df.to_csv(OUTPUT_DIR / "phase10_fold_stability_summary.csv", index=False)
    log("Wrote phase10_fold_stability_summary.csv")

    lgb_r2 = metrics_df[metrics_df["model"] == "LightGBM"]["R2"]
    log(f"\nLightGBM R2 across 5 folds: mean={lgb_r2.mean():.4f}, std={lgb_r2.std(ddof=1):.4f}, "
        f"range=[{lgb_r2.min():.4f}, {lgb_r2.max():.4f}]")
    log("\nSHAP STABILITY ACROSS 5 CREATOR-DISJOINT FOLDS:")
    for _, row in stability_df.iterrows():
        log(f"  {row['feature_group']}: {row['mean_pct_of_total_shap']:.2f}% +/- "
            f"{row['std_pct_of_total_shap']:.2f}% (rank per fold: {row['rank_per_fold']}, "
            f"stable={row['rank_stable_across_all_5_folds']})")

    config_snapshot = {
        "random_state": RANDOM_STATE, "n_splits": N_SPLITS,
        "shap_sample_size": SHAP_SAMPLE_SIZE, "n_features_m4": len(m4_features),
        "lgb_r2_mean": round(lgb_r2.mean(), 4), "lgb_r2_std": round(lgb_r2.std(ddof=1), 4),
        "rank_fully_stable_across_all_5_folds": bool(stability_df["rank_stable_across_all_5_folds"].all()),
    }
    with open(OUTPUT_DIR / "phase10_config_snapshot.json", "w") as f:
        json.dump(config_snapshot, f, indent=2, default=str)
    log("Wrote phase10_config_snapshot.json")

    log("\n=== PHASE 10 PIPELINE COMPLETE ===")
    with open(OUTPUT_DIR / "phase10_training_log.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(LOG_LINES))
    print(f"[PHASE10] Wrote phase10_training_log.txt")


if __name__ == "__main__":
    main()
