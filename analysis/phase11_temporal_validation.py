"""Evaluate a chronological split based on video timestamps."""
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
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import spearmanr
import shap

warnings.filterwarnings("ignore")

DATASET_PATH = Path("TIDES_Phase3/phase3_outputs/analytical_dataset_video_level.parquet")
FEATURE_DICT_PATH = Path("TIDES_Phase3/phase3_outputs/feature_dictionary.csv")
PHASE3_DATA_DIR = Path("TIDES_Phase3/data")
VIDEO_FILES = ["tiktok_videos-1.csv", "tiktok_videos-2.csv"]

OUTPUT_DIR = Path("./phase11_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SHAP_SAMPLE_SIZE = 5000
N_JOBS = 4
TRAIN_FRACTION = 0.80  # earliest 80% by date = train, latest 20% = validation

LEAKAGE_FLAGGED_COLS = ["total_likes_LEAKAGE_FLAGGED", "videos_liked_LEAKAGE_FLAGGED"]

# Verified, previously recorded M4 row-level baseline (Phase 4), used for
# comparison only -- never modified.
BASELINE_M4_LGB = {"R2": 0.6008, "MAE": 2.6419, "Spearman": 0.7583}
BASELINE_GROUPED_SHAP = {"Group 1": 5.15, "Group 2": 20.61, "Group 3": 15.16, "Group 4": 59.08}

LGB_PARAMS = dict(
    objective="regression", n_estimators=500, learning_rate=0.05, num_leaves=31,
    max_depth=8, min_child_samples=30, subsample=0.8, colsample_bytree=0.8,
    random_state=RANDOM_STATE, n_jobs=N_JOBS, verbosity=-1,
)
RF_PARAMS = dict(n_estimators=300, max_depth=14, min_samples_leaf=10,
                  n_jobs=N_JOBS, random_state=RANDOM_STATE)

LOG_LINES = []


def log(msg):
    line = f"[PHASE11] {msg}"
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


def load_raw_createtime():
    frames = []
    for fname in VIDEO_FILES:
        fpath = PHASE3_DATA_DIR / fname
        df = pd.read_csv(fpath, low_memory=False, usecols=["id", "createTimeISO"])
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True, sort=False).rename(columns={"id": "video_id"})
    raw["createTimeISO"] = pd.to_datetime(raw["createTimeISO"], errors="coerce", utc=True)
    return raw


def main():
    log("=== PHASE 11: TEMPORAL VALIDATION START ===")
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

    log("Reloading raw createTimeISO (read-only) ...")
    raw_time = load_raw_createtime()
    df_t = df.merge(raw_time, on="video_id", how="left", validate="1:1")
    n_missing = df_t["createTimeISO"].isna().sum()
    log(f"Joined createTimeISO onto {len(df_t):,} rows ({n_missing:,} missing dates dropped)")
    df_t = df_t.dropna(subset=["createTimeISO"]).reset_index(drop=True)

    df_t = df_t.sort_values("createTimeISO").reset_index(drop=True)
    n = len(df_t)
    split_point = int(n * TRAIN_FRACTION)
    train_idx = df_t.index[:split_point]
    val_idx = df_t.index[split_point:]

    train_range = (df_t.loc[train_idx, "createTimeISO"].min(), df_t.loc[train_idx, "createTimeISO"].max())
    val_range = (df_t.loc[val_idx, "createTimeISO"].min(), df_t.loc[val_idx, "createTimeISO"].max())
    log(f"Train partition: {len(train_idx):,} rows, date range {train_range[0]} to {train_range[1]}")
    log(f"Validation partition: {len(val_idx):,} rows, date range {val_range[0]} to {val_range[1]}")
    log("NOTE: this is a rank-based (earliest 80% / latest 20%) split, not a fixed "
        "calendar cutoff, because the raw date distribution is heavily concentrated "
        "in a few months of 2023 with a long, thin earlier tail back to 2016 -- a "
        "fixed cutoff risked a degenerate train or validation partition.")

    split_summary = pd.DataFrame([
        {"partition": "train", "n_rows": len(train_idx), "date_min": train_range[0], "date_max": train_range[1]},
        {"partition": "validation", "n_rows": len(val_idx), "date_min": val_range[0], "date_max": val_range[1]},
    ])
    split_summary.to_csv(OUTPUT_DIR / "phase11_temporal_split_summary.csv", index=False)
    log("Wrote phase11_temporal_split_summary.csv")

    target_col = "viral_score"
    X_train_raw = df_t.loc[train_idx, m4_features]
    X_val_raw = df_t.loc[val_idx, m4_features]
    y_train = df_t.loc[train_idx, target_col]
    y_val = df_t.loc[val_idx, target_col]

    t0 = time.time()
    X_train_lgb, category_levels = prepare_features_for_lgb(X_train_raw)
    X_val_lgb = prepare_features_for_lgb(X_val_raw, category_levels=category_levels)
    lgb_model = lgb.LGBMRegressor(**LGB_PARAMS)
    lgb_model.fit(X_train_lgb, y_train, eval_set=[(X_val_lgb, y_val)], eval_metric="mae",
                  callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)])
    lgb_pred = lgb_model.predict(X_val_lgb)
    lgb_metrics = {"R2": r2_score(y_val, lgb_pred), "MAE": mean_absolute_error(y_val, lgb_pred),
                    "Spearman": spearmanr(y_val, lgb_pred).correlation}
    log(f"LightGBM -> R2={lgb_metrics['R2']:.4f} MAE={lgb_metrics['MAE']:.4f} "
        f"Spearman={lgb_metrics['Spearman']:.4f} ({time.time()-t0:.1f}s)")

    X_train_rf, rf_encoders = prepare_features_for_rf(X_train_raw, fit=True)
    X_val_rf, _ = prepare_features_for_rf(X_val_raw, fitted_encoders=rf_encoders, fit=False)
    rf_model = RandomForestRegressor(**RF_PARAMS)
    rf_model.fit(X_train_rf, y_train)
    rf_pred = rf_model.predict(X_val_rf)
    rf_metrics = {"R2": r2_score(y_val, rf_pred), "MAE": mean_absolute_error(y_val, rf_pred),
                  "Spearman": spearmanr(y_val, rf_pred).correlation}
    log(f"RandomForest -> R2={rf_metrics['R2']:.4f} MAE={rf_metrics['MAE']:.4f} "
        f"Spearman={rf_metrics['Spearman']:.4f}")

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
            "experiment": "M4_temporal", "feature_group": gname,
            "n_features_in_group": len(present),
            "pct_of_total_shap": round(gsum / total * 100, 2) if total > 0 else 0.0,
        })
    temporal_shap = pd.DataFrame(grouped_rows)

    baseline_rows = [{"experiment": "M4_baseline_row_level", "feature_group": g,
                       "n_features_in_group": None, "pct_of_total_shap": pct}
                      for g, pct in BASELINE_GROUPED_SHAP.items()]
    grouped_comparison = pd.concat([pd.DataFrame(baseline_rows), temporal_shap], ignore_index=True)
    grouped_comparison.to_csv(OUTPUT_DIR / "phase11_grouped_shap_comparison.csv", index=False)
    log("Wrote phase11_grouped_shap_comparison.csv")

    metric_rows = [
        {"experiment": "M4_baseline_row_level", "model": "LightGBM", **BASELINE_M4_LGB},
        {"experiment": "M4_temporal", "model": "LightGBM", **{k: round(v, 4) for k, v in lgb_metrics.items()}},
        {"experiment": "M4_temporal", "model": "RandomForest", **{k: round(v, 4) for k, v in rf_metrics.items()}},
    ]
    pd.DataFrame(metric_rows).to_csv(OUTPUT_DIR / "phase11_metric_comparison.csv", index=False)
    log("Wrote phase11_metric_comparison.csv")

    baseline_pct = BASELINE_GROUPED_SHAP
    temporal_pct = dict(zip(temporal_shap["feature_group"], temporal_shap["pct_of_total_shap"]))
    rank_rows = []
    for gname in ["Group 1", "Group 2", "Group 3", "Group 4"]:
        rank_rows.append({"feature_group": gname,
                           "pct_shap_baseline_row_level": baseline_pct.get(gname),
                           "pct_shap_temporal": temporal_pct.get(gname)})
    rank_df = pd.DataFrame(rank_rows)
    rank_df["rank_baseline"] = rank_df["pct_shap_baseline_row_level"].rank(ascending=False).astype(int)
    rank_df["rank_temporal"] = rank_df["pct_shap_temporal"].rank(ascending=False).astype(int)
    rank_df["rank_changed"] = rank_df["rank_baseline"] != rank_df["rank_temporal"]
    rank_df.to_csv(OUTPUT_DIR / "phase11_rank_stability_check.csv", index=False)
    log("Wrote phase11_rank_stability_check.csv")

    rank_stable = not rank_df["rank_changed"].any()
    log(f"\nRANK STABILITY RESULT (temporal vs. row-level baseline): "
        f"{'STABLE' if rank_stable else 'NOT STABLE'}")
    r2_drop = BASELINE_M4_LGB["R2"] - lgb_metrics["R2"]
    log(f"LightGBM R2: baseline (row-level) = {BASELINE_M4_LGB['R2']:.4f}, "
        f"temporal (train on past, validate on future) = {lgb_metrics['R2']:.4f} "
        f"(change = {-r2_drop:+.4f})")

    config_snapshot = {
        "random_state": RANDOM_STATE, "shap_sample_size": SHAP_SAMPLE_SIZE,
        "train_fraction": TRAIN_FRACTION, "n_features_m4": len(m4_features),
        "n_train": len(train_idx), "n_val": len(val_idx),
        "train_date_range": [str(train_range[0]), str(train_range[1])],
        "val_date_range": [str(val_range[0]), str(val_range[1])],
        "rank_stable_vs_row_level_baseline": bool(rank_stable),
    }
    with open(OUTPUT_DIR / "phase11_config_snapshot.json", "w") as f:
        json.dump(config_snapshot, f, indent=2, default=str)
    log("Wrote phase11_config_snapshot.json")

    log("\n=== PHASE 11 PIPELINE COMPLETE ===")
    with open(OUTPUT_DIR / "phase11_training_log.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(LOG_LINES))
    print(f"[PHASE11] Wrote phase11_training_log.txt")


if __name__ == "__main__":
    main()
