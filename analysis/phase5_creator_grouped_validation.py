"""Evaluate the first creator-disjoint fold."""

import pandas as pd
import numpy as np
from pathlib import Path
import json
import time
import warnings

import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import spearmanr
import shap

warnings.filterwarnings("ignore")

# ===========================================================================
# CONFIG (mirrors phase4_analysis.py exactly, except split strategy)
# ===========================================================================

DATASET_PATH = Path("TIDES_Phase3/phase3_outputs/analytical_dataset_video_level.parquet")
FEATURE_DICT_PATH = Path("TIDES_Phase3/phase3_outputs/feature_dictionary.csv")

# Existing Phase 4 outputs, used ONLY to read in the baseline M4 numbers for
# side-by-side comparison. Phase 4 files are never written to or modified.
PHASE4_OUTPUT_DIR = Path("TIDES_Phase4/phase4_outputs")
PHASE4_METRIC_TABLE_PATH = PHASE4_OUTPUT_DIR / "metric_comparison_table.csv"
PHASE4_GROUPED_SHAP_PATH = PHASE4_OUTPUT_DIR / "grouped_shap_results.csv"

OUTPUT_DIR = Path("./phase5_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SHAP_SAMPLE_SIZE = 5000
N_JOBS = 4
N_SPLITS = 5  # GroupKFold folds; first fold used as the held-out validation set

LEAKAGE_FLAGGED_COLS = ["total_likes_LEAKAGE_FLAGGED", "videos_liked_LEAKAGE_FLAGGED"]

# Identical to phase4_analysis.py -- NOT re-tuned for this experiment, so
# any difference in results is attributable to the split strategy, not to
# a different model configuration.
LGB_PARAMS = dict(
    objective="regression",
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=31,
    max_depth=8,
    min_child_samples=30,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=RANDOM_STATE,
    n_jobs=N_JOBS,
    verbosity=-1,
)
RF_PARAMS = dict(
    n_estimators=300,
    max_depth=14,
    min_samples_leaf=10,
    n_jobs=N_JOBS,
    random_state=RANDOM_STATE,
)

# Baseline values from Phase 4. Used only if the
# real Phase 4 CSVs are not found on disk at runtime -- clearly flagged
# in the output and log when this happens, never silently substituted.
FALLBACK_M4_BASELINE_METRICS = {
    "LightGBM": {"R2": 0.6008, "MAE": 2.6419, "Spearman": 0.7583},
    "RandomForest": {"R2": 0.5501, "MAE": 2.8350, "Spearman": 0.7199},
}
FALLBACK_M4_BASELINE_GROUPED_SHAP = {
    "Group 1": 5.15,
    "Group 2": 20.61,
    "Group 3": 15.16,
    "Group 4": 59.08,
}

LOG_LINES = []


def log(msg):
    line = f"[PHASE5] {msg}"
    print(line)
    LOG_LINES.append(line)


# ===========================================================================
# GROUP DEFINITIONS (identical logic to phase4_analysis.py)
# ===========================================================================
def classify_feature_group(col, feature_dict_lookup):
    """Identical to phase4_analysis.py's classify_feature_group. Kept as a
    literal copy (not an import) so this script has zero dependency on
    phase4_analysis.py and cannot accidentally trigger any Phase 4 code
    path or side effect."""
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


def load_data():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATASET_PATH}. This script expects the "
            f"same real Phase 3 output used by phase4_analysis.py."
        )
    df = pd.read_parquet(DATASET_PATH)
    log(f"Loaded analytical dataset: {df.shape[0]:,} rows x {df.shape[1]} columns")

    if "authorId" not in df.columns:
        raise KeyError(
            "authorId column not found in the dataset -- this is required "
            "as the grouping key for creator-disjoint validation."
        )
    n_creators = df["authorId"].nunique()
    log(f"Unique creators (authorId): {n_creators:,}")

    feature_dict_lookup = {}
    if FEATURE_DICT_PATH.exists():
        fd = pd.read_csv(FEATURE_DICT_PATH)
        feature_dict_lookup = dict(zip(fd["feature_name"], fd["feature_group"]))
        log(f"Loaded feature dictionary: {len(feature_dict_lookup)} entries")
    else:
        log("WARNING: feature_dictionary.csv not found — using fallback prefix "
            "rules for group classification.")

    return df, feature_dict_lookup


def get_group_feature_lists(df, feature_dict_lookup):
    exclude = {"video_id", "authorId", "viral_score", "views", "likes",
               "comments", "shares"}
    all_predictor_cols = [c for c in df.columns if c not in exclude]

    groups = {"Group 1": [], "Group 2": [], "Group 3": [], "Group 4": []}
    for col in all_predictor_cols:
        g = classify_feature_group(col, feature_dict_lookup)
        if g.startswith("Group 1"):
            groups["Group 1"].append(col)
        elif g.startswith("Group 2"):
            groups["Group 2"].append(col)
        elif g.startswith("Group 3"):
            groups["Group 3"].append(col)
        elif g.startswith("Group 4"):
            groups["Group 4"].append(col)

    for g, cols in groups.items():
        log(f"{g}: {len(cols)} features")
    return groups


# ===========================================================================
# CATEGORICAL / DTYPE PREP (identical logic to phase4_analysis.py)
# ===========================================================================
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
        train_cols = fitted_encoders["columns_after_dummies"]
        X_encoded = X_encoded.reindex(columns=train_cols, fill_value=0)

    numeric_cols = X_encoded.select_dtypes(include=[np.number]).columns
    if fit:
        medians = X_encoded[numeric_cols].median()
        fitted_encoders["medians"] = medians
    else:
        medians = fitted_encoders["medians"]
    X_encoded[numeric_cols] = X_encoded[numeric_cols].fillna(medians)

    return X_encoded, fitted_encoders


# ===========================================================================
# CREATOR-DISJOINT (GROUPED) EXPERIMENT RUNNER
# ===========================================================================
def run_creator_grouped_experiment(exp_name, df, feature_cols,
                                    target_col="viral_score",
                                    group_col="authorId"):
    """
    Same model configuration and SHAP procedure as phase4_analysis.py's
    run_experiment(), but the split is GroupKFold grouped by authorId
    instead of a row-level stratified train_test_split. No authorId can
    appear in both the train and validation partitions produced here.
    """
    log(f"\n{'='*70}\nEXPERIMENT: {exp_name}  ({len(feature_cols)} features, "
        f"creator-disjoint split)\n{'='*70}")
    t0 = time.time()

    data = df[feature_cols + [target_col, group_col]].copy()

    gkf = GroupKFold(n_splits=N_SPLITS)
    # Use the first fold deterministically as the held-out validation set.
    # GroupKFold itself has no random_state parameter (fold assignment is
    # deterministic given row order and group labels); dataset load order
    # is fixed by Phase 3's output file, so this is reproducible run to run.
    splits = list(gkf.split(data, groups=data[group_col]))
    train_idx, val_idx = splits[0]
    train_idx = data.index[train_idx]
    val_idx = data.index[val_idx]

    # Verify zero creator overlap between partitions -- hard assertion,
    # not just a log message, since this guarantee is the entire point
    # of this experiment.
    train_creators = set(df.loc[train_idx, group_col].unique())
    val_creators = set(df.loc[val_idx, group_col].unique())
    overlap = train_creators & val_creators
    if len(overlap) > 0:
        raise AssertionError(
            f"{len(overlap)} creators found in BOTH train and validation "
            f"partitions -- creator-disjoint split invariant violated."
        )
    log(f"Verified: zero authorId overlap between train ({len(train_creators):,} "
        f"creators) and validation ({len(val_creators):,} creators).")

    X_train_raw = df.loc[train_idx, feature_cols]
    X_val_raw = df.loc[val_idx, feature_cols]
    y_train = df.loc[train_idx, target_col]
    y_val = df.loc[val_idx, target_col]

    n_total = len(X_train_raw) + len(X_val_raw)
    log(f"Train: {len(X_train_raw):,} rows ({len(X_train_raw)/n_total*100:.1f}%) | "
        f"Val: {len(X_val_raw):,} rows ({len(X_val_raw)/n_total*100:.1f}%)")
    log("NOTE: split proportions are a byproduct of grouping by authorId "
        "under GroupKFold(n_splits=5), not an exact 80/20 stratified split "
        "as in the Phase 4 baseline -- reported here explicitly rather "
        "than forced to match.")

    # --- LightGBM (primary) ---
    X_train_lgb, category_levels = prepare_features_for_lgb(X_train_raw)
    X_val_lgb = prepare_features_for_lgb(X_val_raw, category_levels=category_levels)

    lgb_model = lgb.LGBMRegressor(**LGB_PARAMS)
    lgb_model.fit(
        X_train_lgb, y_train,
        eval_set=[(X_val_lgb, y_val)],
        eval_metric="mae",
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )
    lgb_pred = lgb_model.predict(X_val_lgb)

    lgb_metrics = {
        "R2": r2_score(y_val, lgb_pred),
        "MAE": mean_absolute_error(y_val, lgb_pred),
        "Spearman": spearmanr(y_val, lgb_pred).correlation,
    }
    log(f"LightGBM  -> R2={lgb_metrics['R2']:.4f}  MAE={lgb_metrics['MAE']:.4f}  "
        f"Spearman={lgb_metrics['Spearman']:.4f}")

    # --- Random Forest (baseline, metrics only) ---
    X_train_rf, rf_encoders = prepare_features_for_rf(X_train_raw, fit=True)
    X_val_rf, _ = prepare_features_for_rf(X_val_raw, fitted_encoders=rf_encoders, fit=False)

    rf_model = RandomForestRegressor(**RF_PARAMS)
    rf_model.fit(X_train_rf, y_train)
    rf_pred = rf_model.predict(X_val_rf)

    rf_metrics = {
        "R2": r2_score(y_val, rf_pred),
        "MAE": mean_absolute_error(y_val, rf_pred),
        "Spearman": spearmanr(y_val, rf_pred).correlation,
    }
    log(f"RandomForest -> R2={rf_metrics['R2']:.4f}  MAE={rf_metrics['MAE']:.4f}  "
        f"Spearman={rf_metrics['Spearman']:.4f}")

    # --- SHAP (LightGBM only, fixed-seed subsample of validation, same as Phase 4) ---
    shap_n = min(SHAP_SAMPLE_SIZE, len(X_val_lgb))
    shap_sample_idx = X_val_lgb.sample(n=shap_n, random_state=RANDOM_STATE).index
    X_shap = X_val_lgb.loc[shap_sample_idx]

    explainer = shap.TreeExplainer(lgb_model)
    shap_values = explainer.shap_values(X_shap)

    individual_importance = pd.DataFrame({
        "feature": X_shap.columns,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        "mean_shap": shap_values.mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    individual_importance["rank"] = individual_importance.index + 1
    individual_importance["direction"] = np.where(
        individual_importance["mean_shap"] > 0, "positive",
        np.where(individual_importance["mean_shap"] < 0, "negative", "neutral")
    )

    elapsed = time.time() - t0
    log(f"Experiment {exp_name} completed in {elapsed:.1f}s "
        f"(SHAP computed on {shap_n:,} validation samples)")

    return {
        "exp_name": exp_name,
        "n_features": len(feature_cols),
        "n_train": len(X_train_raw),
        "n_val": len(X_val_raw),
        "n_train_creators": len(train_creators),
        "n_val_creators": len(val_creators),
        "lgb_metrics": lgb_metrics,
        "rf_metrics": rf_metrics,
        "individual_importance": individual_importance,
        "elapsed_sec": elapsed,
        "feature_cols": feature_cols,
    }


def grouped_shap_from_result(result, groups):
    """Identical aggregation logic to phase4_analysis.py's
    grouped_shap_from_result: sums mean_abs_shap per feature group and
    reports pct_of_total_shap plus net signed direction."""
    detail = result["individual_importance"].set_index("feature")
    imp = detail["mean_abs_shap"]
    signed = detail["mean_shap"]
    rows = []
    total = imp.sum()
    for gname, gcols in groups.items():
        present = [c for c in gcols if c in imp.index]
        group_shap_sum = imp.reindex(present).sum() if present else 0.0
        group_signed_sum = signed.reindex(present).sum() if present else 0.0
        rows.append({
            "experiment": result["exp_name"],
            "feature_group": gname,
            "n_features_in_group": len(present),
            "sum_mean_abs_shap": group_shap_sum,
            "pct_of_total_shap": round(group_shap_sum / total * 100, 2) if total > 0 else 0.0,
            "net_mean_shap_direction": group_signed_sum,
        })
    return pd.DataFrame(rows)


# ===========================================================================
# BASELINE LOADER (reads existing Phase 4 outputs; never writes to them)
# ===========================================================================
def load_phase4_m4_baseline():
    """
    Attempts to read the real M4 baseline numbers from the existing Phase 4
    output CSVs (metric_comparison_table.csv, grouped_shap_results.csv).
    Falls back to hardcoded, previously recorded values ONLY if those files
    are not found, and clearly flags the fallback in the log and in the
    output CSV itself (a 'source' column marks 'phase4_csv' vs
    'fallback_recorded').
    """
    metrics = {}
    grouped_shap = {}
    source = "phase4_csv"

    if PHASE4_METRIC_TABLE_PATH.exists():
        mt = pd.read_csv(PHASE4_METRIC_TABLE_PATH)
        m4_rows = mt[mt["experiment"] == "M4_FullMultimodal"]
        if len(m4_rows) > 0:
            for _, row in m4_rows.iterrows():
                metrics[row["model"]] = {
                    "R2": row["R2"], "MAE": row["MAE"], "Spearman": row["Spearman"]
                }
            log(f"Loaded real Phase 4 M4 baseline metrics from "
                f"{PHASE4_METRIC_TABLE_PATH}")
        else:
            log(f"WARNING: {PHASE4_METRIC_TABLE_PATH} found but no "
                f"'M4_FullMultimodal' rows present.")
    if not metrics:
        metrics = FALLBACK_M4_BASELINE_METRICS
        source = "fallback_recorded"
        log("WARNING: Phase 4 metric_comparison_table.csv not found or unusable. "
            "Falling back to previously recorded M4 baseline metrics "
            "(R2=0.6008 LightGBM). This is flagged, not silently substituted.")

    if PHASE4_GROUPED_SHAP_PATH.exists():
        gs = pd.read_csv(PHASE4_GROUPED_SHAP_PATH)
        m4_shap = gs[gs["experiment"] == "M4_FullMultimodal"]
        if len(m4_shap) > 0:
            for _, row in m4_shap.iterrows():
                gname = row["feature_group"]
                grouped_shap[gname] = row["pct_of_total_shap"]
            log(f"Loaded real Phase 4 M4 baseline grouped SHAP from "
                f"{PHASE4_GROUPED_SHAP_PATH}")
        else:
            log(f"WARNING: {PHASE4_GROUPED_SHAP_PATH} found but no "
                f"'M4_FullMultimodal' rows present.")
    if not grouped_shap:
        grouped_shap = FALLBACK_M4_BASELINE_GROUPED_SHAP
        if source == "phase4_csv":
            source = "fallback_recorded"
        log("WARNING: Phase 4 grouped_shap_results.csv not found or unusable. "
            "Falling back to previously recorded grouped SHAP shares "
            "(Group 4=59.08%). This is flagged, not silently substituted.")

    return metrics, grouped_shap, source


# ===========================================================================
# MAIN
# ===========================================================================
def main():
    log("=== PHASE 5: CREATOR-DISJOINT VALIDATION START ===")
    log("This script does NOT modify phase4_analysis.py or any Phase 4 "
        "output. All outputs are written to ./phase5_outputs only.")
    log(f"Random seed: {RANDOM_STATE} | SHAP sample size: {SHAP_SAMPLE_SIZE} | "
        f"GroupKFold splits: {N_SPLITS}")

    df, feature_dict_lookup = load_data()
    groups = get_group_feature_lists(df, feature_dict_lookup)

    # Build the M4 (full multimodal) feature set -- identical construction
    # to phase4_analysis.py's main(): Group 1 + Group 2 (minus leakage-
    # flagged cols) + Group 3 + Group 4.
    m2_features_no_leak = [c for c in groups["Group 2"] if c not in LEAKAGE_FLAGGED_COLS]
    m4_features = groups["Group 1"] + m2_features_no_leak + groups["Group 3"] + groups["Group 4"]
    log(f"M4-CG (creator-disjoint) feature set: {len(m4_features)} features "
        f"(leakage-flagged fields excluded, consistent with Phase 4 primary M4)")

    # -----------------------------------------------------------------
    # Run M4 under creator-disjoint (grouped) split
    # -----------------------------------------------------------------
    result_cg = run_creator_grouped_experiment(
        "M4-CG_CreatorDisjoint", df, m4_features
    )

    # -----------------------------------------------------------------
    # Load Phase 4 M4 baseline (video-level split) for comparison
    # -----------------------------------------------------------------
    baseline_metrics, baseline_grouped_shap, baseline_source = load_phase4_m4_baseline()

    # -----------------------------------------------------------------
    # Output 1: Metric comparison (M4 baseline vs M4-CG)
    # -----------------------------------------------------------------
    metric_rows = []
    for model_name in ["LightGBM", "RandomForest"]:
        if model_name in baseline_metrics:
            metric_rows.append({
                "experiment": "M4_baseline_video_split",
                "model": model_name,
                "split_strategy": "video-level, stratified by commerceUser + Viral Score quintile",
                "n_train": None, "n_val": None,
                "R2": baseline_metrics[model_name]["R2"],
                "MAE": baseline_metrics[model_name]["MAE"],
                "Spearman": baseline_metrics[model_name]["Spearman"],
                "baseline_source": baseline_source,
            })
        cg_metrics = result_cg["lgb_metrics"] if model_name == "LightGBM" else result_cg["rf_metrics"]
        metric_rows.append({
            "experiment": "M4-CG_creator_disjoint",
            "model": model_name,
            "split_strategy": f"GroupKFold(n_splits={N_SPLITS}) grouped by authorId, fold 0 held out",
            "n_train": result_cg["n_train"], "n_val": result_cg["n_val"],
            "R2": round(cg_metrics["R2"], 4),
            "MAE": round(cg_metrics["MAE"], 4),
            "Spearman": round(cg_metrics["Spearman"], 4),
            "baseline_source": "this_run",
        })
    metric_comparison = pd.DataFrame(metric_rows)
    metric_comparison.to_csv(OUTPUT_DIR / "phase5_metric_comparison.csv", index=False)
    log("Wrote phase5_metric_comparison.csv")

    # -----------------------------------------------------------------
    # Output 2: Grouped SHAP comparison (M4 baseline vs M4-CG)
    # -----------------------------------------------------------------
    cg_grouped_shap = grouped_shap_from_result(result_cg, groups)
    cg_grouped_shap["source"] = "this_run"

    baseline_rows = []
    for gname, pct in baseline_grouped_shap.items():
        baseline_rows.append({
            "experiment": "M4_baseline_video_split",
            "feature_group": gname,
            "n_features_in_group": None,
            "sum_mean_abs_shap": None,
            "pct_of_total_shap": pct,
            "net_mean_shap_direction": None,
            "source": baseline_source,
        })
    baseline_grouped_shap_df = pd.DataFrame(baseline_rows)

    grouped_shap_comparison = pd.concat(
        [baseline_grouped_shap_df, cg_grouped_shap], ignore_index=True
    )
    grouped_shap_comparison.to_csv(
        OUTPUT_DIR / "phase5_grouped_shap_comparison.csv", index=False)
    log("Wrote phase5_grouped_shap_comparison.csv")

    # -----------------------------------------------------------------
    # Output 3: Individual SHAP top-30 (creator-disjoint run only, for
    # inspection alongside the group-level summary above)
    # -----------------------------------------------------------------
    top30 = result_cg["individual_importance"].head(30).copy()
    top30["experiment"] = result_cg["exp_name"]
    top30 = top30[["experiment", "rank", "feature", "mean_abs_shap", "mean_shap", "direction"]]
    top30.to_csv(OUTPUT_DIR / "phase5_individual_shap_top30.csv", index=False)
    log("Wrote phase5_individual_shap_top30.csv")

    # -----------------------------------------------------------------
    # Output 4: Explicit rank-stability check
    # -----------------------------------------------------------------
    # Normalize group names between the two sources (baseline CSV may use
    # "Group 1".."Group 4" already, matching this script's own keys).
    baseline_pct = {k: v for k, v in baseline_grouped_shap.items()}
    cg_pct = dict(zip(cg_grouped_shap["feature_group"], cg_grouped_shap["pct_of_total_shap"]))

    rank_rows = []
    for gname in ["Group 1", "Group 2", "Group 3", "Group 4"]:
        rank_rows.append({
            "feature_group": gname,
            "pct_shap_baseline_video_split": baseline_pct.get(gname),
            "pct_shap_creator_disjoint": cg_pct.get(gname),
        })
    rank_df = pd.DataFrame(rank_rows)
    rank_df["rank_baseline"] = rank_df["pct_shap_baseline_video_split"].rank(ascending=False).astype("Int64")
    rank_df["rank_creator_disjoint"] = rank_df["pct_shap_creator_disjoint"].rank(ascending=False).astype("Int64")
    rank_df["rank_changed"] = rank_df["rank_baseline"] != rank_df["rank_creator_disjoint"]
    rank_df.to_csv(OUTPUT_DIR / "phase5_rank_stability_check.csv", index=False)
    log("Wrote phase5_rank_stability_check.csv")

    rank_stable = not rank_df["rank_changed"].any()
    log(f"\nRANK STABILITY RESULT: feature-group SHAP-share rank order is "
        f"{'STABLE' if rank_stable else 'NOT STABLE'} between the video-level "
        f"baseline split and the creator-disjoint split.")
    if not rank_stable:
        changed = rank_df[rank_df["rank_changed"]]["feature_group"].tolist()
        log(f"Groups whose rank changed: {changed}")

    r2_baseline_lgb = baseline_metrics.get("LightGBM", {}).get("R2")
    r2_cg_lgb = result_cg["lgb_metrics"]["R2"]
    if r2_baseline_lgb is not None:
        r2_drop = r2_baseline_lgb - r2_cg_lgb
        log(f"LightGBM R2: baseline (video split) = {r2_baseline_lgb:.4f}, "
            f"creator-disjoint = {r2_cg_lgb:.4f} (drop = {r2_drop:.4f}). "
            f"Per the Upgrade Plan's success condition, a reasonable, "
            f"non-collapsing decrease alongside a stable group rank order "
            f"is consistent with the interpretation that Group 4's "
            f"association with Viral Score generalizes beyond memorizing "
            f"individual creators' broadcast feature vectors -- this is a "
            f"descriptive comparison, not a formal statistical test of "
            f"generalization.")

    # -----------------------------------------------------------------
    # Config snapshot + training log
    # -----------------------------------------------------------------
    config_snapshot = {
        "random_state": RANDOM_STATE,
        "shap_sample_size": SHAP_SAMPLE_SIZE,
        "n_splits_groupkfold": N_SPLITS,
        "group_col": "authorId",
        "lgb_params": LGB_PARAMS,
        "rf_params": RF_PARAMS,
        "leakage_flagged_cols": LEAKAGE_FLAGGED_COLS,
        "n_features_m4": len(m4_features),
        "n_train_creators": result_cg["n_train_creators"],
        "n_val_creators": result_cg["n_val_creators"],
        "baseline_source": baseline_source,
    }
    with open(OUTPUT_DIR / "phase5_config_snapshot.json", "w") as f:
        json.dump(config_snapshot, f, indent=2, default=str)
    log("Wrote phase5_config_snapshot.json")

    log("\n=== PHASE 5 PIPELINE COMPLETE ===")
    log(f"All outputs written to: {OUTPUT_DIR.resolve()}")
    log("")
    log("INTERPRETATION REMINDER: as in Phase 4, R2/MAE/Spearman here certify "
        "model fit for explanation purposes, not prediction-benchmark "
        "performance. Findings are reported as statistical association, "
        "never causal claims. This experiment is a robustness / "
        "generalization check on the existing M4 result -- it does not "
        "replace, and is not merged into, the primary Phase 4 M1-M4 "
        "results.")
    log("Analysis complete.")

    with open(OUTPUT_DIR / "phase5_training_log.txt", "w") as f:
        f.write("\n".join(LOG_LINES))
    print(f"[PHASE5] Wrote phase5_training_log.txt (final, {len(LOG_LINES)} lines)")


if __name__ == "__main__":
    main()
