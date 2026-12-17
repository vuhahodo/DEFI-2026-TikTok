"""Estimate the change in model performance after removing each feature group."""

import pandas as pd
import numpy as np
from pathlib import Path
import json
import time
import warnings

import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import spearmanr
import shap

warnings.filterwarnings("ignore")

# ===========================================================================
# CONFIG (mirrors phase4_analysis.py exactly; same paths as Phase 5's
# real, confirmed project layout)
# ===========================================================================

DATASET_PATH = Path("TIDES_Phase3/phase3_outputs/analytical_dataset_video_level.parquet")
FEATURE_DICT_PATH = Path("TIDES_Phase3/phase3_outputs/feature_dictionary.csv")

# Existing Phase 4 outputs, used ONLY to read in the M4_Full baseline
# numbers for side-by-side comparison. Phase 4 files are never written to
# or modified by this script.
PHASE4_OUTPUT_DIR = Path("TIDES_Phase4/phase4_outputs")
PHASE4_METRIC_TABLE_PATH = PHASE4_OUTPUT_DIR / "metric_comparison_table.csv"
PHASE4_GROUPED_SHAP_PATH = PHASE4_OUTPUT_DIR / "grouped_shap_results.csv"

OUTPUT_DIR = Path("./phase6_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
SHAP_SAMPLE_SIZE = 5000
N_JOBS = 4

LEAKAGE_FLAGGED_COLS = ["total_likes_LEAKAGE_FLAGGED", "videos_liked_LEAKAGE_FLAGGED"]

# Identical to phase4_analysis.py / phase5_creator_grouped_validation.py --
# NOT re-tuned for this experiment, so any difference in results is
# attributable to feature-group composition, not to a different model
# configuration.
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

# Baseline values from Phase 4. Used only if the real Phase 4 CSVs are not found on
# disk at runtime -- clearly flagged in the output and log, never silently
# substituted.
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
    line = f"[PHASE6] {msg}"
    print(line)
    LOG_LINES.append(line)


# ===========================================================================
# GROUP DEFINITIONS (identical logic to phase4_analysis.py / phase5)
# ===========================================================================
def classify_feature_group(col, feature_dict_lookup):
    """Identical to phase4_analysis.py's classify_feature_group. Kept as a
    literal copy (not an import) so this script has zero dependency on
    phase4_analysis.py or phase5_creator_grouped_validation.py and cannot
    accidentally trigger any of their code paths or side effects."""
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
            f"same real Phase 3 output used by phase4_analysis.py and "
            f"phase5_creator_grouped_validation.py."
        )
    df = pd.read_parquet(DATASET_PATH)
    log(f"Loaded analytical dataset: {df.shape[0]:,} rows x {df.shape[1]} columns")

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
# CATEGORICAL / DTYPE PREP (identical logic to phase4_analysis.py / phase5)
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
# SINGLE EXPERIMENT RUNNER (same split convention as phase4_analysis.py:
# row-level train_test_split, stratified by commerceUser + Viral Score
# quintile -- deliberately NOT Phase 5's creator-disjoint split, since this
# experiment isolates feature-group composition as the only variable)
# ===========================================================================
def run_experiment(exp_name, df, feature_cols, target_col="viral_score",
                    stratify_col="commerceUser"):
    log(f"\n{'='*70}\nEXPERIMENT: {exp_name}  ({len(feature_cols)} features)\n{'='*70}")
    t0 = time.time()

    data = df[feature_cols + [target_col]].copy()
    if stratify_col in df.columns:
        data["_strat"] = df[stratify_col].astype(str) + "_" + \
            pd.qcut(df[target_col], q=5, labels=False, duplicates="drop").astype(str)
    else:
        data["_strat"] = pd.qcut(df[target_col], q=5, labels=False, duplicates="drop")

    train_idx, val_idx = train_test_split(
        data.index, test_size=TEST_SIZE, random_state=RANDOM_STATE,
        stratify=data["_strat"]
    )
    X_train_raw = df.loc[train_idx, feature_cols]
    X_val_raw = df.loc[val_idx, feature_cols]
    y_train = df.loc[train_idx, target_col]
    y_val = df.loc[val_idx, target_col]

    log(f"Train: {len(X_train_raw):,} rows | Val: {len(X_val_raw):,} rows")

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

    # --- SHAP (LightGBM only, fixed-seed subsample of validation, same as
    #     Phase 4 / Phase 5) ---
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
        "lgb_metrics": lgb_metrics,
        "rf_metrics": rf_metrics,
        "individual_importance": individual_importance,
        "elapsed_sec": elapsed,
        "feature_cols": feature_cols,
    }


def grouped_shap_from_result(result, groups):
    """Identical aggregation logic to phase4_analysis.py's
    grouped_shap_from_result: sums mean_abs_shap per feature group and
    reports pct_of_total_shap plus net signed direction. `groups` here may
    be a subset dict (e.g. only the 3 remaining groups in an ablation
    model) -- percentages are always relative to the total SHAP mass of
    whatever features are actually present in that model."""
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
    """Same pattern as phase5_creator_grouped_validation.py: read the real
    M4 baseline from Phase 4's own CSV outputs when available; fall back to
    hardcoded, previously recorded values only if those files are missing, and
    flag the fallback explicitly rather than silently substituting."""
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
    log("=== PHASE 6: FEATURE-GROUP ABLATION STUDY START ===")
    log("This script does NOT modify phase4_analysis.py or "
        "phase5_creator_grouped_validation.py, or any of their outputs. "
        "All outputs are written to ./phase6_outputs only.")
    log(f"Random seed: {RANDOM_STATE} | SHAP sample size: {SHAP_SAMPLE_SIZE} | "
        f"Split: row-level train_test_split, stratified by commerceUser + "
        f"Viral Score quintile (same convention as Phase 4's M4 baseline)")

    df, feature_dict_lookup = load_data()
    groups = get_group_feature_lists(df, feature_dict_lookup)

    # M2/M3/M4 feature-set construction identical to phase4_analysis.py's
    # main(): Group 2 excludes leakage-flagged columns by default.
    group1 = groups["Group 1"]
    group2_no_leak = [c for c in groups["Group 2"] if c not in LEAKAGE_FLAGGED_COLS]
    group3 = groups["Group 3"]
    group4 = groups["Group 4"]

    m4_full_features = group1 + group2_no_leak + group3 + group4
    log(f"M4_Full feature set: {len(m4_full_features)} features "
        f"(G1={len(group1)}, G2={len(group2_no_leak)}, G3={len(group3)}, "
        f"G4={len(group4)}; leakage-flagged fields excluded, consistent "
        f"with Phase 4 primary M4)")

    # -----------------------------------------------------------------
    # Five independent experiments: M4_Full baseline + 4 leave-one-
    # group-out (LOGO) ablations
    # -----------------------------------------------------------------
    experiment_specs = {
        "M4_Full": {
            "features": group1 + group2_no_leak + group3 + group4,
            "removed_group": None,
        },
        "M4-G4": {
            "features": group1 + group2_no_leak + group3,
            "removed_group": "Group 4",
        },
        "M4-G3": {
            "features": group1 + group2_no_leak + group4,
            "removed_group": "Group 3",
        },
        "M4-G2": {
            "features": group1 + group3 + group4,
            "removed_group": "Group 2",
        },
        "M4-G1": {
            "features": group2_no_leak + group3 + group4,
            "removed_group": "Group 1",
        },
    }

    results = {}
    for exp_name, spec in experiment_specs.items():
        results[exp_name] = run_experiment(exp_name, df, spec["features"])
        results[exp_name]["removed_group"] = spec["removed_group"]

    # -----------------------------------------------------------------
    # Load Phase 4's real M4 baseline (for cross-check / fallback source
    # transparency only -- this run's own M4_Full result, computed above
    # under identical config, is the primary comparison point for the
    # ablation deltas, since it guarantees an apples-to-apples run with
    # the exact same code path as the ablation models).
    # -----------------------------------------------------------------
    phase4_baseline_metrics, phase4_baseline_grouped_shap, baseline_source = \
        load_phase4_m4_baseline()

    this_run_m4_lgb = results["M4_Full"]["lgb_metrics"]
    this_run_m4_rf = results["M4_Full"]["rf_metrics"]
    if baseline_source == "phase4_csv":
        cross_check_diff = abs(this_run_m4_lgb["R2"] - phase4_baseline_metrics["LightGBM"]["R2"])
        log(f"Cross-check: this run's own M4_Full LightGBM R2 "
            f"({this_run_m4_lgb['R2']:.4f}) vs. real Phase 4 M4 baseline "
            f"R2 ({phase4_baseline_metrics['LightGBM']['R2']:.4f}) -- "
            f"difference = {cross_check_diff:.4f}. A small difference is "
            f"expected (independent re-run, same config); a large "
            f"difference would warrant investigation before trusting "
            f"delta_R2 values below.")
    else:
        log("NOTE: Phase 4 CSVs not found -- ablation deltas below use "
            "THIS RUN's own M4_Full result as the baseline (guaranteed "
            "apples-to-apples), not the fallback values, which "
            "are shown only for cross-check context where available.")

    # -----------------------------------------------------------------
    # MAIN OUTPUT 1: Ablation metrics table
    # -----------------------------------------------------------------
    metric_rows = []
    for exp_name, res in results.items():
        for model_name, m in [("LightGBM", res["lgb_metrics"]),
                               ("RandomForest", res["rf_metrics"])]:
            baseline_m = results["M4_Full"]["lgb_metrics"] if model_name == "LightGBM" \
                else results["M4_Full"]["rf_metrics"]
            metric_rows.append({
                "experiment": exp_name,
                "removed_group": res["removed_group"] if res["removed_group"] else "(none - full model)",
                "model": model_name,
                "n_features": res["n_features"],
                "n_train": res["n_train"],
                "n_val": res["n_val"],
                "R2": round(m["R2"], 4),
                "MAE": round(m["MAE"], 4),
                "Spearman": round(m["Spearman"], 4),
                "delta_R2_vs_M4": round(m["R2"] - baseline_m["R2"], 4),
                "delta_Spearman_vs_M4": round(m["Spearman"] - baseline_m["Spearman"], 4),
            })
    ablation_metrics = pd.DataFrame(metric_rows)
    ablation_metrics.to_csv(OUTPUT_DIR / "phase6_ablation_metrics.csv", index=False)
    log("Wrote phase6_ablation_metrics.csv (MAIN OUTPUT 1)")

    # -----------------------------------------------------------------
    # MAIN OUTPUT 2: SHAP redistribution among remaining groups
    # -----------------------------------------------------------------
    # M4_Full's own grouped SHAP (this run), for the "before" side of the
    # redistribution comparison -- uses this run's own M4_Full SHAP result
    # (not the Phase 4 CSV) so the comparison is apples-to-apples with the
    # ablation models' SHAP, which were computed by this same script.
    all_groups_dict = {"Group 1": group1, "Group 2": group2_no_leak,
                        "Group 3": group3, "Group 4": group4}
    m4_full_grouped_shap = grouped_shap_from_result(results["M4_Full"], all_groups_dict)
    m4_full_shap_pct = dict(zip(m4_full_grouped_shap["feature_group"],
                                 m4_full_grouped_shap["pct_of_total_shap"]))

    redistribution_rows = []
    group_lookup = {"Group 1": group1, "Group 2": group2_no_leak,
                     "Group 3": group3, "Group 4": group4}
    for exp_name in ["M4-G4", "M4-G3", "M4-G2", "M4-G1"]:
        removed = results[exp_name]["removed_group"]
        remaining_groups = {g: cols for g, cols in group_lookup.items() if g != removed}
        ablation_grouped_shap = grouped_shap_from_result(results[exp_name], remaining_groups)
        for _, row in ablation_grouped_shap.iterrows():
            gname = row["feature_group"]
            redistribution_rows.append({
                "ablation_experiment": exp_name,
                "removed_group": removed,
                "remaining_feature_group": gname,
                "pct_shap_in_M4_Full_baseline": m4_full_shap_pct.get(gname),
                "pct_shap_in_ablation_model": row["pct_of_total_shap"],
                "shap_pct_shift": round(
                    row["pct_of_total_shap"] - m4_full_shap_pct.get(gname, 0.0), 2
                ),
            })
    shap_redistribution = pd.DataFrame(redistribution_rows)
    shap_redistribution.to_csv(OUTPUT_DIR / "phase6_shap_redistribution.csv", index=False)
    log("Wrote phase6_shap_redistribution.csv (MAIN OUTPUT 2)")

    # -----------------------------------------------------------------
    # SECONDARY / SUPPORTING ANALYSIS ONLY: feature-count normalized
    # delta R2. Explicitly NOT the headline conclusion of this experiment
    # -- reported as one supporting lens among several, per instruction.
    # -----------------------------------------------------------------
    n_total_m4_features = len(m4_full_features)
    normalized_rows = []
    for exp_name in ["M4-G4", "M4-G3", "M4-G2", "M4-G1"]:
        removed = results[exp_name]["removed_group"]
        n_removed = len(group_lookup[removed])
        feature_share = n_removed / n_total_m4_features
        lgb_delta_r2 = results[exp_name]["lgb_metrics"]["R2"] - results["M4_Full"]["lgb_metrics"]["R2"]
        # Normalized delta: how much R2 was lost per unit of feature-count
        # share removed. A magnitude much larger than the average across
        # groups suggests the removed group's contribution is
        # disproportionate to its size; a magnitude in line with the
        # average is consistent with degradation simply scaling with
        # feature count. This is a descriptive ratio, not a formal
        # statistical test.
        normalized_delta = lgb_delta_r2 / feature_share if feature_share > 0 else np.nan
        normalized_rows.append({
            "ablation_experiment": exp_name,
            "removed_group": removed,
            "n_features_removed": n_removed,
            "feature_count_share_of_M4_Full": round(feature_share, 4),
            "raw_delta_R2_LightGBM": round(lgb_delta_r2, 4),
            "delta_R2_normalized_by_feature_share": round(normalized_delta, 4)
            if not np.isnan(normalized_delta) else None,
        })
    normalized_df = pd.DataFrame(normalized_rows)
    normalized_df.to_csv(OUTPUT_DIR / "phase6_normalized_delta_r2.csv", index=False)
    log("Wrote phase6_normalized_delta_r2.csv (SECONDARY / SUPPORTING analysis "
        "only -- not the headline conclusion of this experiment)")

    # -----------------------------------------------------------------
    # Individual SHAP top-20 per ablation model (inspection aid)
    # -----------------------------------------------------------------
    top20_frames = []
    for exp_name in ["M4_Full", "M4-G4", "M4-G3", "M4-G2", "M4-G1"]:
        top = results[exp_name]["individual_importance"].head(20).copy()
        top["experiment"] = exp_name
        top20_frames.append(top)
    individual_top20 = pd.concat(top20_frames, ignore_index=True)
    individual_top20 = individual_top20[
        ["experiment", "rank", "feature", "mean_abs_shap", "mean_shap", "direction"]
    ]
    individual_top20.to_csv(OUTPUT_DIR / "phase6_individual_shap_top20.csv", index=False)
    log("Wrote phase6_individual_shap_top20.csv")

    # -----------------------------------------------------------------
    # Log a plain-language summary of the disproportionality picture,
    # framed descriptively (association-based language only)
    # -----------------------------------------------------------------
    log("\n" + "="*70 + "\nSUMMARY: DISPROPORTIONALITY CHECK (descriptive)\n" + "="*70)
    for _, row in normalized_df.iterrows():
        log(f"{row['ablation_experiment']} (removed {row['removed_group']}, "
            f"{row['n_features_removed']} features, "
            f"{row['feature_count_share_of_M4_Full']*100:.1f}% of M4_Full features): "
            f"raw delta R2 = {row['raw_delta_R2_LightGBM']:.4f}, "
            f"normalized by feature share = {row['delta_R2_normalized_by_feature_share']:.4f}")
    log("\nA normalized value for Group 4 that is substantially larger in "
        "magnitude than the other three groups' normalized values would be "
        "consistent with the interpretation that Group 4's explanatory "
        "contribution is disproportionate to its feature count, i.e. not "
        "solely a byproduct of containing more features. This is a "
        "descriptive comparison across four data points, not a formal "
        "hypothesis test, and should be reported alongside the SHAP "
        "redistribution table (the main output) rather than in place of it.")

    # -----------------------------------------------------------------
    # Config snapshot + training log
    # -----------------------------------------------------------------
    config_snapshot = {
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "shap_sample_size": SHAP_SAMPLE_SIZE,
        "split_strategy": "row-level train_test_split, stratified by "
                           "commerceUser + Viral Score quintile (same as "
                           "Phase 4 M4 baseline)",
        "lgb_params": LGB_PARAMS,
        "rf_params": RF_PARAMS,
        "leakage_flagged_cols": LEAKAGE_FLAGGED_COLS,
        "n_features_per_experiment": {
            name: res["n_features"] for name, res in results.items()
        },
        "phase4_baseline_source": baseline_source,
    }
    with open(OUTPUT_DIR / "phase6_config_snapshot.json", "w") as f:
        json.dump(config_snapshot, f, indent=2, default=str)
    log("Wrote phase6_config_snapshot.json")

    log("\n=== PHASE 6 PIPELINE COMPLETE ===")
    log(f"All outputs written to: {OUTPUT_DIR.resolve()}")
    log("")
    log("INTERPRETATION REMINDER: as in Phase 4/5, R2/MAE/Spearman here "
        "certify model fit for explanation purposes, not prediction-"
        "benchmark performance. Findings are reported as statistical "
        "association, never causal claims. This experiment is a "
        "robustness / ablation check on the existing M4 result -- it "
        "does not replace, and is not merged into, the primary Phase 4 "
        "M1-M4 results.")
    log("Analysis complete.")

    with open(OUTPUT_DIR / "phase6_training_log.txt", "w") as f:
        f.write("\n".join(LOG_LINES))
    print(f"[PHASE6] Wrote phase6_training_log.txt (final, {len(LOG_LINES)} lines)")


if __name__ == "__main__":
    main()
