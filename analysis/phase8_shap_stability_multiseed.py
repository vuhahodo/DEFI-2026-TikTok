"""Evaluate attribution stability across five random seeds."""

import pandas as pd
import numpy as np
from pathlib import Path
import json
import time
import warnings

import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import spearmanr
import shap

warnings.filterwarnings("ignore")

# ===========================================================================
# CONFIG (mirrors phase4_analysis.py exactly, except seed varies per run)
# ===========================================================================

DATASET_PATH = Path("TIDES_Phase3/phase3_outputs/analytical_dataset_video_level.parquet")
FEATURE_DICT_PATH = Path("TIDES_Phase3/phase3_outputs/feature_dictionary.csv")

OUTPUT_DIR = Path("./phase8_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 456, 789, 999]
TEST_SIZE = 0.20
SHAP_SAMPLE_SIZE = 5000
N_JOBS = 4

LEAKAGE_FLAGGED_COLS = ["total_likes_LEAKAGE_FLAGGED", "videos_liked_LEAKAGE_FLAGGED"]

LOG_LINES = []


def log(msg):
    line = f"[PHASE8] {msg}"
    print(line)
    LOG_LINES.append(line)


def lgb_params_for_seed(seed):
    return dict(
        objective="regression",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=8,
        min_child_samples=30,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=N_JOBS,
        verbosity=-1,
    )


# ===========================================================================
# GROUP DEFINITIONS (identical logic to phase4_analysis.py)
# ===========================================================================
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


def load_data():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATASET_PATH}. This script expects the "
            f"same real Phase 3 output used by phase4_analysis.py."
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


# ===========================================================================
# ONE SEED, ONE M4 RUN
# ===========================================================================
def run_m4_for_seed(seed, df, feature_cols, groups,
                     target_col="viral_score", stratify_col="commerceUser"):
    log(f"\n{'='*70}\nSEED {seed}: M4 full multimodal ({len(feature_cols)} features)\n{'='*70}")
    t0 = time.time()

    data = df[feature_cols + [target_col]].copy()
    if stratify_col in df.columns:
        data["_strat"] = df[stratify_col].astype(str) + "_" + \
            pd.qcut(df[target_col], q=5, labels=False, duplicates="drop").astype(str)
    else:
        data["_strat"] = pd.qcut(df[target_col], q=5, labels=False, duplicates="drop")

    train_idx, val_idx = train_test_split(
        data.index, test_size=TEST_SIZE, random_state=seed,
        stratify=data["_strat"]
    )
    X_train_raw = df.loc[train_idx, feature_cols]
    X_val_raw = df.loc[val_idx, feature_cols]
    y_train = df.loc[train_idx, target_col]
    y_val = df.loc[val_idx, target_col]

    log(f"Train: {len(X_train_raw):,} rows | Val: {len(X_val_raw):,} rows")

    X_train_lgb, category_levels = prepare_features_for_lgb(X_train_raw)
    X_val_lgb = prepare_features_for_lgb(X_val_raw, category_levels=category_levels)

    lgb_model = lgb.LGBMRegressor(**lgb_params_for_seed(seed))
    lgb_model.fit(
        X_train_lgb, y_train,
        eval_set=[(X_val_lgb, y_val)],
        eval_metric="mae",
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )
    lgb_pred = lgb_model.predict(X_val_lgb)

    metrics = {
        "R2": r2_score(y_val, lgb_pred),
        "MAE": mean_absolute_error(y_val, lgb_pred),
        "Spearman": spearmanr(y_val, lgb_pred).correlation,
    }
    log(f"LightGBM -> R2={metrics['R2']:.4f}  MAE={metrics['MAE']:.4f}  "
        f"Spearman={metrics['Spearman']:.4f}")

    shap_n = min(SHAP_SAMPLE_SIZE, len(X_val_lgb))
    shap_sample_idx = X_val_lgb.sample(n=shap_n, random_state=seed).index
    X_shap = X_val_lgb.loc[shap_sample_idx]

    explainer = shap.TreeExplainer(lgb_model)
    shap_values = explainer.shap_values(X_shap)

    individual_importance = pd.DataFrame({
        "feature": X_shap.columns,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        "mean_shap": shap_values.mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    # Grouped SHAP % share for this seed
    imp = individual_importance.set_index("feature")["mean_abs_shap"]
    total = imp.sum()
    group_rows = []
    for gname, gcols in groups.items():
        present = [c for c in gcols if c in imp.index]
        group_sum = imp.reindex(present).sum() if present else 0.0
        group_rows.append({
            "seed": seed,
            "feature_group": gname,
            "n_features_in_group": len(present),
            "sum_mean_abs_shap": group_sum,
            "pct_of_total_shap": round(group_sum / total * 100, 4) if total > 0 else 0.0,
        })
    grouped_shap = pd.DataFrame(group_rows)

    elapsed = time.time() - t0
    log(f"Seed {seed} completed in {elapsed:.1f}s (SHAP on {shap_n:,} val samples)")

    return {
        "seed": seed,
        "n_train": len(X_train_raw),
        "n_val": len(X_val_raw),
        "metrics": metrics,
        "grouped_shap": grouped_shap,
        "elapsed_sec": elapsed,
    }


# ===========================================================================
# MAIN
# ===========================================================================
def main():
    log("=== PHASE 8: SHAP STABILITY (MULTI-SEED) START ===")
    log("This script does NOT modify phase4/5/6/7 outputs. All outputs are "
        "written to ./phase8_outputs only.")
    log(f"Seeds: {SEEDS} | SHAP sample size: {SHAP_SAMPLE_SIZE}")

    df, feature_dict_lookup = load_data()
    groups = get_group_feature_lists(df, feature_dict_lookup)

    m2_features_no_leak = [c for c in groups["Group 2"] if c not in LEAKAGE_FLAGGED_COLS]
    m4_features = groups["Group 1"] + m2_features_no_leak + groups["Group 3"] + groups["Group 4"]
    log(f"M4 feature set: {len(m4_features)} features (leakage-flagged fields excluded, "
        f"consistent with Phase 4 primary M4)")

    per_seed_metrics_rows = []
    per_seed_grouped_shap_frames = []

    for seed in SEEDS:
        result = run_m4_for_seed(seed, df, m4_features, groups)
        per_seed_metrics_rows.append({
            "seed": seed,
            "n_train": result["n_train"],
            "n_val": result["n_val"],
            "R2": round(result["metrics"]["R2"], 4),
            "MAE": round(result["metrics"]["MAE"], 4),
            "Spearman": round(result["metrics"]["Spearman"], 4),
            "elapsed_sec": round(result["elapsed_sec"], 1),
        })
        per_seed_grouped_shap_frames.append(result["grouped_shap"])

    per_seed_metrics = pd.DataFrame(per_seed_metrics_rows)
    per_seed_metrics.to_csv(OUTPUT_DIR / "phase8_per_seed_metrics.csv", index=False)
    log("\nWrote phase8_per_seed_metrics.csv")

    per_seed_grouped_shap = pd.concat(per_seed_grouped_shap_frames, ignore_index=True)
    per_seed_grouped_shap.to_csv(OUTPUT_DIR / "phase8_per_seed_grouped_shap.csv", index=False)
    log("Wrote phase8_per_seed_grouped_shap.csv")

    # -----------------------------------------------------------------
    # Stability summary: mean +/- std SHAP share per group across seeds,
    # plus per-seed rank and a stability flag.
    # -----------------------------------------------------------------
    pivot = per_seed_grouped_shap.pivot(index="seed", columns="feature_group",
                                         values="pct_of_total_shap")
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
            "mean_rank": round(ranks.mean(), 2),
            "rank_per_seed": ",".join(f"{s}:{int(r)}" for s, r in zip(pivot.index, ranks)),
            "rank_stable_across_all_seeds": bool(ranks.nunique() == 1),
        })
    stability_summary = pd.DataFrame(summary_rows)
    stability_summary = stability_summary.sort_values(
        "mean_pct_of_total_shap", ascending=False).reset_index(drop=True)
    stability_summary.to_csv(OUTPUT_DIR / "phase8_shap_stability_summary.csv", index=False)
    log("Wrote phase8_shap_stability_summary.csv")

    log("\n" + "="*70)
    log("SHAP STABILITY SUMMARY (mean +/- std across 5 seeds):")
    for _, row in stability_summary.iterrows():
        log(f"  {row['feature_group']}: {row['mean_pct_of_total_shap']:.2f}% "
            f"+/- {row['std_pct_of_total_shap']:.2f}%  "
            f"(range {row['min_pct_of_total_shap']:.2f}-{row['max_pct_of_total_shap']:.2f}%, "
            f"rank per seed: {row['rank_per_seed']}, "
            f"stable={row['rank_stable_across_all_seeds']})")

    overall_rank_order = stability_summary["feature_group"].tolist()
    fully_stable = bool(stability_summary["rank_stable_across_all_seeds"].all())
    log(f"\nOVERALL RANK ORDER (by mean SHAP share): {' > '.join(overall_rank_order)}")
    log(f"RANK FULLY STABLE ACROSS ALL 5 SEEDS FOR ALL 4 GROUPS: {fully_stable}")
    if not fully_stable:
        unstable = stability_summary[~stability_summary["rank_stable_across_all_seeds"]][
            "feature_group"].tolist()
        log(f"Groups whose per-seed rank was NOT constant across all 5 seeds: {unstable} "
            f"(see rank_per_seed column for exact per-seed ranks; a group can still be "
            f"the dominant group on average while occasionally swapping with its "
            f"immediate neighbor on some seeds).")

    seed42_row = per_seed_metrics[per_seed_metrics["seed"] == 42]
    if len(seed42_row):
        log(f"\nSANITY CHECK: seed=42 R2={seed42_row['R2'].values[0]:.4f} "
            f"(Phase 4 primary M4 baseline R2=0.6008 for reference -- small "
            f"differences, if any, are expected because this script's train/val "
            f"split code path is a literal copy of Phase 4's, not an import, "
            f"so any drift would indicate an unintended implementation "
            f"divergence rather than seed variation).")

    config_snapshot = {
        "seeds": SEEDS,
        "test_size": TEST_SIZE,
        "shap_sample_size": SHAP_SAMPLE_SIZE,
        "leakage_flagged_cols": LEAKAGE_FLAGGED_COLS,
        "n_features_m4": len(m4_features),
        "rank_fully_stable_across_all_seeds": fully_stable,
        "overall_rank_order_by_mean_shap": overall_rank_order,
    }
    with open(OUTPUT_DIR / "phase8_config_snapshot.json", "w") as f:
        json.dump(config_snapshot, f, indent=2, default=str)
    log("Wrote phase8_config_snapshot.json")

    log("\n=== PHASE 8 PIPELINE COMPLETE ===")
    log(f"All outputs written to: {OUTPUT_DIR.resolve()}")
    log("")
    log("INTERPRETATION REMINDER: as in Phase 4-7, R2/MAE/Spearman certify "
        "model fit for explanation purposes, not prediction-benchmark "
        "performance. Findings are reported as statistical association, "
        "never causal claims. This experiment is a robustness / stability "
        "check on the existing M4 SHAP result across resampling -- it does "
        "not replace, and is not merged into, the primary Phase 4 M1-M4 results.")
    log("Analysis complete.")

    with open(OUTPUT_DIR / "phase8_training_log.txt", "w") as f:
        f.write("\n".join(LOG_LINES))
    print(f"[PHASE8] Wrote phase8_training_log.txt (final, {len(LOG_LINES)} lines)")


if __name__ == "__main__":
    main()
