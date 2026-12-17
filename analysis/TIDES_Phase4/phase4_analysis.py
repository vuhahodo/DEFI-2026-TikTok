"""Fit the baseline models and compute global and grouped SHAP values."""

import pandas as pd
import numpy as np
from pathlib import Path
import json
import time
import warnings

import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import spearmanr, mannwhitneyu, kruskal
import shap

warnings.filterwarnings("ignore")

# ===========================================================================
# CONFIG
# ===========================================================================

DATASET_PATH = Path("../TIDES_Phase3/phase3_outputs/analytical_dataset_video_level.parquet")

CREATOR_LEVEL_DATASET_PATH = Path("../TIDES_Phase3/phase3_outputs/analytical_dataset_creator_level.parquet")

FEATURE_DICT_PATH = Path("../TIDES_Phase3/phase3_outputs/feature_dictionary.csv")

OUTPUT_DIR = Path("./phase4_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42
TEST_SIZE = 0.20
SHAP_SAMPLE_SIZE = 5000

# n_jobs is set to a fixed thread count rather than -1 (all cores). At real
# scale (229,946 rows x up to ~140 features after one-hot expansion for RF),
# n_jobs=-1 can cause memory pressure on machines with many cores but modest
# RAM. Adjust upward if your machine has ample RAM and you want faster runs.
N_JOBS = 4

LEAKAGE_FLAGGED_COLS = ["total_likes_LEAKAGE_FLAGGED", "videos_liked_LEAKAGE_FLAGGED"]

# Fixed, modest hyperparameters -- NOT tuned per-experiment, per protocol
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

# Minimum segment size before a comparison (commerce split, commerceCategory
# breakdown) is treated as statistically meaningful. Below this, results are
# still reported but flagged with a low-power caution rather than suppressed.
MIN_SEGMENT_SIZE_FOR_FULL_ANALYSIS = 200

LOG_LINES = []


def log(msg):
    line = f"[PHASE4] {msg}"
    print(line)
    LOG_LINES.append(line)


# ===========================================================================
# commerceCategory NORMALIZATION (v2 fix only — does not alter the original
# commerceCategory column or any pre-existing analysis using it)
# ===========================================================================
# Raw labels that tokenize to the same bag-of-words but mean the same
# category are merged here (e.g. "Sports, Fitness & Outdoors" and
# "Sports/Fitness" both tokenize to overlapping-but-different slugs and
# need an explicit merge; "Shopping/Retail" vs "Shopping & Retail" already
# collapse to the same slug once separators are unified).
COMMERCE_CATEGORY_MERGE_MAP = {
    "sports_fitness_outdoors": "sports_fitness",
    "sports_fitness": "sports_fitness",
    "shopping_retail": "shopping_retail",
    "food_beverage": "food_beverage",
    "others": "other",
    "other": "other",
    "media_entertainment": "media_entertainment",
    "media": "media_entertainment",
    "entertainment": "media_entertainment",
    "art_crafts": "art_crafts",
    "art": "art_crafts",
    "education_training": "education",
    "education": "education",
    "travel_tourism": "travel",
    "travel": "travel",
}


def normalize_commerce_category(raw):
    """Normalize a raw commerceCategory string into a merged, slug-form label.

    Steps: missing-value handling -> lowercase -> strip -> unify separators
    ("/", "&", ",") to whitespace -> collapse to underscore-joined slug ->
    apply the equivalence merge table above for known duplicate categories.
    Returns np.nan for missing/blank/"none" values.
    """
    if pd.isna(raw):
        return np.nan
    s = str(raw).strip().lower()
    if s in ("", "none", "nan"):
        return np.nan
    for sep in ("/", "&", ","):
        s = s.replace(sep, " ")
    tokens = [t for t in s.split() if t]
    if not tokens:
        return np.nan
    slug = "_".join(tokens)
    return COMMERCE_CATEGORY_MERGE_MAP.get(slug, slug)


# ===========================================================================
# GROUP DEFINITIONS (must match Phase 2/3 exactly)
# ===========================================================================
def classify_feature_group(col, feature_dict_lookup):
    """Look up feature group from the Phase 3 feature dictionary; fallback
    to prefix rules if a column isn't found (shouldn't normally happen)."""
    if col in feature_dict_lookup:
        return feature_dict_lookup[col]
    # fallback prefix rules, mirroring Phase 3/3.5 logic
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
        raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}. Run Phase 3 first.")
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
# CATEGORICAL / DTYPE PREP (fit-safe, no leakage across train/val)
# ===========================================================================
def prepare_features_for_lgb(X, category_levels=None):
    """LightGBM handles NaN natively and native categoricals via dtype.
    category_levels: optional dict of {col: CategoricalDtype} captured from
    the training split, applied to validation so category codes match
    exactly (astype('category') independently on two frames can otherwise
    assign different integer codes to the same string labels)."""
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
    """
    Random Forest needs numeric input, no native NaN handling.
    - categorical -> one-hot (fit only on train, applied to val)
    - boolean -> float
    - numeric NaN -> median imputation (fit only on train)
    Returns (X_prepared, fitted_encoders) so val/test use train-fit values.
    """
    X = X.copy()
    if fitted_encoders is None:
        fitted_encoders = {}

    for col in X.columns:
        if X[col].dtype.name == "category" or X[col].dtype == object or \
           pd.api.types.is_string_dtype(X[col]):
            # .astype(str) alone can stay a pandas StringDtype (not numpy
            # object) on newer pandas/pyarrow, which get_dummies below
            # would then silently skip. Force true numpy object dtype.
            X[col] = X[col].astype(str).astype(object)
        elif X[col].dtype.name == "boolean" or X[col].dtype == bool:
            X[col] = X[col].astype(float)

    cat_cols = [c for c in X.columns if X[c].dtype == object]
    if fit:
        X_encoded = pd.get_dummies(X, columns=cat_cols, dummy_na=True)
        fitted_encoders["columns_after_dummies"] = X_encoded.columns.tolist()
    else:
        X_encoded = pd.get_dummies(X, columns=cat_cols, dummy_na=True)
        # align to train-time columns exactly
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
# SINGLE EXPERIMENT RUNNER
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

    # --- SHAP (LightGBM only, on fixed-seed subsample of validation) ---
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
        "lgb_model": lgb_model,
        "rf_model": rf_model,
        "lgb_metrics": lgb_metrics,
        "rf_metrics": rf_metrics,
        "shap_values": shap_values,
        "X_shap": X_shap,
        "individual_importance": individual_importance,
        "elapsed_sec": elapsed,
        "feature_cols": feature_cols,
    }


def grouped_shap_from_result(result, groups):
    """
    Aggregate individual SHAP importance into the 4 feature groups.
    THIS IS THE PRIMARY ANALYSIS OUTPUT of the pipeline, per Phase 4 design:
    the model exists to produce this table (and its per-feature counterpart
    in feature_shap_direction.csv), not to win on prediction metrics.
    """
    detail = result["individual_importance"].set_index("feature")
    imp = detail["mean_abs_shap"]
    signed = detail["mean_shap"]
    rows = []
    total = imp.sum()
    for gname, gcols in groups.items():
        present = [c for c in gcols if c in imp.index]
        group_shap_sum = imp.reindex(present).sum() if present else 0.0
        # net signed direction at the group level: sum of mean_shap across
        # the group's features -- indicates whether the group's features,
        # taken together, push predictions up or down on net (directionally
        # informative, not a formal effect size)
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
# CORRELATION ANALYSIS (model-independent)
# ===========================================================================
def run_correlation_analysis(df, feature_cols, target_col="viral_score"):
    rows = []
    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(df[col]) or df[col].dtype == bool:
            vals = df[col].astype(float)
            mask = vals.notna() & df[target_col].notna()
            if mask.sum() < 30:
                continue
            corr, pval = spearmanr(vals[mask], df.loc[mask, target_col])
            rows.append({
                "feature": col, "spearman_corr": corr, "p_value": pval,
                "n_obs": int(mask.sum()),
            })
    corr_df = pd.DataFrame(rows).sort_values("spearman_corr", key=abs, ascending=False)
    return corr_df


def run_group_comparison_tests(df, target_col="viral_score"):
    """High-viral vs normal-viral group comparison via quartile split."""
    q75 = df[target_col].quantile(0.75)
    q25 = df[target_col].quantile(0.25)
    high = df[df[target_col] >= q75]
    normal = df[df[target_col] <= q25]

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    numeric_cols = [c for c in numeric_cols if c not in
                    ["video_id", "authorId", "viral_score", "views", "likes",
                     "comments", "shares"]]

    rows = []
    for col in numeric_cols:
        h = high[col].dropna()
        n = normal[col].dropna()
        if len(h) < 10 or len(n) < 10:
            continue
        try:
            stat, pval = mannwhitneyu(h, n, alternative="two-sided")
            rows.append({
                "feature": col,
                "n_high": len(h), "n_normal": len(n),
                "median_high": h.median(), "median_normal": n.median(),
                "mannwhitney_U": stat, "p_value": pval,
            })
        except Exception:
            continue
    result = pd.DataFrame(rows).sort_values("p_value")
    return result, len(high), len(normal)


# ===========================================================================
# ROBUSTNESS CHECK 2: CREATOR-LEVEL AGGREGATION
# ===========================================================================
def run_creator_level_robustness_check(creator_level_path, groups,
                                        video_level_grouped_shap,
                                        target_col="viral_score"):
    """
    Repeats the M4-equivalent SHAP + correlation analysis on the separate
    creator-level dataset (analytical_dataset_creator_level.parquet, from
    Phase 3) and compares its grouped-SHAP ranking against the primary
    video-level M4 result. This is a ROBUSTNESS CHECK, not a replacement
    for the video-level analysis -- per Phase 2/3 design, the creator-level
    dataset is never the primary analytical dataset.
    """
    if not creator_level_path.exists():
        log(f"WARNING: creator-level dataset not found at {creator_level_path}. "
            f"Robustness Check 2 skipped.")
        return None

    creator_df = pd.read_parquet(creator_level_path)
    log(f"\nLoaded creator-level robustness dataset: {len(creator_df):,} rows x "
        f"{creator_df.shape[1]} columns")

    if target_col not in creator_df.columns:
        log(f"WARNING: '{target_col}' not found in creator-level dataset — "
            f"Robustness Check 2 skipped.")
        return None

    # Use whichever M4 features (Group1-4, no leakage-flagged cols) are
    # actually present in the creator-level dataset -- it was built by
    # averaging the video-level dataset, so column names should match, but
    # we check explicitly rather than assume.
    m4_features_all = (groups["Group 1"] + groups["Group 2"] +
                        groups["Group 3"] + groups["Group 4"])
    m4_features_all = [c for c in m4_features_all if c not in LEAKAGE_FLAGGED_COLS]
    m4_features_creator = [c for c in m4_features_all if c in creator_df.columns]

    missing = set(m4_features_all) - set(m4_features_creator)
    if missing:
        log(f"NOTE: {len(missing)} M4 features not present in the creator-level "
            f"dataset (expected for non-numeric fields that don't survive "
            f"mean-aggregation, e.g. categorical columns) — proceeding with "
            f"the {len(m4_features_creator)} that are present.")

    if len(creator_df) < 50 or len(m4_features_creator) < 5:
        log("WARNING: creator-level dataset too small to run a meaningful "
            "robustness check. Skipped.")
        return None

    result = run_experiment("Robustness_CreatorLevel_M4", creator_df,
                             m4_features_creator, target_col=target_col,
                             stratify_col=None)

    creator_grouped_shap = grouped_shap_from_result(result, groups)
    creator_grouped_shap.to_csv(
        OUTPUT_DIR / "robustness_creator_level_grouped_shap.csv", index=False)
    log("Wrote robustness_creator_level_grouped_shap.csv")

    creator_corr = run_correlation_analysis(creator_df, m4_features_creator,
                                             target_col=target_col)
    creator_corr.to_csv(
        OUTPUT_DIR / "robustness_creator_level_correlation.csv", index=False)
    log("Wrote robustness_creator_level_correlation.csv")

    # --- Compare video-level vs creator-level grouped SHAP ranking ---
    video_m4 = video_level_grouped_shap[
        video_level_grouped_shap["experiment"] == "M4_FullMultimodal"
    ][["feature_group", "pct_of_total_shap"]].rename(
        columns={"pct_of_total_shap": "pct_of_total_shap_video_level"})
    creator_m4 = creator_grouped_shap[
        ["feature_group", "pct_of_total_shap"]
    ].rename(columns={"pct_of_total_shap": "pct_of_total_shap_creator_level"})

    comparison = video_m4.merge(creator_m4, on="feature_group", how="outer")
    comparison["rank_video_level"] = comparison["pct_of_total_shap_video_level"].rank(
        ascending=False)
    comparison["rank_creator_level"] = comparison["pct_of_total_shap_creator_level"].rank(
        ascending=False)
    comparison["rank_difference"] = (
        comparison["rank_video_level"] - comparison["rank_creator_level"]
    ).abs()

    rank_corr = spearmanr(comparison["rank_video_level"],
                           comparison["rank_creator_level"]).correlation
    comparison["group_ranking_spearman_agreement"] = rank_corr

    comparison.to_csv(
        OUTPUT_DIR / "robustness_video_vs_creator_level_comparison.csv", index=False)
    log(f"Wrote robustness_video_vs_creator_level_comparison.csv "
        f"(rank agreement Spearman={rank_corr:.4f})")

    return {
        "result": result,
        "grouped_shap": creator_grouped_shap,
        "correlation": creator_corr,
        "comparison": comparison,
        "rank_agreement_spearman": rank_corr,
    }


# ===========================================================================
# COMMERCE EXPERIMENT
# ===========================================================================
def run_commerce_experiment(df, all_groups, target_col="viral_score"):
    if "commerceUser" not in df.columns:
        log("WARNING: commerceUser column not found — commerce experiment skipped.")
        return None

    commerce_mask = df["commerceUser"] == True
    n_commerce = int(commerce_mask.sum())
    n_non_commerce = int((~commerce_mask).sum())
    log(f"\nCommerce split sample sizes: commerce={n_commerce:,}, "
        f"non-commerce={n_non_commerce:,} "
        f"({n_commerce/(n_commerce+n_non_commerce)*100:.2f}% commerce)")

    sample_size_report = pd.DataFrame([{
        "segment": "commerce (commerceUser=True)", "n_rows": n_commerce,
    }, {
        "segment": "non-commerce (commerceUser=False)", "n_rows": n_non_commerce,
    }])

    if n_commerce < MIN_SEGMENT_SIZE_FOR_FULL_ANALYSIS or \
       n_non_commerce < MIN_SEGMENT_SIZE_FOR_FULL_ANALYSIS:
        log(f"WARNING: one or both commerce segments are below the "
            f"{MIN_SEGMENT_SIZE_FOR_FULL_ANALYSIS}-row threshold. "
            f"Results should be reported with explicit statistical-power caution.")

    m4_features_no_leak = (
        all_groups["Group 1"] + all_groups["Group 2"] +
        all_groups["Group 3"] + all_groups["Group 4"]
    )
    m4_features_no_leak = [c for c in m4_features_no_leak
                            if c not in LEAKAGE_FLAGGED_COLS]

    df_commerce = df[commerce_mask].reset_index(drop=True)
    df_non_commerce = df[~commerce_mask].reset_index(drop=True)

    result_commerce = run_experiment("Commerce_M4", df_commerce, m4_features_no_leak,
                                      target_col=target_col, stratify_col=None)
    result_non_commerce = run_experiment("NonCommerce_M4", df_non_commerce,
                                          m4_features_no_leak, target_col=target_col,
                                          stratify_col=None)

    # Mann-Whitney U on Viral Score itself between segments
    u_stat, u_pval = mannwhitneyu(
        df.loc[commerce_mask, target_col].dropna(),
        df.loc[~commerce_mask, target_col].dropna(),
        alternative="two-sided"
    )
    viral_score_comparison = pd.DataFrame([{
        "comparison": "Viral Score: commerce vs non-commerce",
        "median_commerce": df.loc[commerce_mask, target_col].median(),
        "median_non_commerce": df.loc[~commerce_mask, target_col].median(),
        "mannwhitney_U": u_stat, "p_value": u_pval,
    }])

    # --- commerceCategory breakdown (within commerce-only subset) ---
    commerce_category_result = None
    if "commerceCategory" in df.columns:
        cat_df = df.loc[commerce_mask, ["commerceCategory", target_col]].dropna()
        cat_counts = cat_df["commerceCategory"].value_counts()
        log(f"\ncommerceCategory sample sizes (within commerce creators):\n"
            f"{cat_counts.to_string()}")

        valid_cats = cat_counts[cat_counts >= 30].index.tolist()
        if len(valid_cats) >= 2:
            groups_for_kw = [cat_df.loc[cat_df["commerceCategory"] == c, target_col].values
                              for c in valid_cats]
            try:
                kw_stat, kw_pval = kruskal(*groups_for_kw)
            except Exception:
                kw_stat, kw_pval = np.nan, np.nan
            commerce_category_result = pd.DataFrame({
                "commerceCategory": valid_cats,
                "n": [len(g) for g in groups_for_kw],
                "median_viral_score": [np.median(g) for g in groups_for_kw],
            })
            commerce_category_result["kruskal_wallis_H"] = kw_stat
            commerce_category_result["kruskal_wallis_p_value"] = kw_pval
            commerce_category_result["note"] = (
                "Categories with n<30 excluded from the Kruskal-Wallis test "
                "(shown separately below if any) to avoid unstable results."
            )
            excluded_cats = cat_counts[cat_counts < 30]
            if len(excluded_cats):
                log(f"commerceCategory categories excluded from KW test "
                    f"(n<30): {excluded_cats.to_dict()}")
        else:
            log("Fewer than 2 commerceCategory groups with n>=30 — "
                "Kruskal-Wallis test skipped, insufficient groups.")

    # --- commerceCategory breakdown v2: normalized/merged categories ---
    # Additive fix only — reruns the same grouping + Kruskal-Wallis logic as
    # above but on a normalized category label, and writes to separate _v2
    # output files so the original (unmerged) results are preserved untouched.
    commerce_category_result_v2 = None
    commerce_category_distribution_v2 = None
    if "commerceCategory" in df.columns:
        cat_df_v2 = df.loc[commerce_mask, ["commerceCategory", target_col]].copy()
        cat_df_v2["commerceCategory_normalized"] = (
            cat_df_v2["commerceCategory"].apply(normalize_commerce_category)
        )
        cat_df_v2 = cat_df_v2.dropna(subset=["commerceCategory_normalized", target_col])

        cat_counts_v2 = cat_df_v2["commerceCategory_normalized"].value_counts()
        commerce_category_distribution_v2 = cat_counts_v2.rename_axis(
            "commerceCategory_normalized").reset_index(name="n")
        log(f"\ncommerceCategory_normalized sample sizes (within commerce creators, "
            f"after merging equivalent labels):\n{cat_counts_v2.to_string()}")

        valid_cats_v2 = cat_counts_v2[cat_counts_v2 >= 30].index.tolist()
        if len(valid_cats_v2) >= 2:
            groups_for_kw_v2 = [
                cat_df_v2.loc[cat_df_v2["commerceCategory_normalized"] == c,
                               target_col].values
                for c in valid_cats_v2
            ]
            try:
                kw_stat_v2, kw_pval_v2 = kruskal(*groups_for_kw_v2)
            except Exception:
                kw_stat_v2, kw_pval_v2 = np.nan, np.nan
            commerce_category_result_v2 = pd.DataFrame({
                "commerceCategory_normalized": valid_cats_v2,
                "n": [len(g) for g in groups_for_kw_v2],
                "median_viral_score": [np.median(g) for g in groups_for_kw_v2],
            })
            commerce_category_result_v2["kruskal_wallis_H"] = kw_stat_v2
            commerce_category_result_v2["kruskal_wallis_p_value"] = kw_pval_v2
            commerce_category_result_v2["note"] = (
                "v2: commerceCategory labels normalized/merged before grouping "
                "(see COMMERCE_CATEGORY_MERGE_MAP). Categories with n<30 after "
                "merging are excluded from the Kruskal-Wallis test."
            )
            excluded_cats_v2 = cat_counts_v2[cat_counts_v2 < 30]
            if len(excluded_cats_v2):
                log(f"commerceCategory_normalized categories excluded from v2 KW "
                    f"test (n<30): {excluded_cats_v2.to_dict()}")
        else:
            log("Fewer than 2 commerceCategory_normalized groups with n>=30 — "
                "v2 Kruskal-Wallis test skipped, insufficient groups.")

    if n_commerce < MIN_SEGMENT_SIZE_FOR_FULL_ANALYSIS or \
       n_non_commerce < MIN_SEGMENT_SIZE_FOR_FULL_ANALYSIS:
        log(f"CAUTION: one or both commerce segments are below the "
            f"{MIN_SEGMENT_SIZE_FOR_FULL_ANALYSIS}-row threshold for full "
            f"confidence — interpret with statistical-power caution.")

    return {
        "sample_size_report": sample_size_report,
        "result_commerce": result_commerce,
        "result_non_commerce": result_non_commerce,
        "viral_score_comparison": viral_score_comparison,
        "commerce_category_result": commerce_category_result,
        "commerce_category_result_v2": commerce_category_result_v2,
        "commerce_category_distribution_v2": commerce_category_distribution_v2,
        "groups_used": m4_features_no_leak,
    }


# ===========================================================================
# MAIN
# ===========================================================================
def main():
    log("=== PHASE 4: TRAINING + SHAP PIPELINE START ===")
    log(f"Random seed: {RANDOM_STATE} | SHAP sample size: {SHAP_SAMPLE_SIZE}")

    df, feature_dict_lookup = load_data()
    groups = get_group_feature_lists(df, feature_dict_lookup)

    # -----------------------------------------------------------------
    # M1 - M4 (primary, leakage-flagged fields EXCLUDED)
    # -----------------------------------------------------------------
    m1_features = groups["Group 1"]
    m2_features = groups["Group 1"] + [c for c in groups["Group 2"]
                                        if c not in LEAKAGE_FLAGGED_COLS]
    m3_features = m2_features + groups["Group 3"]
    m4_features = m3_features + groups["Group 4"]

    experiments = {}
    experiments["M1"] = run_experiment("M1_VideoContentOnly", df, m1_features)
    experiments["M2"] = run_experiment("M2_PlusCreatorInfluence", df, m2_features)
    experiments["M3"] = run_experiment("M3_PlusTextEmotional", df, m3_features)
    experiments["M4"] = run_experiment("M4_FullMultimodal", df, m4_features)

    # -----------------------------------------------------------------
    # Sensitivity: M4 WITH leakage-flagged fields included
    # -----------------------------------------------------------------
    m4_features_with_leak = m4_features + LEAKAGE_FLAGGED_COLS
    experiments["M4_sensitivity_with_leakage_flagged"] = run_experiment(
        "M4_sensitivity_WITH_leakage_flagged", df, m4_features_with_leak
    )

    # -----------------------------------------------------------------
    # Metric comparison table
    # -----------------------------------------------------------------
    metric_rows = []
    for key, res in experiments.items():
        metric_rows.append({
            "experiment": res["exp_name"], "model": "LightGBM",
            "n_features": res["n_features"], "n_train": res["n_train"],
            "n_val": res["n_val"],
            "R2": round(res["lgb_metrics"]["R2"], 4),
            "MAE": round(res["lgb_metrics"]["MAE"], 4),
            "Spearman": round(res["lgb_metrics"]["Spearman"], 4),
            "runtime_sec": round(res["elapsed_sec"], 1),
        })
        metric_rows.append({
            "experiment": res["exp_name"], "model": "RandomForest",
            "n_features": res["n_features"], "n_train": res["n_train"],
            "n_val": res["n_val"],
            "R2": round(res["rf_metrics"]["R2"], 4),
            "MAE": round(res["rf_metrics"]["MAE"], 4),
            "Spearman": round(res["rf_metrics"]["Spearman"], 4),
            "runtime_sec": round(res["elapsed_sec"], 1),
        })
    metric_table = pd.DataFrame(metric_rows)
    metric_table.to_csv(OUTPUT_DIR / "metric_comparison_table.csv", index=False)
    log("\nWrote metric_comparison_table.csv")

    # -----------------------------------------------------------------
    # Grouped SHAP results (M1-M4 primary only; sensitivity reported separately)
    # -----------------------------------------------------------------
    grouped_shap_frames = []
    for key in ["M1", "M2", "M3", "M4"]:
        grouped_shap_frames.append(grouped_shap_from_result(experiments[key], groups))
    grouped_shap_all = pd.concat(grouped_shap_frames, ignore_index=True)
    grouped_shap_all.to_csv(OUTPUT_DIR / "grouped_shap_results.csv", index=False)
    log("Wrote grouped_shap_results.csv")

    # sensitivity grouped SHAP (separate file, includes leakage-flagged group)
    groups_with_leak = dict(groups)
    groups_with_leak["Group 2 (incl. leakage-flagged)"] = groups["Group 2"] + LEAKAGE_FLAGGED_COLS
    sens_grouped = grouped_shap_from_result(
        experiments["M4_sensitivity_with_leakage_flagged"], groups_with_leak)
    sens_grouped.to_csv(OUTPUT_DIR / "grouped_shap_sensitivity_with_leakage_flagged.csv",
                         index=False)
    log("Wrote grouped_shap_sensitivity_with_leakage_flagged.csv")

    # -----------------------------------------------------------------
    # Individual feature importance (top 30 per experiment) — includes
    # mean_abs_shap (importance), mean_shap (direction/sign), rank, direction
    # -----------------------------------------------------------------
    indiv_frames = []
    for key in ["M1", "M2", "M3", "M4", "M4_sensitivity_with_leakage_flagged"]:
        res = experiments[key]
        top = res["individual_importance"].head(30).copy()
        top["experiment"] = res["exp_name"]
        indiv_frames.append(top)
    individual_importance_all = pd.concat(indiv_frames, ignore_index=True)
    # column order: importance/direction/rank up front for readability
    individual_importance_all = individual_importance_all[
        ["experiment", "rank", "feature", "mean_abs_shap", "mean_shap", "direction"]
    ]
    individual_importance_all.to_csv(
        OUTPUT_DIR / "individual_feature_importance_top30.csv", index=False)
    log("Wrote individual_feature_importance_top30.csv")

    # -----------------------------------------------------------------
    # Feature SHAP direction — FULL (not top-30-truncated) table of
    # mean_abs_shap, mean_shap, rank, direction for every feature in every
    # primary experiment (M1-M4) and the leakage sensitivity run. This is
    # the complete reference table; individual_feature_importance_top30.csv
    # above is the reader-facing excerpt of the same underlying numbers.
    # -----------------------------------------------------------------
    direction_frames = []
    for key in ["M1", "M2", "M3", "M4", "M4_sensitivity_with_leakage_flagged"]:
        res = experiments[key]
        full = res["individual_importance"].copy()
        full["experiment"] = res["exp_name"]
        direction_frames.append(full)
    feature_shap_direction_all = pd.concat(direction_frames, ignore_index=True)
    feature_shap_direction_all = feature_shap_direction_all[
        ["experiment", "rank", "feature", "mean_abs_shap", "mean_shap", "direction"]
    ]
    feature_shap_direction_all.to_csv(
        OUTPUT_DIR / "feature_shap_direction.csv", index=False)
    log("Wrote feature_shap_direction.csv (full feature list, all experiments)")

    # -----------------------------------------------------------------
    # Correlation analysis (on M4 feature set, model-independent)
    # -----------------------------------------------------------------
    log("\nRunning correlation analysis (Spearman, all M4 features vs Viral Score)...")
    corr_results = run_correlation_analysis(df, m4_features)
    corr_results.to_csv(OUTPUT_DIR / "correlation_analysis_spearman.csv", index=False)
    log("Wrote correlation_analysis_spearman.csv")

    log("Running high-viral vs normal-viral group comparison (Mann-Whitney U)...")
    group_comparison, n_high, n_normal = run_group_comparison_tests(df)
    group_comparison.to_csv(OUTPUT_DIR / "group_comparison_mannwhitney.csv", index=False)
    log(f"Wrote group_comparison_mannwhitney.csv (n_high={n_high:,}, n_normal={n_normal:,})")

    # -----------------------------------------------------------------
    # Commerce experiment
    # -----------------------------------------------------------------
    log("\n" + "="*70 + "\nCOMMERCE VS NON-COMMERCE EXPERIMENT\n" + "="*70)
    commerce_result = run_commerce_experiment(df, groups)

    if commerce_result is not None:
        commerce_result["sample_size_report"].to_csv(
            OUTPUT_DIR / "commerce_sample_sizes.csv", index=False)
        log("Wrote commerce_sample_sizes.csv")

        commerce_metric_rows = []
        for label, res in [("commerce", commerce_result["result_commerce"]),
                            ("non_commerce", commerce_result["result_non_commerce"])]:
            commerce_metric_rows.append({
                "segment": label, "model": "LightGBM",
                "n_train": res["n_train"], "n_val": res["n_val"],
                "R2": round(res["lgb_metrics"]["R2"], 4),
                "MAE": round(res["lgb_metrics"]["MAE"], 4),
                "Spearman": round(res["lgb_metrics"]["Spearman"], 4),
            })
        pd.DataFrame(commerce_metric_rows).to_csv(
            OUTPUT_DIR / "commerce_metric_comparison.csv", index=False)
        log("Wrote commerce_metric_comparison.csv")

        commerce_grouped_shap = pd.concat([
            grouped_shap_from_result(commerce_result["result_commerce"], groups),
            grouped_shap_from_result(commerce_result["result_non_commerce"], groups),
        ], ignore_index=True)
        commerce_grouped_shap.to_csv(
            OUTPUT_DIR / "commerce_grouped_shap_comparison.csv", index=False)
        log("Wrote commerce_grouped_shap_comparison.csv")

        commerce_result["viral_score_comparison"].to_csv(
            OUTPUT_DIR / "commerce_viral_score_mannwhitney.csv", index=False)
        log("Wrote commerce_viral_score_mannwhitney.csv")

        if commerce_result["commerce_category_result"] is not None:
            commerce_result["commerce_category_result"].to_csv(
                OUTPUT_DIR / "commerce_category_kruskalwallis.csv", index=False)
            log("Wrote commerce_category_kruskalwallis.csv")
        else:
            log("commerce_category_kruskalwallis.csv NOT written — insufficient "
                "commerceCategory groups with n>=30 in this dataset.")

        if commerce_result["commerce_category_result_v2"] is not None:
            commerce_result["commerce_category_result_v2"].to_csv(
                OUTPUT_DIR / "commerce_category_kruskalwallis_v2.csv", index=False)
            log("Wrote commerce_category_kruskalwallis_v2.csv (normalized categories)")
        else:
            log("commerce_category_kruskalwallis_v2.csv NOT written — insufficient "
                "normalized commerceCategory groups with n>=30 in this dataset.")

        if commerce_result["commerce_category_distribution_v2"] is not None:
            commerce_result["commerce_category_distribution_v2"].to_csv(
                OUTPUT_DIR / "commerce_category_distribution_v2.csv", index=False)
            log("Wrote commerce_category_distribution_v2.csv (normalized categories)")

    # -----------------------------------------------------------------
    # Robustness Check 2: Creator-level aggregation
    # -----------------------------------------------------------------
    log("\n" + "="*70 + "\nROBUSTNESS CHECK 2: CREATOR-LEVEL AGGREGATION\n" + "="*70)
    robustness_result = run_creator_level_robustness_check(
        CREATOR_LEVEL_DATASET_PATH, groups, grouped_shap_all
    )
    if robustness_result is None:
        log("Robustness Check 2 did not complete — see warnings above. "
            "Primary video-level findings (M1-M4) are unaffected by this; "
            "the robustness check is a supporting analysis, not a "
            "prerequisite for the primary results.")

    # -----------------------------------------------------------------
    # (training_log.txt is written at the very end of main(), after the
    # interpretation-framing reminder, so it captures the full run)
    # -----------------------------------------------------------------

    # -----------------------------------------------------------------
    # Config snapshot (reproducibility)
    # -----------------------------------------------------------------
    config_snapshot = {
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "shap_sample_size": SHAP_SAMPLE_SIZE,
        "lgb_params": LGB_PARAMS,
        "rf_params": RF_PARAMS,
        "leakage_flagged_cols": LEAKAGE_FLAGGED_COLS,
        "n_features_per_experiment": {
            "M1": len(m1_features), "M2": len(m2_features),
            "M3": len(m3_features), "M4": len(m4_features),
        },
    }
    with open(OUTPUT_DIR / "config_snapshot.json", "w") as f:
        json.dump(config_snapshot, f, indent=2, default=str)
    log("Wrote config_snapshot.json")

    log("\n=== PHASE 4 PIPELINE COMPLETE ===")
    log(f"All outputs written to: {OUTPUT_DIR.resolve()}")
    log("")
    log("See grouped_shap_results.csv for model attribution.")
    log("SHAP does not establish causality.")

    # Training log written LAST so it captures every line above, including
    # the interpretation reminder.
    with open(OUTPUT_DIR / "training_log.txt", "w") as f:
        f.write("\n".join(LOG_LINES))
    print(f"[PHASE4] Wrote training_log.txt (final, {len(LOG_LINES)} lines)")


if __name__ == "__main__":
    main()
