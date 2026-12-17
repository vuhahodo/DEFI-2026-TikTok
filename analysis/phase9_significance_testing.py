"""Compute paired bootstrap intervals for ablation and text refitting."""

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
import shap
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, train_test_split

warnings.filterwarnings("ignore")

# ===========================================================================
# CONFIG
# ===========================================================================
DATASET_PATH = Path("TIDES_Phase3/phase3_outputs/analytical_dataset_video_level.parquet")
FEATURE_DICT_PATH = Path("TIDES_Phase3/phase3_outputs/feature_dictionary.csv")
PHASE3_DATA_DIR = Path("TIDES_Phase3/data")
VIDEO_FILES = ["tiktok_videos-1.csv", "tiktok_videos-2.csv"]
RAW_TEXT_COLS = ["id", "authorId", "caption", "hashtags"]

OUTPUT_DIR = Path("./phase9_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_JOBS = 4
N_SPLITS = 5
N_BOOTSTRAP = 5000

TFIDF_MAX_FEATURES = 300
SVD_N_COMPONENTS = 20
TFIDF_MIN_DF = 5

LEAKAGE_FLAGGED_COLS = ["total_likes_LEAKAGE_FLAGGED", "videos_liked_LEAKAGE_FLAGGED"]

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

LOG_LINES = []


def log(msg):
    line = f"[PHASE9] {msg}"
    print(line)
    LOG_LINES.append(line)


# ===========================================================================
# GROUP DEFINITIONS (identical logic to phase4/5/6/7)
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
    df = pd.read_parquet(DATASET_PATH)
    log(f"Loaded analytical dataset: {df.shape[0]:,} rows x {df.shape[1]} columns")
    feature_dict_lookup = {}
    if FEATURE_DICT_PATH.exists():
        fd = pd.read_csv(FEATURE_DICT_PATH)
        feature_dict_lookup = dict(zip(fd["feature_name"], fd["feature_group"]))
    return df, feature_dict_lookup


def get_group_feature_lists(df, feature_dict_lookup):
    exclude = {"video_id", "authorId", "viral_score", "views", "likes", "comments", "shares"}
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


def fit_lgb_get_val_preds(df, feature_cols, train_idx, val_idx, target_col="viral_score"):
    X_train_raw = df.loc[train_idx, feature_cols]
    X_val_raw = df.loc[val_idx, feature_cols]
    y_train = df.loc[train_idx, target_col]
    y_val = df.loc[val_idx, target_col]

    X_train_lgb, category_levels = prepare_features_for_lgb(X_train_raw)
    X_val_lgb = prepare_features_for_lgb(X_val_raw, category_levels=category_levels)

    model = lgb.LGBMRegressor(**LGB_PARAMS)
    model.fit(
        X_train_lgb, y_train,
        eval_set=[(X_val_lgb, y_val)],
        eval_metric="mae",
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )
    pred = model.predict(X_val_lgb)
    r2 = r2_score(y_val, pred)
    return y_val.to_numpy(), pred, r2


# ===========================================================================
# BOOTSTRAP HELPER
# ===========================================================================
def bootstrap_paired_delta_r2(y_val, pred_a, pred_b, n_boot=N_BOOTSTRAP, seed=RANDOM_STATE):
    """Paired bootstrap of R2(pred_a) - R2(pred_b) by resampling validation
    ROWS with replacement (same resampled rows used for both models each
    iteration -- this is what makes it 'paired')."""
    rng = np.random.default_rng(seed)
    n = len(y_val)
    y = np.asarray(y_val)
    a = np.asarray(pred_a)
    b = np.asarray(pred_b)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas[i] = r2_score(y[idx], a[idx]) - r2_score(y[idx], b[idx])
    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
    p_le0 = float(np.mean(deltas <= 0))
    p_ge0 = float(np.mean(deltas >= 0))
    p_value = min(1.0, 2 * min(p_le0, p_ge0))
    return {
        "mean_bootstrap_delta": float(deltas.mean()),
        "ci_low_95": float(ci_low),
        "ci_high_95": float(ci_high),
        "p_value_two_sided": p_value,
        "excludes_zero": bool(ci_low > 0 or ci_high < 0),
    }


# ===========================================================================
# PART A: ABLATION SIGNIFICANCE (reproduces phase6_feature_group_ablation.py)
# ===========================================================================
def run_part_a(df, groups):
    log("\n" + "=" * 70 + "\nPART A: ABLATION SIGNIFICANCE (Phase 6 comparisons)\n" + "=" * 70)

    group1 = groups["Group 1"]
    group2_no_leak = [c for c in groups["Group 2"] if c not in LEAKAGE_FLAGGED_COLS]
    group3 = groups["Group 3"]
    group4 = groups["Group 4"]

    experiment_specs = {
        "M4_Full": {"features": group1 + group2_no_leak + group3 + group4, "removed_group": None},
        "M4-G4": {"features": group1 + group2_no_leak + group3, "removed_group": "Group 4"},
        "M4-G3": {"features": group1 + group2_no_leak + group4, "removed_group": "Group 3"},
        "M4-G2": {"features": group1 + group3 + group4, "removed_group": "Group 2"},
        "M4-G1": {"features": group2_no_leak + group3 + group4, "removed_group": "Group 1"},
    }

    # Row-level split, stratified by commerceUser + Viral Score quintile --
    # identical construction to phase6 (and phase4), so it is IDENTICAL
    # across all 5 experiments below (same df, same stratify inputs, same
    # random_state) -- computed once here rather than once per experiment.
    target_col = "viral_score"
    stratify_col = "commerceUser"
    strat = df[stratify_col].astype(str) + "_" + \
        pd.qcut(df[target_col], q=5, labels=False, duplicates="drop").astype(str)
    train_idx, val_idx = train_test_split(
        df.index, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=strat
    )
    log(f"Ablation split (shared across all 5 models): "
        f"train={len(train_idx):,}, val={len(val_idx):,}")

    preds = {}
    r2s = {}
    y_val_ref = None
    for exp_name, spec in experiment_specs.items():
        t0 = time.time()
        y_val, pred, r2 = fit_lgb_get_val_preds(df, spec["features"], train_idx, val_idx, target_col)
        if y_val_ref is None:
            y_val_ref = y_val
        else:
            assert np.array_equal(y_val, y_val_ref), \
                f"{exp_name}: validation target vector differs from M4_Full -- split mismatch."
        preds[exp_name] = pred
        r2s[exp_name] = r2
        log(f"{exp_name} ({len(spec['features'])} features): R2={r2:.4f} "
            f"({time.time()-t0:.1f}s)")

    rows = []
    full_r2 = r2s["M4_Full"]
    full_pred = preds["M4_Full"]
    for exp_name, spec in experiment_specs.items():
        if spec["removed_group"] is None:
            continue
        boot = bootstrap_paired_delta_r2(y_val_ref, preds[exp_name], full_pred)
        observed_delta = r2s[exp_name] - full_r2
        rows.append({
            "ablation_experiment": exp_name,
            "removed_group": spec["removed_group"],
            "R2_M4_Full": round(full_r2, 4),
            "R2_ablation": round(r2s[exp_name], 4),
            "observed_delta_R2": round(observed_delta, 4),
            "bootstrap_mean_delta_R2": round(boot["mean_bootstrap_delta"], 4),
            "ci_95_low": round(boot["ci_low_95"], 4),
            "ci_95_high": round(boot["ci_high_95"], 4),
            "p_value_two_sided": round(boot["p_value_two_sided"], 5),
            "significant_at_0.05": boot["excludes_zero"],
            "n_bootstrap": N_BOOTSTRAP,
        })
        log(f"{exp_name}: observed ΔR²={observed_delta:.4f}, 95% CI=[{boot['ci_low_95']:.4f}, "
            f"{boot['ci_high_95']:.4f}], p={boot['p_value_two_sided']:.5f}, "
            f"significant={boot['excludes_zero']}")

    ablation_sig_df = pd.DataFrame(rows)
    ablation_sig_df.to_csv(OUTPUT_DIR / "phase9_ablation_significance.csv", index=False)
    log("Wrote phase9_ablation_significance.csv")
    return ablation_sig_df


# ===========================================================================
# PART B: LEAKAGE-AWARE SIGNIFICANCE (reproduces phase7_tfidf_svd_leakage_validation.py)
# ===========================================================================
def load_raw_text():
    frames = []
    for fname in VIDEO_FILES:
        fpath = PHASE3_DATA_DIR / fname
        df = pd.read_csv(fpath, low_memory=False, usecols=lambda c: c in RAW_TEXT_COLS)
        frames.append(df)
    raw_text_df = pd.concat(frames, ignore_index=True, sort=False)
    raw_text_df = raw_text_df.rename(columns={"id": "video_id"})
    return raw_text_df[["video_id", "caption", "hashtags"]]


def build_m1_to_m4_feature_lists(groups):
    m1 = groups["Group 1"]
    m2 = groups["Group 1"] + [c for c in groups["Group 2"] if c not in LEAKAGE_FLAGGED_COLS]
    m3 = m2 + groups["Group 3"]
    m4 = m3 + groups["Group 4"]
    return {"M1": m1, "M2": m2, "M3": m3, "M4": m4}


def get_row_split(df, target_col="viral_score", stratify_col="commerceUser"):
    strat = df[stratify_col].astype(str) + "_" + \
        pd.qcut(df[target_col], q=5, labels=False, duplicates="drop").astype(str)
    return train_test_split(df.index, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=strat)


def get_creator_disjoint_split(df, feature_cols, target_col="viral_score", group_col="authorId"):
    data = df[feature_cols + [target_col, group_col]].copy()
    gkf = GroupKFold(n_splits=N_SPLITS)
    splits = list(gkf.split(data, groups=data[group_col]))
    train_idx, val_idx = splits[0]
    train_idx = data.index[train_idx]
    val_idx = data.index[val_idx]
    return train_idx, val_idx


def fit_train_only_svd_block(train_text, val_text, prefix):
    vectorizer = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, min_df=TFIDF_MIN_DF,
                                  stop_words="english")
    tfidf_train = vectorizer.fit_transform(train_text)
    tfidf_val = vectorizer.transform(val_text)
    n_comp = min(SVD_N_COMPONENTS, tfidf_train.shape[1] - 1) if tfidf_train.shape[1] > 1 else 1
    svd = TruncatedSVD(n_components=n_comp, random_state=RANDOM_STATE)
    svd_train = svd.fit_transform(tfidf_train)
    svd_val = svd.transform(tfidf_val)
    train_df = pd.DataFrame(svd_train, index=train_text.index,
                             columns=[f"{prefix}_{i}" for i in range(n_comp)])
    val_df = pd.DataFrame(svd_val, index=val_text.index,
                           columns=[f"{prefix}_{i}" for i in range(n_comp)])
    return train_df, val_df


def build_corrected_group3(df_with_text, train_idx, val_idx):
    train_caption = df_with_text.loc[train_idx, "caption"].fillna("")
    val_caption = df_with_text.loc[val_idx, "caption"].fillna("")
    train_hashtag = df_with_text.loc[train_idx, "hashtags"].fillna("")
    val_hashtag = df_with_text.loc[val_idx, "hashtags"].fillna("")

    cap_train, cap_val = fit_train_only_svd_block(train_caption, val_caption, "caption_svd")
    hash_train, hash_val = fit_train_only_svd_block(train_hashtag, val_hashtag, "hashtag_svd")

    corrected_train = pd.concat([cap_train, hash_train], axis=1)
    corrected_val = pd.concat([cap_val, hash_val], axis=1)
    return pd.concat([corrected_train, corrected_val], axis=0)


def run_part_b(df, groups):
    log("\n" + "=" * 70 + "\nPART B: LEAKAGE-AWARE SIGNIFICANCE (Phase 7 comparisons)\n" + "=" * 70)

    m_features = build_m1_to_m4_feature_lists(groups)

    log("Reloading raw caption/hashtag text (read-only) ...")
    raw_text_df = load_raw_text()
    df_with_text = df.merge(raw_text_df, on="video_id", how="left", validate="1:1")
    log(f"Rejoined raw text onto {len(df_with_text):,} rows.")

    configs = {}
    configs["M3"] = {"features": m_features["M3"], "split": "row"}
    configs["M4"] = {"features": m_features["M4"], "split": "row"}
    configs["M4-CG"] = {"features": m_features["M4"], "split": "creator_disjoint"}

    row_train_idx, row_val_idx = get_row_split(df_with_text)
    cg_train_idx, cg_val_idx = get_creator_disjoint_split(df_with_text, m_features["M4"])

    rows = []
    for key, cfg in configs.items():
        t0 = time.time()
        if cfg["split"] == "row":
            train_idx, val_idx = row_train_idx, row_val_idx
        else:
            train_idx, val_idx = cg_train_idx, cg_val_idx

        # Original (full-corpus-fit representation already present in df_with_text)
        y_val_orig, pred_orig, r2_orig = fit_lgb_get_val_preds(
            df_with_text, cfg["features"], train_idx, val_idx)

        # Corrected (train-only-fit representation, swapped in-memory)
        corrected_g3 = build_corrected_group3(df_with_text, train_idx, val_idx)
        corrected_df = df_with_text.copy()
        for col in corrected_g3.columns:
            corrected_df.loc[corrected_g3.index, col] = corrected_g3[col]
        y_val_corr, pred_corr, r2_corr = fit_lgb_get_val_preds(
            corrected_df, cfg["features"], train_idx, val_idx)
        del corrected_df

        assert np.array_equal(y_val_orig, y_val_corr), \
            f"{key}: validation target vector differs between original and corrected -- split mismatch."

        boot = bootstrap_paired_delta_r2(y_val_orig, pred_corr, pred_orig)
        observed_delta = r2_corr - r2_orig
        rows.append({
            "config": key,
            "split_strategy": "row-level" if cfg["split"] == "row" else "creator-disjoint (GroupKFold)",
            "R2_original": round(r2_orig, 4),
            "R2_corrected": round(r2_corr, 4),
            "observed_delta_R2": round(observed_delta, 4),
            "bootstrap_mean_delta_R2": round(boot["mean_bootstrap_delta"], 4),
            "ci_95_low": round(boot["ci_low_95"], 4),
            "ci_95_high": round(boot["ci_high_95"], 4),
            "p_value_two_sided": round(boot["p_value_two_sided"], 5),
            "significant_at_0.05": boot["excludes_zero"],
            "n_bootstrap": N_BOOTSTRAP,
        })
        log(f"{key}: R2_original={r2_orig:.4f}, R2_corrected={r2_corr:.4f}, "
            f"observed ΔR²={observed_delta:.4f}, 95% CI=[{boot['ci_low_95']:.4f}, "
            f"{boot['ci_high_95']:.4f}], p={boot['p_value_two_sided']:.5f}, "
            f"significant={boot['excludes_zero']} ({time.time()-t0:.1f}s)")

    leakage_sig_df = pd.DataFrame(rows)
    leakage_sig_df.to_csv(OUTPUT_DIR / "phase9_leakage_significance.csv", index=False)
    log("Wrote phase9_leakage_significance.csv")
    return leakage_sig_df


# ===========================================================================
# MAIN
# ===========================================================================
def main():
    log("=== PHASE 9: BOOTSTRAP SIGNIFICANCE TESTING START ===")
    log("This script does NOT modify phase4/5/6/7/8 outputs. All outputs "
        "are written to ./phase9_outputs only.")
    log(f"Bootstrap resamples per comparison: {N_BOOTSTRAP} | Random seed: {RANDOM_STATE}")

    df, feature_dict_lookup = load_data()
    groups = get_group_feature_lists(df, feature_dict_lookup)

    ablation_sig_df = run_part_a(df, groups)
    leakage_sig_df = run_part_b(df, groups)

    config_snapshot = {
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "n_bootstrap": N_BOOTSTRAP,
        "lgb_params": LGB_PARAMS,
        "leakage_flagged_cols": LEAKAGE_FLAGGED_COLS,
        "ablation_significant_groups": ablation_sig_df.loc[
            ablation_sig_df["significant_at_0.05"], "removed_group"].tolist(),
        "leakage_significant_configs": leakage_sig_df.loc[
            leakage_sig_df["significant_at_0.05"], "config"].tolist(),
    }
    with open(OUTPUT_DIR / "phase9_config_snapshot.json", "w") as f:
        json.dump(config_snapshot, f, indent=2, default=str)
    log("Wrote phase9_config_snapshot.json")

    log("\n=== PHASE 9 PIPELINE COMPLETE ===")
    log(f"All outputs written to: {OUTPUT_DIR.resolve()}")
    log("")
    log("INTERPRETATION REMINDER: as in Phase 4-8, R2 here certifies model "
        "fit for explanation purposes, not prediction-benchmark performance. "
        "Bootstrap CIs/p-values describe whether an R2 DIFFERENCE between "
        "two models is distinguishable from zero under resampling of the "
        "validation set -- they are not a test of any causal claim, and a "
        "significant delta does not by itself indicate SHAP rank-order "
        "instability (that is addressed separately by Phase 8).")
    log("Analysis complete.")

    with open(OUTPUT_DIR / "phase9_training_log.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(LOG_LINES))
    print(f"[PHASE9] Wrote phase9_training_log.txt (final, {len(LOG_LINES)} lines)")


if __name__ == "__main__":
    main()
