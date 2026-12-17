"""Compare the baseline text representation with training-only TF-IDF and SVD."""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import shap
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, train_test_split

warnings.filterwarnings("ignore")

# ===========================================================================
# CONFIG
# ===========================================================================

# --- Phase 3 (read-only source of truth for everything except raw text) ---
PHASE3_DATA_DIR = Path("TIDES_Phase3/data")
PHASE3_OUTPUT_DIR = Path("TIDES_Phase3/phase3_outputs")
DATASET_PATH = PHASE3_OUTPUT_DIR / "analytical_dataset_video_level.parquet"
FEATURE_DICT_PATH = PHASE3_OUTPUT_DIR / "feature_dictionary.csv"

VIDEO_FILES = ["tiktok_videos-1.csv", "tiktok_videos-2.csv"]
RAW_TEXT_COLS = ["id", "authorId", "caption", "hashtags"]

# --- Phase 4 (read-only, used ONLY to pull verified ground truth) ---
PHASE4_OUTPUT_DIR = Path("TIDES_Phase4/phase4_outputs")
PHASE4_CONFIG_SNAPSHOT_PATH = PHASE4_OUTPUT_DIR / "config_snapshot.json"
PHASE4_METRIC_TABLE_PATH = PHASE4_OUTPUT_DIR / "metric_comparison_table.csv"
PHASE4_GROUPED_SHAP_PATH = PHASE4_OUTPUT_DIR / "grouped_shap_results.csv"

# --- Phase 5 (read-only, used ONLY to pull verified ground truth) ---
PHASE5_OUTPUT_DIR = Path("phase5_outputs")
PHASE5_METRIC_COMPARISON_PATH = PHASE5_OUTPUT_DIR / "phase5_metric_comparison.csv"

# --- This script's own output (new directory, never overlaps a prior phase) ---
OUTPUT_DIR = Path("./phase7_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
SHAP_SAMPLE_SIZE = 5000
N_JOBS = 4
N_SPLITS = 5  # GroupKFold folds; first fold used as the held-out validation set, identical to Phase 5

TFIDF_MAX_FEATURES = 300
SVD_N_COMPONENTS = 20
TFIDF_MIN_DF = 5

LEAKAGE_FLAGGED_COLS = ["total_likes_LEAKAGE_FLAGGED", "videos_liked_LEAKAGE_FLAGGED"]

# Copied verbatim from TIDES_Phase4/phase4_outputs/config_snapshot.json -- NOT re-tuned.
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

# Acceptance tolerance for the Stage 0 reproduction gate.
R2_REPRODUCTION_TOLERANCE = 0.002

# Fallback ground truth (used ONLY if the real Phase 4/5 CSV/JSON files are
# not found on disk at runtime -- clearly flagged in logs/report, never
# silently substituted). Values verified directly from those files in this
# session: config_snapshot.json, grouped_shap_results.csv,
# metric_comparison_table.csv, phase5_metric_comparison.csv.
FALLBACK_N_FEATURES_PER_EXPERIMENT = {"M1": 12, "M2": 26, "M3": 79, "M4": 145}
FALLBACK_GROUP_SIZES_M4 = {"Group 1": 12, "Group 2": 14, "Group 3": 53, "Group 4": 66}
FALLBACK_VERIFIED_R2 = {"M3": 0.5075, "M4": 0.6008, "M4-CG": 0.1748}

LOG_LINES = []


def log(msg):
    line = f"[PHASE7] {msg}"
    print(line)
    LOG_LINES.append(line)


def write_log_file():
    with open(OUTPUT_DIR / "phase7_run_log.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(LOG_LINES))


def stop_with_failure_report(title, details_lines):
    """Write a failure report and raise SystemExit(1). Never continues past
    this point -- Stages 1-3 must not run on data/alignment known to be
    suspect."""
    path = OUTPUT_DIR / "stage0_FAILURE_report.md"
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# Phase 7 — STOPPED: {title}\n\n")
        f.write(f"Generated: this run halted before completing all stages.\n\n")
        for line in details_lines:
            f.write(f"- {line}\n")
    log(f"STOPPED: {title}. See {path} for full diagnostic detail.")
    write_log_file()
    sys.exit(1)


# ===========================================================================
# STEP 1: LOAD PHASE 3 OUTPUT (read-only)
# ===========================================================================
def load_phase3_output():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Phase 3 output not found at {DATASET_PATH}. This script "
            f"requires Phase 3 to have already been run (unmodified)."
        )
    df = pd.read_parquet(DATASET_PATH)
    log(f"Loaded Phase 3 output (read-only): {df.shape[0]:,} rows x {df.shape[1]} columns")

    feature_dict_lookup = {}
    if FEATURE_DICT_PATH.exists():
        fd = pd.read_csv(FEATURE_DICT_PATH)
        feature_dict_lookup = dict(zip(fd["feature_name"], fd["feature_group"]))
        log(f"Loaded feature dictionary: {len(feature_dict_lookup)} entries")
    else:
        log("WARNING: feature_dictionary.csv not found -- using fallback prefix rules.")

    return df, feature_dict_lookup


# ===========================================================================
# STEP 2: GROUP DEFINITIONS + M1-M4 CONSTRUCTION
# (literal copy of phase4_analysis.py / phase5_creator_grouped_validation.py
# logic -- kept as a copy, not an import, so this script has zero code
# dependency on any prior phase and cannot trigger any of their side effects)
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
        note = ""
        if g == "Group 2":
            n_leak = len([c for c in cols if c in LEAKAGE_FLAGGED_COLS])
            if n_leak:
                note = (f" (raw classification, PRE-exclusion -- includes {n_leak} "
                        f"leakage-flagged column(s); M-configs exclude these, see "
                        f"feature-alignment report for the as-modeled count)")
        log(f"{g}: {len(cols)} features{note}")
    return groups


def build_m1_to_m4_feature_lists(groups):
    """Identical construction logic to phase4_analysis.py main(): M1=G1,
    M2=G1+G2(no leakage-flagged), M3=M2+G3, M4=M3+G4."""
    m1_features = groups["Group 1"]
    m2_features = groups["Group 1"] + [c for c in groups["Group 2"] if c not in LEAKAGE_FLAGGED_COLS]
    m3_features = m2_features + groups["Group 3"]
    m4_features = m3_features + groups["Group 4"]
    return {"M1": m1_features, "M2": m2_features, "M3": m3_features, "M4": m4_features}


# ===========================================================================
# STEP 3: FEATURE-ALIGNMENT VALIDATION (MANDATORY, BEFORE ANY MODEL TRAINING)
# ===========================================================================
def load_ground_truth_feature_alignment():
    """Pull Phase 4's own recorded ground truth for feature counts and group
    composition. Falls back to hardcoded, session-verified constants ONLY if
    the real files are missing -- clearly flagged, never silent."""
    n_features_per_experiment = None
    group_sizes_m4 = None
    source = "real_phase4_files"

    if PHASE4_CONFIG_SNAPSHOT_PATH.exists():
        with open(PHASE4_CONFIG_SNAPSHOT_PATH) as f:
            snap = json.load(f)
        n_features_per_experiment = snap.get("n_features_per_experiment")

    if PHASE4_GROUPED_SHAP_PATH.exists():
        gshap = pd.read_csv(PHASE4_GROUPED_SHAP_PATH)
        m4_rows = gshap[gshap["experiment"] == "M4_FullMultimodal"]
        if len(m4_rows) == 4:
            group_sizes_m4 = dict(zip(m4_rows["feature_group"], m4_rows["n_features_in_group"]))

    if n_features_per_experiment is None:
        log("WARNING: Phase 4 config_snapshot.json not found/incomplete -- using fallback "
            "feature-count ground truth.")
        n_features_per_experiment = FALLBACK_N_FEATURES_PER_EXPERIMENT
        source = "fallback_constants"

    if group_sizes_m4 is None:
        log("WARNING: Phase 4 grouped_shap_results.csv not found/incomplete -- using fallback "
            "group-size ground truth.")
        group_sizes_m4 = FALLBACK_GROUP_SIZES_M4
        source = "fallback_constants"

    return n_features_per_experiment, group_sizes_m4, source


def validate_feature_alignment(groups, m_features):
    """Validation requirement: total feature count AND group
    composition (G1-G4) for M3 and M4 must match Phase 4's own recorded
    ground truth exactly. Runs BEFORE any model training in this script.

    Group composition is checked against the feature set AS ACTUALLY USED
    IN M4 (m_features["M4"]), not the raw pre-exclusion groups dict --
    groups["Group 2"] includes the 2 leakage-flagged columns, which M4
    correctly excludes, so comparing the raw dict directly would flag a
    false mismatch even when the modeled feature set is identical."""
    n_features_gt, group_sizes_gt, gt_source = load_ground_truth_feature_alignment()

    report_lines = [f"Ground truth source: {gt_source}"]
    ok = True

    for m_key in ["M3", "M4"]:
        actual_n = len(m_features[m_key])
        expected_n = n_features_gt.get(m_key)
        match = (actual_n == expected_n)
        ok = ok and match
        report_lines.append(
            f"{m_key} total feature count: actual={actual_n}, expected={expected_n}, "
            f"match={match}"
        )

    m4_set = set(m_features["M4"])
    for gname in ["Group 1", "Group 2", "Group 3", "Group 4"]:
        actual_size = len([c for c in groups[gname] if c in m4_set])
        expected_size = group_sizes_gt.get(gname)
        match = (actual_size == expected_size)
        ok = ok and match
        report_lines.append(
            f"{gname} feature count (as used in M4): actual={actual_size}, "
            f"expected={expected_size}, match={match}"
        )

    # Feature-name-level record (best available cross-check: Phase 4 does not
    # persist a raw feature-name list to disk, only counts -- so this is
    # logged for audit purposes and to support a future name-level diff if
    # such a list becomes available, not treated as a pass/fail condition
    # beyond the count checks above).
    for m_key in ["M3", "M4"]:
        names_path = OUTPUT_DIR / f"stage0_{m_key}_feature_names_used.txt"
        with open(names_path, "w", encoding="utf-8") as f:
            f.write("\n".join(m_features[m_key]))
        report_lines.append(f"{m_key} feature name list written to {names_path.name} "
                             f"({len(m_features[m_key])} names) for audit.")

    report_path = OUTPUT_DIR / "stage0_feature_alignment_report.csv"
    pd.DataFrame({"check": report_lines}).to_csv(report_path, index=False)
    log(f"Feature-alignment validation: {'PASS' if ok else 'FAIL'} "
        f"(see {report_path.name})")

    return ok, report_lines


# ===========================================================================
# STEP 4: RAW TEXT RELOAD + JOIN + JOIN VALIDATION (in-memory only)
# ===========================================================================
def load_raw_text():
    frames = []
    for fname in VIDEO_FILES:
        fpath = PHASE3_DATA_DIR / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Required raw file not found: {fpath}")
        log(f"Loading raw text columns from {fpath} (read-only, projected columns only) ...")
        df = pd.read_csv(fpath, low_memory=False, usecols=lambda c: c in RAW_TEXT_COLS)
        missing = [c for c in RAW_TEXT_COLS if c not in df.columns]
        if missing:
            raise KeyError(f"{fpath} is missing expected column(s): {missing}")
        frames.append(df)
        log(f"  -> {len(df):,} rows")
    raw_text_df = pd.concat(frames, ignore_index=True, sort=False)
    dup_ids = raw_text_df["id"].duplicated().sum()
    if dup_ids > 0:
        raise AssertionError(
            f"{dup_ids} duplicate video ids found across {VIDEO_FILES} -- "
            f"raw text source is not video-unique, cannot safely rejoin."
        )
    raw_text_df = raw_text_df.rename(columns={"id": "video_id"})
    log(f"Raw text reloaded: {len(raw_text_df):,} unique video ids")
    return raw_text_df[["video_id", "caption", "hashtags"]]


def join_and_validate_text(df3, raw_text_df):
    """Left-join raw text onto Phase 3's existing output. Returns
    (df_with_text, ok, report_lines). df_with_text exists ONLY in memory --
    never written to disk as a parquet or any other file."""
    report_lines = []
    n_before = len(df3)

    df_with_text = df3.merge(
        raw_text_df, on="video_id", how="left", validate="1:1", indicator=True
    )

    n_after = len(df_with_text)
    row_count_ok = (n_after == n_before)
    report_lines.append(f"Row count before join: {n_before:,}")
    report_lines.append(f"Row count after join: {n_after:,}")
    report_lines.append(f"Row-count invariance: {'PASS' if row_count_ok else 'FAIL'}")

    n_unmatched = (df_with_text["_merge"] == "left_only").sum()
    coverage_pct = 100.0 * (1 - n_unmatched / n_before) if n_before > 0 else 0.0
    coverage_ok = (n_unmatched == 0)
    report_lines.append(f"Unmatched rows (no raw text found): {n_unmatched:,}")
    report_lines.append(f"Join coverage: {coverage_pct:.4f}%")
    report_lines.append(f"Join coverage check: {'PASS' if coverage_ok else 'FAIL'}")
    df_with_text = df_with_text.drop(columns=["_merge"])

    # Independent spot-check: recompute caption_length/hashtag_count from the
    # freshly-rejoined raw text using the SAME derivation Phase 3 used, and
    # diff against Phase 3's already-saved values. Agreement here is strong,
    # row-level evidence the join is correctly aligned -- independent of and
    # prior to any model training.
    spotcheck_ok = True
    if "caption_length" in df_with_text.columns:
        recomputed_caption_length = df_with_text["caption"].fillna("").str.len()
        agree = (recomputed_caption_length == df_with_text["caption_length"]).mean()
        report_lines.append(f"caption_length spot-check agreement: {agree * 100:.4f}%")
        spotcheck_ok = spotcheck_ok and (agree >= 0.999)
    else:
        report_lines.append("caption_length column not found in Phase 3 output -- spot-check skipped.")

    if "hashtag_count" in df_with_text.columns:
        recomputed_hashtag_count = df_with_text["hashtags"].fillna("").apply(
            lambda s: len([h for h in str(s).split() if h.strip()]) if s else 0
        )
        agree = (recomputed_hashtag_count == df_with_text["hashtag_count"]).mean()
        report_lines.append(f"hashtag_count spot-check agreement: {agree * 100:.4f}%")
        spotcheck_ok = spotcheck_ok and (agree >= 0.999)
    else:
        report_lines.append("hashtag_count column not found in Phase 3 output -- spot-check skipped.")

    ok = row_count_ok and coverage_ok and spotcheck_ok
    log(f"Join validation: {'PASS' if ok else 'FAIL'} "
        f"(row-count={row_count_ok}, coverage={coverage_ok}, spot-check={spotcheck_ok})")

    return df_with_text, ok, report_lines


def tfidf_svd_fidelity_diagnostic(df_with_text):
    """Supplementary (non-gating) diagnostic: refit TF-IDF/SVD on the FULL
    corpus (replicating Phase 3's original leaky procedure exactly) and
    compare against Phase 3's already-saved caption_svd_*/hashtag_svd_*
    values. High per-component correlation is additional evidence the
    rejoined raw text is faithful to what Phase 3 actually used -- this is
    diagnostic evidence for the report, not a pass/fail gate on its own.

    Also recovers the ORIGINAL (full-corpus) vocabulary size for later
    comparison against the train-only vocabulary in Stages 1-3. Phase 3
    never persisted its fitted vectorizer/vocabulary to disk, so this is
    the only way to recover it: refitting on the full corpus exactly as
    Phase 3 did. Returned alongside the diagnostic rows."""
    rows = []
    original_vocab_sizes = {}
    for text_col, prefix in [("caption", "caption_svd"), ("hashtags", "hashtag_svd")]:
        text_series = df_with_text[text_col].fillna("")
        existing_cols = [c for c in df_with_text.columns if c.startswith(f"{prefix}_")]
        if not existing_cols:
            rows.append({"text_field": text_col, "note": "no existing SVD columns found, skipped"})
            continue

        vectorizer = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, min_df=TFIDF_MIN_DF,
                                      stop_words="english")
        tfidf_matrix = vectorizer.fit_transform(text_series)
        original_vocab_sizes[text_col] = len(vectorizer.vocabulary_)

        n_comp = min(SVD_N_COMPONENTS, tfidf_matrix.shape[1] - 1) if tfidf_matrix.shape[1] > 1 else 1
        svd = TruncatedSVD(n_components=n_comp, random_state=RANDOM_STATE)
        reproduced = svd.fit_transform(tfidf_matrix)

        n_check = min(n_comp, len(existing_cols))
        corrs = []
        for i in range(n_check):
            existing_vals = df_with_text[f"{prefix}_{i}"].to_numpy()
            reproduced_vals = reproduced[:, i]
            if np.std(existing_vals) > 0 and np.std(reproduced_vals) > 0:
                corr = abs(np.corrcoef(existing_vals, reproduced_vals)[0, 1])
            else:
                corr = np.nan
            corrs.append(corr)
        mean_abs_corr = float(np.nanmean(corrs)) if corrs else float("nan")
        rows.append({
            "text_field": text_col,
            "original_full_corpus_vocab_size": original_vocab_sizes[text_col],
            "n_components_checked": n_check,
            "mean_abs_correlation_vs_existing": round(mean_abs_corr, 4),
        })
        log(f"TF-IDF/SVD fidelity diagnostic ({text_col}): original full-corpus vocab "
            f"size={original_vocab_sizes[text_col]}, mean |correlation| vs. Phase 3's "
            f"existing values = {mean_abs_corr:.4f} across {n_check} components")

    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "stage0_tfidf_svd_fidelity_diagnostic.csv", index=False)
    return rows, original_vocab_sizes


# ===========================================================================
# FEATURE PREP (literal copy of phase4_analysis.py / phase5 logic)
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
# EXPERIMENT RUNNERS (literal reimplementation of phase4/phase5 mechanics)
# ===========================================================================
def run_experiment_row_split(exp_name, df, feature_cols, target_col="viral_score",
                              stratify_col="commerceUser"):
    """Identical split/model/SHAP mechanics to phase4_analysis.py's
    run_experiment(). Returns train_idx/val_idx so Stages 1-2 can reuse the
    EXACT same partition."""
    log(f"\n{'='*70}\nEXPERIMENT: {exp_name}  ({len(feature_cols)} features, row-level split)\n{'='*70}")
    t0 = time.time()

    data = df[feature_cols + [target_col]].copy()
    if stratify_col in df.columns:
        data["_strat"] = df[stratify_col].astype(str) + "_" + \
            pd.qcut(df[target_col], q=5, labels=False, duplicates="drop").astype(str)
    else:
        data["_strat"] = pd.qcut(df[target_col], q=5, labels=False, duplicates="drop")

    train_idx, val_idx = train_test_split(
        data.index, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=data["_strat"]
    )

    result = _fit_and_shap(exp_name, df, feature_cols, target_col, train_idx, val_idx, t0)
    result["split_strategy"] = "row-level, stratified by commerceUser + Viral Score quintile"
    return result


def run_experiment_creator_disjoint(exp_name, df, feature_cols, target_col="viral_score",
                                     group_col="authorId"):
    """Identical split/model/SHAP mechanics to
    phase5_creator_grouped_validation.py's run_creator_grouped_experiment().
    Returns train_idx/val_idx so Stage 3 can reuse the EXACT same partition."""
    log(f"\n{'='*70}\nEXPERIMENT: {exp_name}  ({len(feature_cols)} features, "
        f"creator-disjoint split)\n{'='*70}")
    t0 = time.time()

    data = df[feature_cols + [target_col, group_col]].copy()
    gkf = GroupKFold(n_splits=N_SPLITS)
    splits = list(gkf.split(data, groups=data[group_col]))
    train_idx, val_idx = splits[0]
    train_idx = data.index[train_idx]
    val_idx = data.index[val_idx]

    train_creators = set(df.loc[train_idx, group_col].unique())
    val_creators = set(df.loc[val_idx, group_col].unique())
    overlap = train_creators & val_creators
    if len(overlap) > 0:
        raise AssertionError(
            f"{len(overlap)} creators found in BOTH train and validation partitions -- "
            f"creator-disjoint split invariant violated."
        )
    log(f"Verified: zero authorId overlap between train ({len(train_creators):,} creators) "
        f"and validation ({len(val_creators):,} creators).")

    result = _fit_and_shap(exp_name, df, feature_cols, target_col, train_idx, val_idx, t0)
    result["split_strategy"] = f"GroupKFold(n_splits={N_SPLITS}) grouped by authorId, fold 0 held out"
    return result


def _fit_and_shap(exp_name, df, feature_cols, target_col, train_idx, val_idx, t0):
    X_train_raw = df.loc[train_idx, feature_cols]
    X_val_raw = df.loc[val_idx, feature_cols]
    y_train = df.loc[train_idx, target_col]
    y_val = df.loc[val_idx, target_col]

    log(f"Train: {len(X_train_raw):,} rows | Val: {len(X_val_raw):,} rows")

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

    elapsed = time.time() - t0
    log(f"Experiment {exp_name} completed in {elapsed:.1f}s (SHAP on {shap_n:,} samples)")

    return {
        "exp_name": exp_name,
        "n_features": len(feature_cols),
        "n_train": len(X_train_raw),
        "n_val": len(X_val_raw),
        "lgb_metrics": lgb_metrics,
        "rf_metrics": rf_metrics,
        "individual_importance": individual_importance,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "elapsed_sec": elapsed,
        "feature_cols": feature_cols,
    }


def grouped_shap_from_result(result, groups):
    detail = result["individual_importance"].set_index("feature")
    imp = detail["mean_abs_shap"]
    rows = []
    total = imp.sum()
    for gname, gcols in groups.items():
        present = [c for c in gcols if c in imp.index]
        group_shap_sum = imp.reindex(present).sum() if present else 0.0
        rows.append({
            "experiment": result["exp_name"],
            "feature_group": gname,
            "n_features_in_group": len(present),
            "sum_mean_abs_shap": group_shap_sum,
            "pct_of_total_shap": round(group_shap_sum / total * 100, 2) if total > 0 else 0.0,
        })
    return pd.DataFrame(rows)


# ===========================================================================
# STAGE 0: REPRODUCTION GATE
# ===========================================================================
def load_verified_baseline_r2():
    baseline = {}
    source = "real_phase4_phase5_files"

    if PHASE4_METRIC_TABLE_PATH.exists():
        mt = pd.read_csv(PHASE4_METRIC_TABLE_PATH)
        for m_key, exp_name in [("M3", "M3_PlusTextEmotional"), ("M4", "M4_FullMultimodal")]:
            row = mt[(mt["experiment"] == exp_name) & (mt["model"] == "LightGBM")]
            if len(row) == 1:
                baseline[m_key] = float(row["R2"].iloc[0])

    if PHASE5_METRIC_COMPARISON_PATH.exists():
        p5 = pd.read_csv(PHASE5_METRIC_COMPARISON_PATH)
        row = p5[(p5["experiment"] == "M4-CG_creator_disjoint") & (p5["model"] == "LightGBM")]
        if len(row) == 1:
            baseline["M4-CG"] = float(row["R2"].iloc[0])

    missing = [k for k in ["M3", "M4", "M4-CG"] if k not in baseline]
    if missing:
        log(f"WARNING: verified baseline R2 not found on disk for {missing} -- "
            f"using fallback constants for those.")
        for k in missing:
            baseline[k] = FALLBACK_VERIFIED_R2[k]
        source = "fallback_constants" if len(missing) == 3 else "mixed_real_and_fallback"

    log(f"Verified baseline R2 (source={source}): {baseline}")
    return baseline, source


def run_stage0(df3, m_features):
    baseline_r2, baseline_source = load_verified_baseline_r2()

    result_m3 = run_experiment_row_split("M3_PlusTextEmotional_reproduction", df3, m_features["M3"])
    result_m4 = run_experiment_row_split("M4_FullMultimodal_reproduction", df3, m_features["M4"])
    result_m4cg = run_experiment_creator_disjoint("M4CG_reproduction", df3, m_features["M4"])

    checks = []
    for key, result in [("M3", result_m3), ("M4", result_m4), ("M4-CG", result_m4cg)]:
        reproduced_r2 = result["lgb_metrics"]["R2"]
        expected_r2 = baseline_r2[key]
        diff = abs(reproduced_r2 - expected_r2)
        passed = diff < R2_REPRODUCTION_TOLERANCE
        checks.append({
            "config": key,
            "reproduced_R2": reproduced_r2,
            "verified_baseline_R2": expected_r2,
            "abs_diff": diff,
            "tolerance": R2_REPRODUCTION_TOLERANCE,
            "pass": passed,
        })
        log(f"Stage 0 reproduction check [{key}]: reproduced={reproduced_r2:.4f}, "
            f"baseline={expected_r2:.4f}, diff={diff:.4f}, "
            f"{'PASS' if passed else 'FAIL'}")

    checks_df = pd.DataFrame(checks)
    checks_df.to_csv(OUTPUT_DIR / "stage0_reproduction_check.csv", index=False)

    all_passed = checks_df["pass"].all()
    return all_passed, checks_df, {"M3": result_m3, "M4": result_m4, "M4-CG": result_m4cg}


# ===========================================================================
# STAGES 1-3: TRAIN-ONLY TF-IDF/SVD, REUSING STAGE 0'S EXACT PARTITIONS
# ===========================================================================
def _fit_train_only_svd_block(train_text, val_text, prefix, original_vocab_size=None):
    """Fit TF-IDF+SVD on train text only, transform validation text with the
    train-fitted vectorizer/SVD (no refit). Returns (train_df, val_df, diag)
    where diag is a diagnostic dict -- vocabulary size and OOV counts are
    logged for interpretability, NEVER treated as an error condition. Some
    vocabulary shrinkage and some unseen validation tokens are the expected,
    correct behavior of a train-only fit, not a bug."""
    non_empty_train = train_text.str.strip().str.len() > 0
    if non_empty_train.sum() < 10:
        log(f"WARNING: fewer than 10 non-empty train texts for '{prefix}' -- "
            f"returning zero columns for both partitions.")
        cols = {f"{prefix}_{i}": 0.0 for i in range(SVD_N_COMPONENTS)}
        diag = {
            "text_field_prefix": prefix,
            "original_full_corpus_vocab_size": original_vocab_size,
            "train_only_vocab_size": 0,
            "n_val_unique_tokens": 0,
            "n_val_tokens_unseen_in_train_vocab": 0,
            "pct_val_tokens_unseen": None,
            "n_svd_components_generated": 0,
            "note": "fewer than 10 non-empty train texts; zero-filled, no fit performed",
        }
        return (pd.DataFrame(cols, index=train_text.index),
                pd.DataFrame(cols, index=val_text.index), diag)

    vectorizer = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, min_df=TFIDF_MIN_DF,
                                  stop_words="english")
    tfidf_train = vectorizer.fit_transform(train_text)
    tfidf_val = vectorizer.transform(val_text)

    train_only_vocab_size = len(vectorizer.vocabulary_)

    # OOV diagnostic: tokenize validation text with the SAME analyzer
    # (preprocessing + tokenization + stopword removal) the fitted
    # vectorizer uses, then diff against the fitted (train-only,
    # max_features-capped) vocabulary. This counts DISTINCT validation
    # tokens absent from the train vocabulary -- informational only.
    analyzer = vectorizer.build_analyzer()
    val_token_set = set()
    for doc in val_text:
        val_token_set.update(analyzer(doc))
    train_vocab_set = set(vectorizer.vocabulary_.keys())
    n_val_unique_tokens = len(val_token_set)
    n_unseen = len(val_token_set - train_vocab_set)
    pct_unseen = round(100.0 * n_unseen / n_val_unique_tokens, 2) if n_val_unique_tokens > 0 else 0.0

    n_comp = min(SVD_N_COMPONENTS, tfidf_train.shape[1] - 1) if tfidf_train.shape[1] > 1 else 1
    svd = TruncatedSVD(n_components=n_comp, random_state=RANDOM_STATE)
    svd_train = svd.fit_transform(tfidf_train)
    svd_val = svd.transform(tfidf_val)

    train_df = pd.DataFrame(
        svd_train, index=train_text.index, columns=[f"{prefix}_{i}" for i in range(n_comp)]
    )
    val_df = pd.DataFrame(
        svd_val, index=val_text.index, columns=[f"{prefix}_{i}" for i in range(n_comp)]
    )

    diag = {
        "text_field_prefix": prefix,
        "original_full_corpus_vocab_size": original_vocab_size,
        "train_only_vocab_size": train_only_vocab_size,
        "n_val_unique_tokens": n_val_unique_tokens,
        "n_val_tokens_unseen_in_train_vocab": n_unseen,
        "pct_val_tokens_unseen": pct_unseen,
        "n_svd_components_generated": n_comp,
    }
    log(f"[{prefix}] vocab diagnostic: original_full_corpus_vocab_size={original_vocab_size}, "
        f"train_only_vocab_size={train_only_vocab_size}, val_unique_tokens={n_val_unique_tokens}, "
        f"unseen_in_train_vocab={n_unseen} ({pct_unseen}%), svd_components_generated={n_comp} "
        f"-- vocabulary reduction/OOV is expected under train-only fitting, not an error.")

    return train_df, val_df, diag


def build_corrected_group3_columns(df_with_text, train_idx, val_idx, stage_name,
                                    original_vocab_sizes=None):
    """Fit TF-IDF/SVD on TRAIN rows only, transform validation rows. Returns
    (corrected_df, vocab_diagnostics) -- corrected_df is a single in-memory
    dataframe (indexed like the union of train_idx/val_idx) with corrected
    caption_svd_*/hashtag_svd_* columns, same column names as the original
    leaky pipeline so it can be swapped in directly. vocab_diagnostics is a
    list of two dicts (caption, hashtags) documenting vocabulary size and
    OOV behavior for this stage's train-only fit."""
    original_vocab_sizes = original_vocab_sizes or {}
    train_caption = df_with_text.loc[train_idx, "caption"].fillna("")
    val_caption = df_with_text.loc[val_idx, "caption"].fillna("")
    train_hashtag = df_with_text.loc[train_idx, "hashtags"].fillna("")
    val_hashtag = df_with_text.loc[val_idx, "hashtags"].fillna("")

    cap_train_df, cap_val_df, cap_diag = _fit_train_only_svd_block(
        train_caption, val_caption, "caption_svd", original_vocab_sizes.get("caption"))
    hash_train_df, hash_val_df, hash_diag = _fit_train_only_svd_block(
        train_hashtag, val_hashtag, "hashtag_svd", original_vocab_sizes.get("hashtags"))

    cap_diag["stage"] = stage_name
    hash_diag["stage"] = stage_name

    corrected_train = pd.concat([cap_train_df, hash_train_df], axis=1)
    corrected_val = pd.concat([cap_val_df, hash_val_df], axis=1)
    corrected = pd.concat([corrected_train, corrected_val], axis=0)
    return corrected, [cap_diag, hash_diag]


def run_corrected_experiment(exp_name, df_with_text, feature_cols, train_idx, val_idx,
                              split_type, stage_name, original_vocab_sizes=None):
    """Builds an in-memory-only corrected feature frame (original df3 columns
    with ONLY caption_svd_*/hashtag_svd_* replaced by train-only-fit values)
    and reruns the identical model/SHAP procedure on the SAME partition
    Stage 0 already used. No parquet is written at any point."""
    corrected_g3, vocab_diagnostics = build_corrected_group3_columns(
        df_with_text, train_idx, val_idx, stage_name, original_vocab_sizes)

    corrected_df = df_with_text.copy()
    for col in corrected_g3.columns:
        corrected_df.loc[corrected_g3.index, col] = corrected_g3[col]

    if split_type == "row":
        result = _fit_and_shap(exp_name, corrected_df, feature_cols, "viral_score",
                                train_idx, val_idx, time.time())
        result["split_strategy"] = "row-level, stratified (REUSED from Stage 0 M3/M4 partition)"
    else:
        result = _fit_and_shap(exp_name, corrected_df, feature_cols, "viral_score",
                                train_idx, val_idx, time.time())
        result["split_strategy"] = "GroupKFold creator-disjoint (REUSED from Stage 0 M4-CG partition)"

    result["vocab_diagnostics"] = vocab_diagnostics
    del corrected_df
    return result


def summarize_corrected_vs_original(original_results, corrected_results, groups):
    rows = []
    for key in ["M3", "M4", "M4-CG"]:
        orig = original_results[key]
        corr = corrected_results[key]
        orig_r2 = orig["lgb_metrics"]["R2"]
        corr_r2 = corr["lgb_metrics"]["R2"]

        orig_shap = grouped_shap_from_result(orig, groups).set_index("feature_group")
        corr_shap = grouped_shap_from_result(corr, groups).set_index("feature_group")

        orig_rank = orig_shap["pct_of_total_shap"].sort_values(ascending=False).index.tolist()
        corr_rank = corr_shap["pct_of_total_shap"].sort_values(ascending=False).index.tolist()

        rows.append({
            "config": key,
            "original_R2": orig_r2,
            "corrected_R2": corr_r2,
            "delta_R2": corr_r2 - orig_r2,
            "original_rank_order": " > ".join(r.replace("Group ", "G") for r in orig_rank),
            "corrected_rank_order": " > ".join(r.replace("Group ", "G") for r in corr_rank),
            "rank_changed": orig_rank != corr_rank,
        })

        for gname in ["Group 1", "Group 2", "Group 3", "Group 4"]:
            rows[-1][f"{gname}_orig_pct_shap"] = orig_shap.loc[gname, "pct_of_total_shap"]
            rows[-1][f"{gname}_corrected_pct_shap"] = corr_shap.loc[gname, "pct_of_total_shap"]
            rows[-1][f"{gname}_delta_pct_shap"] = (
                corr_shap.loc[gname, "pct_of_total_shap"] - orig_shap.loc[gname, "pct_of_total_shap"]
            )

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(OUTPUT_DIR / "corrected_vs_original_comparison_summary.csv", index=False)
    return summary_df


# ===========================================================================
# MAIN
# ===========================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Phase 7: TF-IDF/SVD leakage verification (independent, read-only)."
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Run data loading, feature-alignment validation, join validation, and the "
             "TF-IDF/SVD fidelity diagnostic only. Skips ALL model training (Stage 0 and "
             "Stages 1-3)."
    )
    args = parser.parse_args()

    log("=== PHASE 7: TF-IDF/SVD LEAKAGE VERIFICATION START ===")
    log(f"Mode: {'DRY RUN (structural validation only)' if args.dry_run else 'FULL RUN'}")

    # --- Step 1 ---
    df3, feature_dict_lookup = load_phase3_output()

    # --- Step 2 ---
    groups = get_group_feature_lists(df3, feature_dict_lookup)
    m_features = build_m1_to_m4_feature_lists(groups)

    # --- Step 3: MANDATORY feature-alignment validation, before ANY model training ---
    alignment_ok, alignment_report = validate_feature_alignment(groups, m_features)
    if not alignment_ok:
        stop_with_failure_report("Feature-alignment validation failed", alignment_report)

    # --- Step 4: raw text reload + join + join validation (in-memory only) ---
    raw_text_df = load_raw_text()
    df_with_text, join_ok, join_report = join_and_validate_text(df3, raw_text_df)
    if not join_ok:
        stop_with_failure_report("Join validation failed", join_report)

    fidelity_report, original_vocab_sizes = tfidf_svd_fidelity_diagnostic(df_with_text)

    if args.dry_run:
        log("DRY RUN COMPLETE: feature-alignment validation, join validation, and TF-IDF/SVD "
            "fidelity diagnostic all passed. Model training (Stage 0 and Stages 1-3) was "
            "SKIPPED per --dry-run. Re-run without --dry-run to execute the full pipeline.")
        write_log_file()
        return

    # --- Step 5: STAGE 0 reproduction gate ---
    stage0_ok, stage0_checks, stage0_results = run_stage0(df3, m_features)
    if not stage0_ok:
        failure_lines = [
            f"{row['config']}: reproduced={row['reproduced_R2']:.4f}, "
            f"baseline={row['verified_baseline_R2']:.4f}, diff={row['abs_diff']:.4f} "
            f"(tolerance={row['tolerance']})"
            for _, row in stage0_checks.iterrows() if not row["pass"]
        ]
        stop_with_failure_report(
            "Stage 0 reproduction gate failed -- data alignment problem suspected",
            failure_lines
        )

    log("Stage 0 PASSED. Proceeding to Stages 1-3 (train-only TF-IDF/SVD).")

    # --- Step 6: Stages 1-3, reusing Stage 0's exact partitions ---
    corrected_m3 = run_corrected_experiment(
        "M3_PlusTextEmotional_corrected", df_with_text, m_features["M3"],
        stage0_results["M3"]["train_idx"], stage0_results["M3"]["val_idx"], split_type="row",
        stage_name="M3_corrected", original_vocab_sizes=original_vocab_sizes,
    )
    pd.DataFrame([corrected_m3["lgb_metrics"]]).to_csv(
        OUTPUT_DIR / "stage1_M3_corrected_metrics.csv", index=False)
    grouped_shap_from_result(corrected_m3, groups).to_csv(
        OUTPUT_DIR / "stage1_M3_corrected_grouped_shap.csv", index=False)

    corrected_m4 = run_corrected_experiment(
        "M4_FullMultimodal_corrected", df_with_text, m_features["M4"],
        stage0_results["M4"]["train_idx"], stage0_results["M4"]["val_idx"], split_type="row",
        stage_name="M4_corrected", original_vocab_sizes=original_vocab_sizes,
    )
    pd.DataFrame([corrected_m4["lgb_metrics"]]).to_csv(
        OUTPUT_DIR / "stage2_M4_corrected_metrics.csv", index=False)
    grouped_shap_from_result(corrected_m4, groups).to_csv(
        OUTPUT_DIR / "stage2_M4_corrected_grouped_shap.csv", index=False)

    corrected_m4cg = run_corrected_experiment(
        "M4CG_corrected", df_with_text, m_features["M4"],
        stage0_results["M4-CG"]["train_idx"], stage0_results["M4-CG"]["val_idx"],
        split_type="creator_disjoint",
        stage_name="M4CG_corrected", original_vocab_sizes=original_vocab_sizes,
    )
    pd.DataFrame([corrected_m4cg["lgb_metrics"]]).to_csv(
        OUTPUT_DIR / "stage3_M4CG_corrected_metrics.csv", index=False)
    grouped_shap_from_result(corrected_m4cg, groups).to_csv(
        OUTPUT_DIR / "stage3_M4CG_corrected_grouped_shap.csv", index=False)

    all_vocab_diagnostics = (
        corrected_m3["vocab_diagnostics"] + corrected_m4["vocab_diagnostics"]
        + corrected_m4cg["vocab_diagnostics"]
    )
    pd.DataFrame(all_vocab_diagnostics).to_csv(
        OUTPUT_DIR / "stage1-3_tfidf_svd_vocabulary_diagnostics.csv", index=False)
    log("Wrote stage1-3_tfidf_svd_vocabulary_diagnostics.csv "
        "(vocabulary reduction/OOV counts are diagnostic only, not treated as errors)")

    summary_df = summarize_corrected_vs_original(
        stage0_results,
        {"M3": corrected_m3, "M4": corrected_m4, "M4-CG": corrected_m4cg},
        groups,
    )
    log("\n" + summary_df.to_string(index=False))

    log("=== PHASE 7 COMPLETE ===")
    write_log_file()


if __name__ == "__main__":
    main()
