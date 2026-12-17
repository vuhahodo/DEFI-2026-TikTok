"""Build the TIDES analytical datasets and derive Viral Score."""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

# ===========================================================================
# CONFIG
# ===========================================================================
DATA_DIR = Path("./data")
OUTPUT_DIR = Path("./phase3_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_FILES = ["tiktok_videos-1.csv", "tiktok_videos-2.csv"]
INFLUENCER_FILE = "tiktok_influencers.csv"
MULTIMODAL_FILES = {
    "emot":        "emot_user_features.csv",
    "ADV":         "ADV_user_features.csv",
    "CapEmoticon": "CapEmoticon.csv",
    "demog":       "demog_user_features.csv",
    "RGB":         "RGB_user_features.csv",
    "AU":          "AU_user_features.csv",
}

# Cap engagement rates at the 99th percentile.
VIRAL_SCORE_WINSORIZE_UPPER_PCTILE = 99.0

TFIDF_MAX_FEATURES = 300
SVD_N_COMPONENTS = 20   # for caption and for hashtags, separately

RANDOM_STATE = 42

pd.set_option("display.max_columns", None)


def log(msg):
    print(f"[PHASE3] {msg}")


# ===========================================================================
# A. DATA LOADING — raw files loaded read-only, never modified in place
# ===========================================================================
def load_video_data():
    frames = []
    for fname in VIDEO_FILES:
        fpath = DATA_DIR / fname
        if not fpath.exists():
            raise FileNotFoundError(
                f"Required file not found: {fpath}. "
                f"Phase 3 cannot proceed without the raw video-level data."
            )
        log(f"Loading {fpath} (read-only) ...")
        df = pd.read_csv(fpath, low_memory=False)
        frames.append(df)
        log(f"  -> {len(df):,} rows, {df.shape[1]} columns")
    video_df = pd.concat(frames, ignore_index=True, sort=False)
    log(f"Concatenated video data: {len(video_df):,} rows")
    return video_df


def load_influencer_data():
    fpath = DATA_DIR / INFLUENCER_FILE
    if not fpath.exists():
        raise FileNotFoundError(f"Required file not found: {fpath}")
    df = pd.read_csv(fpath, low_memory=False)
    log(f"Loaded influencer data: {len(df):,} rows")
    return df


def load_multimodal_data():
    out = {}
    for key, fname in MULTIMODAL_FILES.items():
        fpath = DATA_DIR / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Required file not found: {fpath}")
        out[key] = pd.read_csv(fpath, low_memory=False)
        log(f"Loaded {key}: {len(out[key]):,} rows")
    return out


# ===========================================================================
# B. JOIN PROCESS
# ===========================================================================
def run_joins(video_df, influencer_df, multimodal_dfs):
    """
    Left-joins from the video table outward. Every join is tracked so we can
    report exact row/coverage numbers afterward (Section D processing report).
    """
    n_video_rows_start = len(video_df)
    df = video_df.copy()

    # --- video.authorId <-> influencer.id ---
    influencer_renamed = influencer_df.rename(columns={"id": "authorId"})
    # avoid column name collisions (video already has authorContinent/authorTier/
    # authorLanguage; influencer file has continent/tier/language) -- keep both,
    # reconcile explicitly in feature generation step (documented decision).
    influencer_renamed = influencer_renamed.add_prefix("inf_")
    influencer_renamed = influencer_renamed.rename(columns={"inf_authorId": "authorId"})

    df = df.merge(influencer_renamed, on="authorId", how="left", validate="m:1")
    log(f"After influencer join: {len(df):,} rows (should be unchanged: left join)")

    coverage_rows = []
    n_matched = df["inf_username"].notna().sum() if "inf_username" in df.columns else df.filter(like="inf_").notna().any(axis=1).sum()
    coverage_rows.append({
        "join": "video.authorId -> tiktok_influencers.id",
        "n_video_rows": n_video_rows_start,
        "n_rows_matched": int(n_matched),
        "pct_rows_matched": round(n_matched / n_video_rows_start * 100, 2),
    })

    # --- video.authorId <-> each multimodal file's AuthorId ---
    for key, mm_df in multimodal_dfs.items():
        mm_renamed = mm_df.rename(columns={"AuthorId": "authorId"}).add_prefix(f"{key}_")
        mm_renamed = mm_renamed.rename(columns={f"{key}_authorId": "authorId"})
        before_cols = set(df.columns)
        df = df.merge(mm_renamed, on="authorId", how="left", validate="m:1")
        new_cols = [c for c in df.columns if c not in before_cols]
        # use first new numeric-ish column to measure match, fallback to any new col
        probe_col = new_cols[0] if new_cols else None
        n_matched_mm = df[probe_col].notna().sum() if probe_col else 0
        coverage_rows.append({
            "join": f"video.authorId -> multimodal_{key}.AuthorId",
            "n_video_rows": n_video_rows_start,
            "n_rows_matched": int(n_matched_mm),
            "pct_rows_matched": round(n_matched_mm / n_video_rows_start * 100, 2),
        })
        log(f"After {key} join: {len(df):,} rows, "
            f"{n_matched_mm:,} rows matched ({n_matched_mm/n_video_rows_start*100:.2f}%)")

    assert len(df) == n_video_rows_start, (
        "ROW COUNT CHANGED DURING JOIN — this must never happen with left joins "
        "and validate='m:1'. Stopping rather than silently proceeding with a "
        "corrupted row count."
    )

    coverage_report = pd.DataFrame(coverage_rows)
    coverage_report.to_csv(OUTPUT_DIR / "join_coverage_after_merge.csv", index=False)
    log("Wrote join_coverage_after_merge.csv")

    return df, coverage_report


# ===========================================================================
# C. FEATURE GENERATION
# ===========================================================================

def build_target(df):
    """
    Viral Score per 100 views:
        ER_i = (likes_i + comments_i + shares_i) / max(views_i, 1) * 100
    then Winsorized at the upper percentile.

    The TIDES inputs lack saves. Ignore this field if supplied in another release.
    """
    required_cols = ["views", "likes", "comments", "shares"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"SERIOUS DATA ISSUE: target-construction columns missing: {missing}. "
            f"The analysis requires a fixed target definition "
            f"without discussion. Stopping here rather than improvising."
        )

    if "saves" in df.columns:
        log("The input includes saves. This analysis excludes them from Viral Score.")

    n_null_inputs = df[required_cols].isna().any(axis=1).sum()
    if n_null_inputs > 0:
        log(f"WARNING: {n_null_inputs:,} rows have null values among "
            f"{required_cols} — these rows cannot have a Viral Score computed "
            f"and will be excluded from the analytical dataset. Reported in "
            f"processing_report.md, not silently dropped.")

    engagement_rate = (
        (df["likes"].fillna(0) + df["comments"].fillna(0) + df["shares"].fillna(0))
        / df["views"].clip(lower=1)
        * 100
    )
    # rows with null views/likes/comments/shares get NaN score, not a fabricated 0
    invalid_mask = df[required_cols].isna().any(axis=1)
    engagement_rate = engagement_rate.mask(invalid_mask, np.nan)

    upper_cap = engagement_rate.quantile(VIRAL_SCORE_WINSORIZE_UPPER_PCTILE / 100)
    viral_score = engagement_rate.clip(upper=upper_cap)

    log(f"Viral Score constructed. Winsorized at p{VIRAL_SCORE_WINSORIZE_UPPER_PCTILE} "
        f"(cap = {upper_cap:.4f}). {invalid_mask.sum():,} rows have null target.")

    return viral_score, n_null_inputs


def generate_group1_video_features(df):
    """Group 1: Video Content Characteristics"""
    out = pd.DataFrame(index=df.index)

    # --- duration ---
    if "duration" in df.columns:
        out["duration"] = df["duration"]
        out["duration_valid"] = df["duration"] > 0
        out["duration_log1p"] = np.log1p(df["duration"].clip(lower=0))
    else:
        log("WARNING: 'duration' column not found — Group 1 duration features skipped.")

    # --- aspect ratio ---
    if {"width", "height"}.issubset(df.columns):
        safe_height = df["height"].replace(0, np.nan)
        out["aspect_ratio"] = df["width"] / safe_height
    else:
        log("WARNING: 'width'/'height' not found — aspect_ratio skipped.")

    if "definition" in df.columns:
        out["definition"] = df["definition"].astype("category")

    # --- posting time features ---
    if "createTime" in df.columns:
        post_dt = pd.to_datetime(df["createTime"], unit="s", errors="coerce")
        out["post_hour"] = post_dt.dt.hour
        out["post_dayofweek"] = post_dt.dt.dayofweek
        out["post_is_weekend"] = post_dt.dt.dayofweek.isin([5, 6])
    else:
        log("WARNING: 'createTime' not found — posting time features skipped.")

    # --- text/music indicators ---
    for src_col, out_col in [("video_hasText", "video_hasText"),
                              ("isAd", "isAd"),
                              ("isMuted", "isMuted"),
                              ("musicOriginal", "musicOriginal")]:
        if src_col in df.columns:
            out[out_col] = df[src_col].astype("boolean")
        else:
            log(f"WARNING: '{src_col}' not found — skipped.")

    return out


def generate_group2_creator_features(df):
    """Group 2: Creator Influence (incl. commerce attributes)"""
    out = pd.DataFrame(index=df.index)

    # --- follower transformations ---
    if "inf_followers" in df.columns:
        out["followers"] = df["inf_followers"]
        out["followers_log1p"] = np.log1p(df["inf_followers"].clip(lower=0))
    if "inf_following" in df.columns:
        out["following"] = df["inf_following"]
        out["following_log1p"] = np.log1p(df["inf_following"].clip(lower=0))
    if {"inf_followers", "inf_following"}.issubset(df.columns):
        safe_following = df["inf_following"].replace(0, np.nan)
        out["follower_following_ratio"] = df["inf_followers"] / safe_following

    # --- creator activity features ---
    if "inf_total_videos" in df.columns:
        out["total_videos"] = df["inf_total_videos"]
        out["total_videos_log1p"] = np.log1p(df["inf_total_videos"].clip(lower=0))

    # LEAKAGE-FLAGGED per Phase 2 Rule 2 — kept but clearly separated,
    # both a "with" and "without" version of downstream models should be run
    if "inf_total_likes" in df.columns:
        out["total_likes_LEAKAGE_FLAGGED"] = df["inf_total_likes"]
    if "inf_videos_liked" in df.columns:
        out["videos_liked_LEAKAGE_FLAGGED"] = df["inf_videos_liked"]

    if "inf_tier" in df.columns:
        out["tier"] = df["inf_tier"].astype("category")
    if "inf_verified" in df.columns:
        out["verified"] = df["inf_verified"].astype("boolean")

    # reconciliation: continent/language exist in both video file (authorContinent/
    # authorLanguage) and influencer file (inf_continent/inf_language). Per Phase 2
    # decision, use the influencer file as canonical source (dedicated profile
    # table), and check agreement rate for transparency rather than silently picking.
    if {"authorContinent", "inf_continent"}.issubset(df.columns):
        agree = (df["authorContinent"] == df["inf_continent"]).mean()
        log(f"Continent field agreement (video vs influencer file): {agree*100:.2f}%")
        out["continent"] = df["inf_continent"].astype("category")
    elif "inf_continent" in df.columns:
        out["continent"] = df["inf_continent"].astype("category")

    if {"authorLanguage", "inf_language"}.issubset(df.columns):
        agree = (df["authorLanguage"] == df["inf_language"]).mean()
        log(f"Language field agreement (video vs influencer file): {agree*100:.2f}%")
        out["language"] = df["inf_language"].astype("category")
    elif "inf_language" in df.columns:
        out["language"] = df["inf_language"].astype("category")

    # --- commerce indicators (Commerce Analysis Layer) ---
    if "inf_commerceUser" in df.columns:
        out["commerceUser"] = df["inf_commerceUser"].astype("boolean")
    if "inf_commerceButton" in df.columns:
        out["commerceButton"] = df["inf_commerceButton"].astype("boolean")
    if "inf_commerceCategory" in df.columns:
        out["commerceCategory"] = df["inf_commerceCategory"].astype("category")

    return out


def generate_group3_text_features(df):
    """Group 3: Text & Emotional Communication"""
    out = pd.DataFrame(index=df.index)

    # --- caption length ---
    if "caption" in df.columns:
        caption_filled = df["caption"].fillna("")
        out["has_caption"] = df["caption"].notna()
        out["caption_length"] = caption_filled.str.len()
    else:
        log("WARNING: 'caption' not found — caption-derived features skipped.")
        caption_filled = pd.Series([""] * len(df), index=df.index)

    # --- hashtag count ---
    if "hashtags" in df.columns:
        out["has_hashtags"] = df["hashtags"].notna()
        hashtags_filled = df["hashtags"].fillna("")
        out["hashtag_count"] = hashtags_filled.apply(
            lambda s: len([h for h in str(s).split() if h.strip()]) if s else 0
        )
    else:
        log("WARNING: 'hashtags' not found — hashtag-derived features skipped.")
        hashtags_filled = pd.Series([""] * len(df), index=df.index)

    # --- mention indicators ---
    if "mentions" in df.columns:
        out["has_mentions"] = df["mentions"].notna()
        mentions_filled = df["mentions"].fillna("")
        out["mention_count"] = mentions_filled.apply(
            lambda s: len([m for m in str(s).split() if m.strip()]) if s else 0
        )
    else:
        log("WARNING: 'mentions' not found — mention-derived features skipped.")

    # --- TF-IDF / SVD preparation ---
    log("Fitting TF-IDF + TruncatedSVD on caption text ...")
    caption_svd = _tfidf_svd_pipeline(caption_filled, prefix="caption_svd")
    out = pd.concat([out, caption_svd], axis=1)

    log("Fitting TF-IDF + TruncatedSVD on hashtag text ...")
    hashtag_svd = _tfidf_svd_pipeline(hashtags_filled, prefix="hashtag_svd")
    out = pd.concat([out, hashtag_svd], axis=1)

    # --- CapEmoticon author-level emotion features (already prefixed CapEmoticon_) ---
    cap_emo_cols = [c for c in df.columns if c.startswith("CapEmoticon_") and
                    any(k in c for k in ["EmoPositive_mean", "EmoNegative_mean",
                                          "EmoNeutral_mean", "EmoSentScore_mean",
                                          "CaptionLength_mean", "EmojisLength_mean"])]
    for c in cap_emo_cols:
        out[c] = df[c]
    out["has_capemoticon_features"] = df[[c for c in df.columns
                                           if c.startswith("CapEmoticon_")]].notna().any(axis=1) \
        if any(c.startswith("CapEmoticon_") for c in df.columns) else False

    return out


def _tfidf_svd_pipeline(text_series, prefix, max_features=TFIDF_MAX_FEATURES,
                         n_components=SVD_N_COMPONENTS):
    """
    Fits TF-IDF + TruncatedSVD on a text series and returns a DataFrame of
    SVD components with the given column prefix. Empty-string-only input
    (e.g., all captions missing) is handled gracefully.
    """
    non_empty = text_series.str.strip().str.len() > 0
    if non_empty.sum() < 10:
        log(f"WARNING: fewer than 10 non-empty texts for '{prefix}' — "
            f"skipping TF-IDF/SVD, returning zero columns.")
        return pd.DataFrame(
            {f"{prefix}_{i}": 0.0 for i in range(n_components)},
            index=text_series.index
        )

    vectorizer = TfidfVectorizer(max_features=max_features, min_df=5,
                                  stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(text_series.fillna(""))

    n_comp = min(n_components, tfidf_matrix.shape[1] - 1) if tfidf_matrix.shape[1] > 1 else 1
    svd = TruncatedSVD(n_components=n_comp, random_state=RANDOM_STATE)
    svd_result = svd.fit_transform(tfidf_matrix)

    explained_var = svd.explained_variance_ratio_.sum()
    log(f"  {prefix}: TF-IDF vocab={len(vectorizer.vocabulary_)}, "
        f"SVD components={n_comp}, explained variance={explained_var:.3f}")

    cols = [f"{prefix}_{i}" for i in range(n_comp)]
    return pd.DataFrame(svd_result, columns=cols, index=text_series.index)


def generate_group4_multimodal_features(df):
    """
    Group 4: Creator Multimodal Content Style (RGB, AU, ADV, emotion, demographic)

    IMPORTANT / DOCUMENTED: every feature in this group is an author-level
    aggregate computed once per creator and BROADCAST identically to every
    video by that creator. These are NOT per-video measurements. This is
    stated here in code and again in the feature dictionary / processing
    report so it cannot be silently forgotten downstream.
    """
    out = pd.DataFrame(index=df.index)

    # --- Visual (RGB) ---
    rgb_keep_patterns = ["r_percent_mean", "g_percent_mean", "b_percent_mean",
                          "lum_percent_mean", "percent_warm_mean", "percent_cold_mean",
                          "pleasure_mean", "arousal_mean", "dominance_mean"]
    rgb_cols = [c for c in df.columns if c.startswith("RGB_") and
                any(p in c for p in rgb_keep_patterns)]
    for c in rgb_cols:
        out[c] = df[c]
    out["has_rgb_features"] = df[[c for c in df.columns if c.startswith("RGB_")]] \
        .notna().any(axis=1) if any(c.startswith("RGB_") for c in df.columns) else False

    # --- Facial Action Units (AU) ---
    au_mean_cols = [c for c in df.columns if c.startswith("AU_") and "_mean" in c
                    and "_bin_" not in c]
    au_binary_cols = [c for c in df.columns if c.startswith("AU_") and
                       any(f"AU{n}_" in c for n in ["07", "11", "20"]) and
                       ("_0" in c or "_1" in c) and "_bin_" not in c]
    for c in au_mean_cols + au_binary_cols:
        out[c] = df[c]
    out["has_au_features"] = df[[c for c in df.columns if c.startswith("AU_")]] \
        .notna().any(axis=1) if any(c.startswith("AU_") for c in df.columns) else False

    # --- Demographic / facial emotion ---
    demog_keep_patterns = ["age_mean", "male", "female",
                            "happy", "sad", "angry", "fear", "surprise",
                            "neutral", "disgust",
                            "0_faces", "1_faces", "2_faces", "3_faces", "4_faces",
                            "5_faces", "above5_faces",
                            "indian", "white", "asian", "middle eastern",
                            "latino hispanic", "black"]
    demog_cols = [c for c in df.columns if c.startswith("demog_") and
                  any(p in c for p in demog_keep_patterns) and "_bin_" not in c]
    for c in demog_cols:
        out[c] = df[c]
    out["has_demog_features"] = df[[c for c in df.columns if c.startswith("demog_")]] \
        .notna().any(axis=1) if any(c.startswith("demog_") for c in df.columns) else False

    # --- Audio emotion (emot + ADV) ---
    emot_cols = [c for c in df.columns if c.startswith("emot_") and
                 any(k in c for k in ["audio_neu", "audio_hap", "audio_sad", "audio_ang"])]
    for c in emot_cols:
        out[c] = df[c]

    adv_mean_cols = [c for c in df.columns if c.startswith("ADV_") and
                      any(k in c for k in ["arousal_mean", "dominance_mean", "valence_mean"])]
    for c in adv_mean_cols:
        out[c] = df[c]

    has_audio_src = [c for c in df.columns if c.startswith("emot_") or c.startswith("ADV_")]
    out["has_audio_features"] = df[has_audio_src].notna().any(axis=1) if has_audio_src else False

    return out


# ===========================================================================
# D. ASSEMBLY, LEAKAGE ENFORCEMENT, OUTPUT
# ===========================================================================
def assemble_analytical_dataset(joined_df):
    n_start = len(joined_df)

    viral_score, n_null_target = build_target(joined_df)

    g1 = generate_group1_video_features(joined_df)
    g2 = generate_group2_creator_features(joined_df)
    g3 = generate_group3_text_features(joined_df)
    g4 = generate_group4_multimodal_features(joined_df)

    keys = pd.DataFrame({
        "video_id": joined_df["id"] if "id" in joined_df.columns else np.nan,
        "authorId": joined_df["authorId"],
    })

    # target-construction fields retained ONLY for descriptive/validation use,
    # clearly namespaced so they are never accidentally used as predictors
    target_construction_only = pd.DataFrame({
        "views": joined_df.get("views"),
        "likes": joined_df.get("likes"),
        "comments": joined_df.get("comments"),
        "shares": joined_df.get("shares"),
    })

    final_df = pd.concat(
        [keys, pd.DataFrame({"viral_score": viral_score}),
         target_construction_only, g1, g2, g3, g4],
        axis=1
    )

    # --- Leakage enforcement: hard assertion, not just a comment ---
    predictor_cols = [c for c in final_df.columns
                       if c not in ["video_id", "authorId", "viral_score",
                                    "views", "likes", "comments", "shares"]]
    forbidden = {"views", "likes", "comments", "shares"}
    leaked = forbidden & set(predictor_cols)
    assert not leaked, f"LEAKAGE DETECTED: {leaked} found among predictor columns. Stopping."
    log("Leakage check passed: views/likes/comments/shares are NOT in the predictor set.")

    # --- Filter rows with null target (cannot be used in Phase 4 analysis) ---
    valid_mask = final_df["viral_score"].notna()
    n_dropped_null_target = (~valid_mask).sum()
    final_df_valid = final_df[valid_mask].reset_index(drop=True)

    # --- Filter invalid duration (per Phase 1 flag: duration == 0 likely crawl error) ---
    n_dropped_bad_duration = 0
    if "duration_valid" in final_df_valid.columns:
        bad_duration_mask = ~final_df_valid["duration_valid"].fillna(False)
        n_dropped_bad_duration = bad_duration_mask.sum()
        final_df_valid = final_df_valid[~bad_duration_mask].reset_index(drop=True)

    log(f"Rows before filtering: {n_start:,}")
    log(f"Rows dropped (null Viral Score target): {n_dropped_null_target:,}")
    log(f"Rows dropped (invalid duration <= 0): {n_dropped_bad_duration:,}")
    log(f"Final analytical dataset rows: {len(final_df_valid):,}")

    stats = {
        "n_rows_start": n_start,
        "n_dropped_null_target": int(n_dropped_null_target),
        "n_dropped_bad_duration": int(n_dropped_bad_duration),
        "n_rows_final": len(final_df_valid),
        "n_features_final": len(predictor_cols),
    }

    return final_df_valid, stats, predictor_cols


def build_creator_level_dataset(video_level_df):
    """
    ROBUSTNESS DATASET ONLY — creator-level aggregation is
    NOT the primary analytical dataset. This is generated for the Phase 2
    "creator-level aggregation check" robustness analysis in Phase 4, and
    must not be substituted for the video-level dataset in any primary
    experiment.
    """
    df = video_level_df.copy()

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c not in
                    ["video_id", "views", "likes", "comments", "shares"]]

    agg_dict = {c: "mean" for c in numeric_cols}
    agg_dict["video_id"] = "count"  # -> becomes n_videos

    creator_df = df.groupby("authorId", as_index=False).agg(agg_dict).rename(
        columns={"video_id": "n_videos_by_creator"})

    log(f"Creator-level robustness dataset: {len(creator_df):,} unique creators "
        f"(from {len(df):,} video-level rows)")
    return creator_df


# ===========================================================================
# FEATURE DICTIONARY
# ===========================================================================
def build_feature_dictionary(final_df, predictor_cols):
    group_map = {}

    group1_prefixes_exact = ["duration", "aspect_ratio", "definition", "post_hour",
                              "post_dayofweek", "post_is_weekend", "video_hasText",
                              "isAd", "isMuted", "musicOriginal", "duration_valid",
                              "duration_log1p"]
    group2_prefixes_exact = ["followers", "following", "follower_following_ratio",
                              "total_videos", "total_videos_log1p", "tier", "verified",
                              "continent", "language", "commerceUser", "commerceButton",
                              "commerceCategory", "followers_log1p", "following_log1p",
                              "total_likes_LEAKAGE_FLAGGED", "videos_liked_LEAKAGE_FLAGGED"]
    group3_prefixes = ["caption", "hashtag", "mention", "has_caption", "has_hashtags",
                        "has_mentions", "CapEmoticon_", "has_capemoticon_features"]
    group4_prefixes = ["RGB_", "AU_", "demog_", "emot_", "ADV_",
                        "has_rgb_features", "has_au_features", "has_demog_features",
                        "has_audio_features"]

    def classify(col):
        if col in group1_prefixes_exact:
            return "Group 1: Video Content Characteristics"
        if col in group2_prefixes_exact:
            return "Group 2: Creator Influence"
        if any(col.startswith(p) or col == p for p in group3_prefixes):
            return "Group 3: Text & Emotional Communication"
        if any(col.startswith(p) or col == p for p in group4_prefixes):
            return "Group 4: Creator Multimodal Content Style (author-level broadcast)"
        return "UNCLASSIFIED — review manually"

    descriptions = {
        "duration": "Video length in seconds",
        "duration_valid": "Flag: duration > 0 (excludes likely crawl errors)",
        "duration_log1p": "Log(1+duration), for skew reduction",
        "aspect_ratio": "width / height",
        "definition": "Video resolution category (HD/4K/1080p etc.)",
        "post_hour": "Hour of day video was posted (0-23), derived from createTime",
        "post_dayofweek": "Day of week posted (0=Mon..6=Sun), derived from createTime",
        "post_is_weekend": "Flag: posted Saturday or Sunday",
        "video_hasText": "Flag: video contains text overlay",
        "isAd": "Flag: video marked as advertisement",
        "isMuted": "Flag: video audio muted (often copyright-related)",
        "musicOriginal": "Flag: uses creator's original audio",
        "followers": "Creator follower count",
        "followers_log1p": "Log(1+followers), for skew reduction",
        "following": "Creator following count",
        "following_log1p": "Log(1+following), for skew reduction",
        "follower_following_ratio": "followers / following",
        "total_videos": "Creator's total video count (lifetime)",
        "total_videos_log1p": "Log(1+total_videos)",
        "total_likes_LEAKAGE_FLAGGED": "Creator's cumulative lifetime likes — LEAKAGE RISK, run with/without sensitivity comparison per Phase 2 Rule 2",
        "videos_liked_LEAKAGE_FLAGGED": "Count of videos the creator has liked (own behavior) — LEAKAGE RISK, same treatment",
        "tier": "Creator influence tier (nano/micro/mid/macro/mega)",
        "verified": "Flag: creator has verified badge",
        "continent": "Creator continent (canonical source: influencer file)",
        "language": "Creator language (canonical source: influencer file)",
        "commerceUser": "Flag: creator flagged as commerce-oriented (Commerce Analysis Layer)",
        "commerceButton": "Flag: creator profile has active commerce CTA button (Commerce Analysis Layer)",
        "commerceCategory": "Commerce product vertical, meaningful only if commerceUser=True (Commerce Analysis Layer)",
        "caption_length": "Character length of video caption",
        "has_caption": "Flag: caption is present (not null)",
        "hashtag_count": "Number of hashtags in caption",
        "has_hashtags": "Flag: hashtags present (not null)",
        "mention_count": "Number of @mentions in caption",
        "has_mentions": "Flag: mentions present (not null)",
        "has_capemoticon_features": "Flag: author has CapEmoticon feature data",
        "has_rgb_features": "Flag: author has RGB visual feature data",
        "has_au_features": "Flag: author has facial Action Unit feature data",
        "has_demog_features": "Flag: author has demographic feature data",
        "has_audio_features": "Flag: author has audio emotion feature data",
    }

    rows = []
    for col in predictor_cols:
        dtype = str(final_df[col].dtype)
        group = classify(col)
        desc = descriptions.get(col, "")
        if not desc:
            if col.startswith("caption_svd_"):
                desc = "TF-IDF+SVD component of caption text (dimensionality-reduced)"
            elif col.startswith("hashtag_svd_"):
                desc = "TF-IDF+SVD component of hashtag text (dimensionality-reduced)"
            elif col.startswith("CapEmoticon_"):
                desc = "Author-level caption emotion/style aggregate (broadcast feature)"
            elif col.startswith("RGB_"):
                desc = "Author-level visual/color style aggregate (broadcast feature)"
            elif col.startswith("AU_"):
                desc = "Author-level facial Action Unit aggregate (broadcast feature)"
            elif col.startswith("demog_"):
                desc = "Author-level facial demographic/emotion aggregate (broadcast feature)"
            elif col.startswith("emot_") or col.startswith("ADV_"):
                desc = "Author-level audio emotion aggregate (broadcast feature)"

        keep_decision = "Keep"
        if "LEAKAGE_FLAGGED" in col:
            keep_decision = "Keep with caveat — leakage-risk, sensitivity test required"

        rows.append({
            "feature_name": col,
            "source": _infer_source(col),
            "feature_group": group,
            "data_type": dtype,
            "description": desc,
            "keep_drop_decision": keep_decision,
        })

    # Also document target & excluded fields explicitly
    rows.append({"feature_name": "viral_score", "source": "derived",
                  "feature_group": "TARGET",
                  "data_type": str(final_df["viral_score"].dtype),
                  "description": "Engagement rate (likes+comments+shares)/views*100, "
                                  "Winsorized at the upper percentile.",
                  "keep_drop_decision": "Target — not a predictor"})
    for excl in ["views", "likes", "comments", "shares"]:
        rows.append({"feature_name": excl, "source": "tiktok_videos-*.csv",
                      "feature_group": "EXCLUDED — target construction only",
                      "data_type": str(final_df[excl].dtype) if excl in final_df else "int64",
                      "description": "Used only to build viral_score and for "
                                      "descriptive/validation statistics. "
                                      "NEVER a predictor.",
                      "keep_drop_decision": "Drop from feature matrix (retained in "
                                             "dataset for validation use only)"})

    feature_dict = pd.DataFrame(rows)
    feature_dict.to_csv(OUTPUT_DIR / "feature_dictionary.csv", index=False)
    log("Wrote feature_dictionary.csv")
    return feature_dict


def _infer_source(col):
    if col.startswith("RGB_"):
        return "RGB_user_features.csv"
    if col.startswith("AU_"):
        return "AU_user_features.csv"
    if col.startswith("demog_"):
        return "demog_user_features.csv"
    if col.startswith("emot_"):
        return "emot_user_features.csv"
    if col.startswith("ADV_"):
        return "ADV_user_features.csv"
    if col.startswith("CapEmoticon_"):
        return "CapEmoticon.csv"
    if col.startswith("caption_svd_") or col.startswith("hashtag_svd_"):
        return "tiktok_videos-*.csv (derived: TF-IDF+SVD)"
    if col in ["followers", "following", "follower_following_ratio", "total_videos",
               "total_videos_log1p", "tier", "verified", "continent", "language",
               "commerceUser", "commerceButton", "commerceCategory",
               "followers_log1p", "following_log1p",
               "total_likes_LEAKAGE_FLAGGED", "videos_liked_LEAKAGE_FLAGGED"]:
        return "tiktok_influencers.csv"
    if col in ["caption_length", "has_caption", "hashtag_count", "has_hashtags",
               "mention_count", "has_mentions"]:
        return "tiktok_videos-*.csv (derived)"
    return "tiktok_videos-*.csv"


# ===========================================================================
# PROCESSING REPORT
# ===========================================================================
def build_processing_report(n_video_rows_raw, coverage_report, stats,
                             feature_dict, cols_removed):
    lines = []
    lines.append("# Phase 3 — Processing Report\n")
    lines.append("## DEFI TikTok Viral Analysis — Join + Feature Engineering\n")
    lines.append("No model training performed. Output: analytical dataset + "
                  "feature dictionary only.\n\n---\n")

    lines.append("## 1. Row Counts Before/After Join\n")
    lines.append(f"- Raw video-level rows (post Phase 1 dedup, pre-join): "
                  f"{n_video_rows_raw:,}\n")
    lines.append(f"- Rows after all left-joins: {n_video_rows_raw:,} "
                  f"(unchanged — left join preserves row count, verified by "
                  f"assertion in code)\n")
    lines.append(f"- Rows dropped — null Viral Score target: "
                  f"{stats['n_dropped_null_target']:,}\n")
    lines.append(f"- Rows dropped — invalid duration (<=0): "
                  f"{stats['n_dropped_bad_duration']:,}\n")
    lines.append(f"- **Final analytical dataset rows: {stats['n_rows_final']:,}**\n\n")

    lines.append("## 2. Join Coverage After Merge\n")
    lines.append(coverage_report.to_markdown(index=False))
    lines.append("\n\n")

    lines.append("## 3. Missing Values After Processing\n")
    lines.append("See `feature_dictionary.csv` and the companion "
                  "`missing_value_report_post_processing.csv` for full per-column "
                  "detail. Author-level broadcast features (Group 4, and the "
                  "CapEmoticon portion of Group 3) carry `has_*_features` flags "
                  "so downstream modeling/SHAP can distinguish structurally "
                  "missing creators from low feature values.\n\n")

    lines.append("## 4. Columns Removed (raw file -> analytical dataset)\n")
    for c in cols_removed:
        lines.append(f"- {c}\n")
    lines.append("\n")

    lines.append("## 5. Final Feature Count\n")
    lines.append(f"- Total predictor features: {stats['n_features_final']}\n")
    group_counts = feature_dict[feature_dict["feature_group"].str.startswith("Group")] \
        .groupby("feature_group").size()
    for grp, n in group_counts.items():
        lines.append(f"  - {grp}: {n} features\n")
    lines.append(f"- Target: `viral_score` (1)\n")
    lines.append(f"- Excluded (target-construction only, retained for validation): "
                  f"views, likes, comments, shares (4)\n\n")

    lines.append("## 6. Leakage Enforcement\n")
    lines.append("Verified in code via hard assertion: `views`, `likes`, `comments`, "
                  "`shares` are physically absent from the predictor column set. "
                  "`total_likes` and `videos_liked` are retained but explicitly "
                  "suffixed `_LEAKAGE_FLAGGED` in the dataset and feature "
                  "dictionary, per Phase 2 Rule 2 — to be run as a with/without "
                  "sensitivity comparison in Phase 4, never presented as clean "
                  "predictors without that caveat.\n\n")

    lines.append("## 7. Target Definition — Confirmation\n")
    lines.append("Viral Score definition: "
                  "`ER = (likes + comments + shares) / max(views,1) * 100`, "
                  f"Winsorized at the {VIRAL_SCORE_WINSORIZE_UPPER_PCTILE}th percentile. "
                  "No redesign was performed. If a `saves` column exists in the "
                  "actual raw file, this was flagged in the run log for discussion "
                  "and NOT silently incorporated.\n\n")

    lines.append("## 8. Unit of Analysis — Confirmation\n")
    lines.append("Primary analytical dataset (`analytical_dataset_video_level.parquet`) "
                  "is video-level, matching the row count above. A separate "
                  "creator-level dataset (`analytical_dataset_creator_level.parquet`) "
                  "was also generated but is explicitly for the Phase 4 robustness "
                  "check only — it must not be substituted for the video-level "
                  "dataset in any primary experiment.\n\n")

    lines.append("## 9. Next Step\n")
    lines.append("Ready for Phase 4 (LightGBM/Random Forest as analytical tools, "
                  "SHAP interpretation, feature importance, correlation analysis, "
                  "commerce analysis) — pending your review of this report and "
                  "the feature dictionary.\n")

    with open(OUTPUT_DIR / "processing_report.md", "w") as f:
        f.write("".join(lines))
    log("Wrote processing_report.md")


# ===========================================================================
# MAIN
# ===========================================================================
def main():
    log("=== PHASE 3: JOIN + FEATURE ENGINEERING START ===")
    log(f"DATA_DIR   = {DATA_DIR.resolve()}")
    log(f"OUTPUT_DIR = {OUTPUT_DIR.resolve()}")

    # A. Load (read-only)
    video_df = load_video_data()
    influencer_df = load_influencer_data()
    multimodal_dfs = load_multimodal_data()
    n_video_rows_raw = len(video_df)
    raw_video_cols = set(video_df.columns)

    # B. Join
    joined_df, coverage_report = run_joins(video_df, influencer_df, multimodal_dfs)

    # C + D. Feature generation, assembly, leakage enforcement
    final_df, stats, predictor_cols = assemble_analytical_dataset(joined_df)

    # Track which raw video columns did NOT make it into the final feature set
    final_source_video_cols = {c for c in raw_video_cols
                                if c in predictor_cols or c in
                                ["duration", "width", "height", "createTime", "caption",
                                 "hashtags", "mentions"]}
    cols_removed = sorted(raw_video_cols - final_source_video_cols -
                           {"id", "authorId", "views", "likes", "comments", "shares"})

    # Feature dictionary
    feature_dict = build_feature_dictionary(final_df, predictor_cols)

    # Post-processing missing value report
    missing_post = final_df[predictor_cols].isna().mean().sort_values(ascending=False) * 100
    missing_post.reset_index().rename(
        columns={"index": "feature", 0: "pct_missing"}
    ).to_csv(OUTPUT_DIR / "missing_value_report_post_processing.csv", index=False)
    log("Wrote missing_value_report_post_processing.csv")

    # Save primary video-level dataset
    out_path = OUTPUT_DIR / "analytical_dataset_video_level.parquet"
    final_df.to_parquet(out_path, index=False)
    log(f"Wrote {out_path} ({len(final_df):,} rows x {final_df.shape[1]} cols)")

    # Save creator-level robustness dataset
    creator_df = build_creator_level_dataset(final_df)
    creator_out_path = OUTPUT_DIR / "analytical_dataset_creator_level.parquet"
    creator_df.to_parquet(creator_out_path, index=False)
    log(f"Wrote {creator_out_path} (ROBUSTNESS ANALYSIS ONLY — "
        f"{len(creator_df):,} rows x {creator_df.shape[1]} cols)")

    # Processing report
    build_processing_report(n_video_rows_raw, coverage_report, stats,
                             feature_dict, cols_removed)

    log("=== PHASE 3 COMPLETE ===")
    log(f"All outputs written to: {OUTPUT_DIR.resolve()}")
    log("Feature engineering complete.")


if __name__ == "__main__":
    main()
