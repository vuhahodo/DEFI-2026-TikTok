"""Estimate adjusted contrasts for 62 creator-level descriptors using propensity strata."""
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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

CREATOR_DATASET_PATH = Path("TIDES_Phase3/phase3_outputs/analytical_dataset_creator_level.parquet")
SHAP_REFERENCE_PATH = Path("TIDES_Phase4/phase4_outputs/feature_shap_direction.csv")
OUTPUT_DIR = Path("./phase14_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_BOOTSTRAP = 5000
N_STRATA = 5
CONFOUNDER_COLS = ["followers_log1p", "following_log1p", "follower_following_ratio",
                    "total_videos_log1p", "n_videos_by_creator"]
DEMOGRAPHIC_PREFIXES = ("demog_", "AU_")
FDR_ALPHA = 0.05

LOG_LINES = []


def log(msg):
    line = f"[PHASE14] {msg}"
    print(line)
    LOG_LINES.append(line)


def get_group4_cols(df):
    return [c for c in df.columns if any(c.startswith(p) for p in
            ["RGB_", "AU_", "demog_", "emot_", "ADV_"])]


def smd(x_treat, x_control):
    pooled_std = np.sqrt((x_treat.var(ddof=1) + x_control.var(ddof=1)) / 2)
    if pooled_std == 0 or np.isnan(pooled_std):
        return 0.0
    return (x_treat.mean() - x_control.mean()) / pooled_std


def compute_naive_and_adjusted(df, treatment_col, outcome_col="viral_score",
                                confounders=CONFOUNDER_COLS, n_strata=N_STRATA):
    """Identical estimator to Phase 13's compute_naive_and_adjusted(), generalized
    to take an arbitrary binary treatment column name (one per Group 4 feature
    here, instead of the single composite 'high_style' column in Phase 13)."""
    t = df[treatment_col].to_numpy()
    y = df[outcome_col].to_numpy()

    naive_diff = y[t == 1].mean() - y[t == 0].mean()

    X = df[confounders].to_numpy()
    X = np.nan_to_num(X, nan=np.nanmedian(X))
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    if len(np.unique(t)) < 2:
        return naive_diff, np.nan

    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_scaled, t)
    pscore = lr.predict_proba(X_scaled)[:, 1]

    strata = pd.qcut(pscore, q=n_strata, labels=False, duplicates="drop")
    weighted_sum = 0.0
    weight_total = 0
    for s in np.unique(strata):
        mask = strata == s
        t_s = t[mask]
        y_s = y[mask]
        if len(np.unique(t_s)) < 2:
            continue
        diff_s = y_s[t_s == 1].mean() - y_s[t_s == 0].mean()
        n_s = mask.sum()
        weighted_sum += diff_s * n_s
        weight_total += n_s
    adjusted_diff = weighted_sum / weight_total if weight_total > 0 else np.nan
    return naive_diff, adjusted_diff


def bootstrap_ci_and_p(df, treatment_col, n_boot=N_BOOTSTRAP, seed=RANDOM_STATE):
    """Bootstrap CIs for naive/adjusted diffs, plus a two-sided bootstrap
    p-value for the adjusted diff (proportion of the bootstrap distribution
    on the opposite side of zero from the point estimate, doubled, capped
    at 1) -- reused as the raw p-value fed into BH-FDR correction below."""
    rng = np.random.default_rng(seed)
    n = len(df)
    naive_boot = np.empty(n_boot)
    adj_boot = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        sample = df.iloc[idx]
        naive_d, adj_d = compute_naive_and_adjusted(sample, treatment_col)
        naive_boot[i] = naive_d
        adj_boot[i] = adj_d
    return naive_boot, adj_boot


def bootstrap_p_value(boot_dist, point_estimate):
    if point_estimate >= 0:
        p = 2 * np.mean(boot_dist <= 0)
    else:
        p = 2 * np.mean(boot_dist >= 0)
    return min(p, 1.0)


def load_shap_reference(path):
    if not path.exists():
        log(f"WARNING: SHAP reference file not found at {path} -- "
            f"direction-agreement columns will be NaN.")
        return None
    shap_df = pd.read_csv(path)
    m4 = shap_df[shap_df["experiment"] == "M4_FullMultimodal"].copy()
    m4 = m4.rename(columns={"mean_shap": "mean_signed_shap",
                             "mean_abs_shap": "mean_abs_shap_m4",
                             "rank": "shap_rank_m4"})
    return m4[["feature", "mean_signed_shap", "mean_abs_shap_m4", "shap_rank_m4"]]


def main():
    t_start = time.time()
    log("=== PHASE 14: PER-FEATURE GROUP 4 DECOMPOSITION START ===")
    df = pd.read_parquet(CREATOR_DATASET_PATH)
    log(f"Loaded creator-level dataset: {df.shape[0]:,} creators x {df.shape[1]} columns")

    missing_conf = [c for c in CONFOUNDER_COLS if c not in df.columns]
    if missing_conf:
        raise KeyError(f"Missing expected confounder columns: {missing_conf}")

    group4_cols = get_group4_cols(df)
    log(f"Group 4 columns to decompose: {len(group4_cols)}")

    df = df.dropna(subset=CONFOUNDER_COLS + ["viral_score"] + group4_cols, how="any").copy()
    log(f"After dropping rows with missing values in required columns: {len(df):,} creators")

    shap_ref = load_shap_reference(SHAP_REFERENCE_PATH)

    results = []
    for i, feature in enumerate(group4_cols, start=1):
        treatment_col = f"high_{feature}"
        median_val = df[feature].median()
        df[treatment_col] = (df[feature] > median_val).astype(int)
        n_high = int(df[treatment_col].sum())
        n_low = int((df[treatment_col] == 0).sum())

        conf_for_feature = CONFOUNDER_COLS
        naive_diff, adjusted_diff = compute_naive_and_adjusted(df, treatment_col,
                                                                confounders=conf_for_feature)
        naive_boot, adj_boot = bootstrap_ci_and_p(df, treatment_col)
        naive_ci = np.percentile(naive_boot, [2.5, 97.5])
        adj_ci = np.percentile(adj_boot, [2.5, 97.5])
        raw_p = bootstrap_p_value(adj_boot, adjusted_diff)

        results.append({
            "feature": feature,
            "n_high": n_high,
            "n_low": n_low,
            "naive_diff": round(naive_diff, 4),
            "naive_ci_low": round(naive_ci[0], 4),
            "naive_ci_high": round(naive_ci[1], 4),
            "adjusted_diff": round(adjusted_diff, 4),
            "adjusted_ci_low": round(adj_ci[0], 4),
            "adjusted_ci_high": round(adj_ci[1], 4),
            "raw_p_value": raw_p,
            "ethical_caution_flag": feature.startswith(DEMOGRAPHIC_PREFIXES),
        })
        if i % 10 == 0 or i == len(group4_cols):
            log(f"  [{i}/{len(group4_cols)}] {feature}: adjusted_diff={adjusted_diff:+.4f}, "
                f"raw_p={raw_p:.4f} ({time.time() - t_start:.0f}s elapsed)")

    results_df = pd.DataFrame(results)

    # --- Benjamini-Hochberg FDR correction across all 62 tests ---
    reject, fdr_p, _, _ = multipletests(results_df["raw_p_value"].to_numpy(),
                                         alpha=FDR_ALPHA, method="fdr_bh")
    results_df["fdr_adjusted_p_value"] = fdr_p
    results_df["fdr_significant"] = reject

    # --- Cross-reference against existing M4 signed SHAP ---
    if shap_ref is not None:
        results_df = results_df.merge(shap_ref, on="feature", how="left")
        results_df["direction_agrees_with_shap"] = np.sign(results_df["adjusted_diff"]) == \
            np.sign(results_df["mean_signed_shap"])
    else:
        results_df["mean_signed_shap"] = np.nan
        results_df["mean_abs_shap_m4"] = np.nan
        results_df["shap_rank_m4"] = np.nan
        results_df["direction_agrees_with_shap"] = np.nan

    results_df = results_df.sort_values("adjusted_diff").reset_index(drop=True)
    results_df.to_csv(OUTPUT_DIR / "phase14_per_feature_results.csv", index=False)
    log("Wrote phase14_per_feature_results.csv (all 62 features, full detail)")

    # --- Reconciliation counts: does the sign distribution explain the composite's net-negative direction? ---
    sig_df = results_df[results_df["fdr_significant"]]
    n_sig_negative = int((sig_df["adjusted_diff"] < 0).sum())
    n_sig_positive = int((sig_df["adjusted_diff"] > 0).sum())
    n_not_significant = int((~results_df["fdr_significant"]).sum())
    log(f"\nFDR-significant features (alpha={FDR_ALPHA}): {len(sig_df)}/{len(results_df)} "
        f"({n_sig_negative} negative-direction, {n_sig_positive} positive-direction); "
        f"{n_not_significant} not significant after correction")

    # --- Top/bottom-10 highlight table among FDR-significant features ---
    top_negative = sig_df.sort_values("adjusted_diff").head(10)
    top_positive = sig_df.sort_values("adjusted_diff", ascending=False).head(10)
    highlight_df = pd.concat([
        top_negative.assign(highlight_group="top10_negative"),
        top_positive.assign(highlight_group="top10_positive"),
    ], ignore_index=True)
    highlight_df.to_csv(OUTPUT_DIR / "phase14_top10_positive_negative.csv", index=False)
    log("Wrote phase14_top10_positive_negative.csv")

    n_ethical_flagged_sig = int(sig_df["ethical_caution_flag"].sum())
    if n_ethical_flagged_sig:
        log(f"\nETHICAL CAUTION: {n_ethical_flagged_sig} FDR-significant feature(s) are "
            f"facial demographic/Action-Unit measures (prefixes 'demog_'/'AU_'). Consistent "
            f"with Section 6.2, none of these are to be interpreted as actionable guidance "
            f"for creator selection; they describe a creator's typical on-screen presentation, "
            f"not a property any individual video or content decision can change.")

    if shap_ref is not None:
        n_agree = int(results_df["direction_agrees_with_shap"].sum())
        n_compared = int(results_df["direction_agrees_with_shap"].notna().sum())
        log(f"\nDescriptive SHAP-direction cross-check: {n_agree}/{n_compared} features' "
            f"propensity-adjusted-difference sign agrees with their mean-signed-SHAP sign "
            f"(descriptive only, not a new statistical test).")

    config_snapshot = {
        "random_state": RANDOM_STATE,
        "n_bootstrap_per_feature": N_BOOTSTRAP,
        "n_strata": N_STRATA,
        "confounder_cols": CONFOUNDER_COLS,
        "n_group4_features_tested": len(group4_cols),
        "n_creators_analyzed": len(df),
        "fdr_alpha": FDR_ALPHA,
        "n_fdr_significant": int(len(sig_df)),
        "n_fdr_significant_negative": n_sig_negative,
        "n_fdr_significant_positive": n_sig_positive,
        "n_not_fdr_significant": n_not_significant,
        "n_ethical_caution_flagged_significant": n_ethical_flagged_sig,
        "elapsed_seconds": round(time.time() - t_start, 1),
    }
    with open(OUTPUT_DIR / "phase14_config_snapshot.json", "w") as f:
        json.dump(config_snapshot, f, indent=2, default=str)
    log("Wrote phase14_config_snapshot.json")

    log("\n=== PHASE 14 PIPELINE COMPLETE ===")
    log("")
    log("INTERPRETATION REMINDER: each per-feature estimate is an observational "
        "adjustment for measured confounders (creator scale/reach), identical in "
        "scope to Phase 13 -- not a causal identification strategy. FDR correction "
        "accounts for testing 62 features simultaneously; a feature's "
        "'fdr_significant' flag describes whether its adjusted high-vs-low gap is "
        "distinguishable from zero after that correction, not a causal claim.")

    with open(OUTPUT_DIR / "phase14_training_log.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(LOG_LINES))
    print("[PHASE14] Wrote phase14_training_log.txt")


if __name__ == "__main__":
    main()
