"""Check reported DEFI 2026 results using the included aggregate CSVs."""
import csv
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent / "results"


def read(stem, **filters):
    with (ROOT / (stem + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    matches = [r for r in rows if all(r[k] == v for k, v in filters.items())]
    if not matches:
        raise ValueError(f"No rows in {stem} for {filters}")
    return matches


def check(label, observed, expected):
    if observed != expected:
        raise ValueError(f"{label}: got {observed}, expected {expected}")
    print(f"{label}: {observed}")


def main():
    full = "M4_FullMultimodal"
    base, = read("metric_comparison_table", experiment=full, model="LightGBM")
    check("Videos", int(base["n_train"]) + int(base["n_val"]), 229946)
    check("Predictors", int(base["n_features"]), 145)
    check("Random split R2", float(base["R2"]), 0.6008)
    groups = read("grouped_shap_results", experiment=full)
    groups.sort(key=lambda row: row["feature_group"])
    check("Group sizes G1-G4", [int(g["n_features_in_group"]) for g in groups], [12, 14, 53, 66])
    check("SHAP shares (%) G1-G4", [float(g["pct_of_total_shap"]) for g in groups], [5.15, 20.61, 15.16, 59.08])
    ablation = sorted(read("phase6_normalized_delta_r2"), key=lambda row: row["removed_group"])
    check("Ablation R2 changes G1-G4", [float(r["raw_delta_R2_LightGBM"]) for r in ablation], [-0.0001, -0.0157, 0.0006, -0.0933])
    folds = read("phase10_per_fold_metrics", model="LightGBM")
    check("Held-out folds", sorted(int(r["fold"]) for r in folds), list(range(5)))
    r2 = [float(r["R2"]) for r in folds]
    check("Creator-disjoint R2 (mean, sample SD)", (round(mean(r2), 4), round(stdev(r2), 4)), (0.165, 0.0157))
    style = read("phase10_per_fold_grouped_shap", feature_group="Group 4")
    check("Creator-disjoint style share (%)", round(mean(float(r["pct_of_total_shap"]) for r in style), 2), 59.89)
    temporal, = read("phase11_metric_comparison", experiment="M4_temporal", model="LightGBM")
    check("Temporal split R2", float(temporal["R2"]), 0.4515)
    later, = read("phase11_grouped_shap_comparison", experiment="M4_temporal", feature_group="Group 4")
    check("Temporal style share (%)", float(later["pct_of_total_shap"]), 60.38)
    adjusted = read("phase14_per_feature_results")
    check("Creator-level descriptors", len(adjusted), 62)
    check("Creator count per adjusted contrast", {int(r["n_high"]) + int(r["n_low"]) for r in adjusted}, {4864})


if __name__ == "__main__":
    main()
