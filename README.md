# Understanding TikTok Engagement: A Robust SHAP-Based Analysis of Multimodal Factors

**DEFI 2026, Paper 11**<br>
Track 2. Digital Economy and Industry 4.0<br>
Ha Do-Phuc-Vu, Thanh Truong-Cong-Hoang, Bich Le-Thi-Ngoc and Nga Le-Thi-Thu<br>
Vietnam - Korea University of Information and Communication Technology, The University of Danang, Vietnam

[Conference poster (PDF)](poster/DEFI11-Poster.pdf) · [Aggregate results](results/) · [Analysis scripts](analysis/)

## What the study found

We measured engagement as likes, comments and shares per 100 views, with a minimum denominator of one view and a cap at the 99th percentile. The analysis covers 229,946 videos. LightGBM used 145 predictors, excluding the counts used to calculate the engagement score.

Content Style ranked first across all three validation settings. The model predicted engagement less accurately for creators absent from training.

| Validation setting | LightGBM R² | Content Style share of mean absolute SHAP |
| --- | ---: | ---: |
| [Random video split](results/metric_comparison_table.csv) | 0.6008 | 59.08% |
| [Later videos](results/phase11_metric_comparison.csv) | 0.4515 | 60.38% |
| [Unseen creators, five-fold mean](results/phase10_per_fold_metrics.csv) | 0.1650 | 59.89% |

On the random split, 66 Content Style predictors accounted for 59.08% of [grouped attribution](results/grouped_shap_results.csv). The top three [individual features](results/feature_shap_direction.csv) all described Creator Reach. Removing Content Style reduced R² by 0.0933, compared with 0.0157 for Creator Reach. The difference narrowed after [scaling by each group's share of predictors](results/phase6_normalized_delta_r2.csv).

TIDES aggregates style descriptors across a creator's videos, including videos in validation partitions. The [separate adjusted analysis](results/phase14_per_feature_results.csv) compares high and low values of 62 creator-level descriptors among 4,864 creators with complete data. These observational comparisons cannot establish the effect of editing an individual video.

## Check the reported values

Run this command from the repository root with Python 3.10 or later. It uses only the standard library and the included CSV files.

```sh
python verify_results.py
```

The checks cover sample sizes, feature counts, grouped attribution, ablation and validation metrics. They do not retrain the models.

## Run the analysis on TIDES

Obtain the [TIDES data from the original authors](https://github.com/skmtr1/TIDES-TikTok-Influencer-dataset). See Tricomi et al. (2024), [Climbing the Influence Tiers on TikTok: A Multimodal Study](https://ojs.aaai.org/index.php/ICWSM/article/view/31405). This repository contains aggregate outputs only. Place these nine input files directly in `analysis/TIDES_Phase3/data/`.

```text
tiktok_videos-1.csv
tiktok_videos-2.csv
tiktok_influencers.csv
ADV_user_features.csv
AU_user_features.csv
CapEmoticon.csv
demog_user_features.csv
emot_user_features.csv
RGB_user_features.csv
```

Use an isolated Python environment. The scripts resolve paths from the current working directory. Run the following commands in sequence from the repository root.

```sh
python -m pip install -r requirements.txt
cd analysis/TIDES_Phase3
python phase3_feature_engineering.py
cd ../TIDES_Phase4
python phase4_analysis.py
cd ..
python phase5_creator_grouped_validation.py
python phase6_feature_group_ablation.py
python phase7_tfidf_svd_leakage_validation.py
python phase8_shap_stability_multiseed.py
python phase9_significance_testing.py
python phase10_full_5fold_creator_disjoint.py
python phase11_temporal_validation.py
python phase12_alternative_group4_representation.py
python phase14_group4_feature_decomposition.py
```

The original phase numbers identify the experiments. Phase 14 reads the creator-level data from Phase 3 and attribution results from Phase 4 directly. Phase 5 reports the first held-out fold. Use Phase 10 for the five-fold estimates. Phase 7 checks training-only text transformations. Phase 9 estimates paired bootstrap intervals.

Each script writes to a local output directory. The files in `results/` are a separate snapshot of the conference results. Dependency versions, hardware and input revisions can affect reruns.
