# STAR-ARM: Temporal Stability-Aware and Redundancy-Pruned Association Rule Mining

A PySpark framework that mines association rules linking **weather and calendar context** to
**household electricity load states**, built on Spark MLlib FP-Growth. It extends a standard
FP-Growth baseline with class-aware thresholds, redundancy pruning, statistical significance
testing, temporal stability scoring and rule-drift detection, and evaluates the rules both
descriptively and as a next-day demand forecaster.

## Problem

Plain FP-Growth on weather and load data with one global support/confidence threshold has three problems:

1. **Majority-class bias.** Uniform thresholds return rules that almost all point to the most
   common load state, so the rarer, more interesting states get no rules.
2. **Redundancy.** Many rules are longer versions of a shorter rule with no real gain in confidence.
3. **Temporal instability.** Rules mined over several years can describe one period only, and
   household behaviour drifts over time.

STAR-ARM addresses each of these and reports how stable the rules are from year to year and quarter to quarter.

## Method (final design)

- **Load states.** Each appliance circuit is z-scored over a rolling 30-day window, so clusters capture
  load *patterns* and not year-to-year level shifts. K-Means with **k = 3** (best of 5 starts, chosen by
  silhouette and rule coverage, see `results/enhanced/k_selection.csv`) gives the load states.
  The descriptive scripts use a centred window; the forecasting scripts use a trailing window so
  the 2014–15 → 2016 split stays leak-free.
- **Transactions.** Discretised weather items plus TimeOfDay, DayType and Season, with the load
  cluster as the consequent.
- **Class-aware mining.** FP-Growth with thresholds relative to each cluster's base rate,
  so every load state can produce rules.
- **Redundancy pruning.** Confidence-improvement pruning removes a rule when a more general rule
  has nearly the same confidence (delta = 0.02).
- **Significance.** One-sided Fisher's exact test for each rule, with Benjamini–Hochberg FDR control at 0.05.
- **Stability and recency.** Recency-weighted support and a stability score `S = conf − α·σ`
  over sub-periods. λ and α are tuned on 2015 only and tested on 2016.
- **Rule drift.** Quarterly rule sets are compared by Jaccard similarity and confidence drift, against
  data-calibrated Tukey fences. Demand change points are detected as well.
- **Forecasting.** Next-day Low/Med/High demand (relative to the trailing 30 days), scored by
  **macro-F1** and accuracy against persistence, constant-class, uniform-threshold ARM, static
  class-aware ARM and a Spark random forest. The forecaster is labelled "TSAR-ARM" in outputs.

## Research questions

- **RQ1 – Discretisation:** How do Table 1 (fixed), equal-width, equal-frequency and K-Means bins
  affect the rules found per load state, globally and per season? (05, 06)
- **RQ2 – Temporal stability:** Does recency weighting and stability-aware scoring give rules that hold
  up over time and help next-day demand prediction on unseen data? (06, 07, 08, 09, 10)
- **RQ3 – Redundancy:** How much does confidence-improvement pruning shrink the rule set while keeping
  the informative rules? (03, 05, 06)

Rule significance (11) and Spark scalability (04) support all three.

## Data

The project uses **Home A** of the **UMass Smart\* Data Set** (2014–2016): the per-circuit electrical
meter readings (`HomeA-meter2_<year>.csv`) and the matching hourly weather files (`homeA<year>.csv`).
Download it from the UMass Trace Repository: <https://traces.cs.umass.edu/index.php/Smart/Smart>.

**The raw data is not included in this repository** because of its size. Place it under one data root
with this layout:

```
<DATA_ROOT>/HomeA-electrical/HomeA/<year>/HomeA-meter2_<year>.csv
<DATA_ROOT>/HomeA-weather/HomeA/homeA<year>.csv
```

The default data root is `E:\Datasets`. Change it with any of these (highest priority first):

1. `--data-root "F:\MyData"` on any script
2. the `HOMEA_DATA_ROOT` environment variable
3. `DEFAULT_DATA_ROOT` in `config.py`

Processed files are written to `data/processed/` (override with `--processed-dir` or `HOMEA_PROCESSED_DIR`).

## Setup

Requirements: Python 3.10+, Java 17+ (`JAVA_HOME` set), and on Windows a Hadoop folder with
`winutils.exe` in `bin`.

```bash
git clone https://github.com/Maleeha-A/Weather_Electricity.git
cd Weather_Electricity
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
python test_spark.py            # checks that PySpark starts
```

The Hadoop location defaults to `D:\Softwares\hadoop-3.3.6`. Change it with `--hadoop-home`,
the `HOMEA_HADOOP_HOME` environment variable, or `config.py`.

## Run order

Run from the project folder, in this order. Each script reads outputs of the ones before it.

| # | Script | What it does | Needs |
|---|---|---|---|
| 1 | `01_preprocess.py` | Merge meter and weather data hourly, repair corrupt readings, drop outage days | raw data |
| 2 | `02_baseline_mining.py` | Base-paper FP-Growth baseline with uniform thresholds | 01 |
| 3 | `03_temporal_adaptive_mining.py` | Rolling-z K-Means (k = 3), class-aware mining, pruning, global and seasonal rules | 01 |
| 4 | `04_evaluation_scalability.py` | Baseline vs proposed comparison and Spark scalability benchmark | 02, 03 |
| 5 | `05_discretization_pruning_forecast.py` | Clustering comparison, RQ1 discretisation and RQ3 pruning | 01 |
| 6 | `06_final_validation_and_stability.py` | Data audit, seasonal RQ1/RQ3, year-to-year rule stability | 01, 03 |
| 7 | `09_leak_free_hyperparam_and_checks.py` | Tune λ and α on 2015, test on 2016, bootstrap CIs | 01 |
| 8 | `07_novel_framework_and_baselines.py` | Forecast benchmark against all baselines | 02, 05, 06, 09 |
| 9 | `07_star_arm_2025_2026_benchmark.py` | Combined benchmark tables: seasonal discretisation and next-day forecasting | 06, 09 |
| 10 | `08_stability_aware_novelty_and_ablation.py` | Component ablation, α / recency sensitivity, confusion matrix | 01, 09 |
| 11 | `10_rule_drift_detection.py` | Quarterly rule drift and demand change points | 01, 03 |
| 12 | `11_rule_significance.py` | Fisher's exact test with BH-FDR on 03's rules (no Spark) | 03 |

```bat
python 01_preprocess.py
python 02_baseline_mining.py
python 03_temporal_adaptive_mining.py
python 04_evaluation_scalability.py
python 05_discretization_pruning_forecast.py
python 06_final_validation_and_stability.py
python 09_leak_free_hyperparam_and_checks.py
python 07_novel_framework_and_baselines.py
python 07_star_arm_2025_2026_benchmark.py
python 08_stability_aware_novelty_and_ablation.py
python 10_rule_drift_detection.py
python 11_rule_significance.py
```

04 runs the full scalability benchmark and is the slowest step.

## Project structure

```
config.py            data, processed-file and Hadoop paths (CLI / env overrides)
tsar_common.py       shared helpers: rolling z-scores, K-Means, targets, baselines,
                     pruning, significance, stability scoring, plotting style
star_mining.py       class-aware STAR-ARM miner and 03's discretisation bins
01_ ... 11_*.py      pipeline scripts (see run order)
test_spark.py        quick PySpark setup check
requirements.txt
results/             generated outputs (created by the scripts)
data/processed/      generated intermediate files (not in git)
```

## Outputs

| Folder | Contents |
|---|---|
| `results/baseline/` | Baseline rules and cluster profiles (02) |
| `results/enhanced/` | k selection, cluster profiles, class-aware global and seasonal rules, significance tables (03, 11) |
| `results/benchmark/` | Spark scalability runs and metrics (04) |
| `results/experiments/` | Clustering, discretisation and pruning comparisons (05) |
| `results/validation/` | Data audit, seasonal RQ1, year-to-year stability, forecast benchmarks (06, 07) |
| `results/tsar_arm/` | Tuning grid, final leak-free result, ablation and sensitivity (08, 09) |
| `results/drift/` | Quarterly rules, drift scores, drift thresholds, change points (10) |
| `results/figures/` | Figures below |

| Figure | Script | Shows |
|---|---|---|
| `fig0_load_states_and_rules.png` | 03 | k = 3 vs k = 4 load states; rules per cluster, global and by season |
| `fig1_baseline_vs_proposed.png` | 04 | Baseline vs proposed rules per load state |
| `fig2_spark_scalability.png` | 04 | Run time vs records; mining sub-steps |
| `fig3_discretization_pruning.png` | 05 | Rules per cluster by discretisation; rules before vs after pruning |
| `fig4_seasonal_rq1_and_stability.png` | 06 | Cluster share per year; year-to-year Jaccard; seasonal pruning |
| `fig5_tsar_arm_sensitivity_and_cm.png` | 08 | Ablation, α sensitivity, confusion matrix |
| `fig6_rule_drift.png` | 10 | Daily load with change points; quarterly drift against fences |
| `fig7_forecast_benchmark.png` | 07 | Macro-F1 and accuracy against every baseline |
| `fig8_rule_significance.png` | 11 | Lift vs −log10 q for every rule, FDR 0.05 line |

K-Means cluster numbering can differ between machines (for example LC2 and LC3 swapped), but the
cluster sizes and rule counts are the same.
