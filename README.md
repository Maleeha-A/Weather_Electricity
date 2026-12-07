# Weather_Electricity: TSAR-ARM Pipeline

A PySpark pipeline and experimental suite for **TSAR-ARM** (Temporal Stability-Aware / Adaptive Association Rule Mining) exploring relationships between weather conditions and electricity demand, along with baseline comparisons, validation experiments, and generated figures.

## Project Structure

* **Entry & Spark Check**
  * `main.py` — Main project entry point.
  * `test_spark.py` — Quick verification script to test local PySpark setup.
* **Preprocessing & Baseline Mining**
  * `01_inspect_schema.py` — Inspects raw dataset schema and fields.
  * `01_preprocess.py` — Cleans, transforms, and prepares features for analysis.
  * `02_baseline_mining.py` — Baseline association rule mining and demand cluster profiling.
* **Adaptive Mining, Discretization & Forecasting**
  * `03_temporal_adaptive_mining.py` — Temporal and seasonal adaptive rule mining.
  * `04_evaluation_scalability.py` — Scalability and performance benchmarks.
  * `05_discretization_pruning_forecast.py` — Discretization experiments, confidence pruning, and forecasting.
* **Validation, Stability & Novelty Extensions**
  * `06_final_validation_and_stability.py` — Final validation and multi-year temporal stability checks.
  * `07_novel_framework_and_baselines.py` — Proposed framework and baseline comparisons.
  * `07_star_arm_2025_2026_benchmark.py` — Benchmark comparisons.
  * `08_stability_aware_novelty_and_ablation.py` — Stability-aware novelty metrics and component ablation studies.
  * `09_leak_free_hyperparam_and_checks.py` — Leak-free hyperparameter tuning and sanity checks.
* **Outputs**
  * `results/baseline/`, `results/enhanced/`, `results/benchmark/`, `results/experiments/`, `results/tsar_arm/`, `results/validation/` — CSV tables for rules, cluster profiles, ablations, sensitivity analyses, and benchmarks.
  * `results/figures/` — Generated charts (`fig1_baseline_vs_proposed.png` through `fig5_tsar_arm_sensitivity_and_cm.png`).

## Setup & Installation

1. Clone the repository and navigate into the project directory:
   ```bash
   git clone [https://github.com/YOUR-USERNAME/Weather_Electricity.git](https://github.com/YOUR-USERNAME/Weather_Electricity.git)
   cd Weather_Electricity
   ```
2. Create and activate a virtual environment, then install dependencies:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```
3. **PySpark Prerequisites:** Running the PySpark scripts locally requires a compatible **Java** installation (`JAVA_HOME` configured) and Hadoop setup on your machine.

## Data

Raw data files (`data/raw/`, `data/processed/`, `*.parquet`, `*.tar.gz`, `*.rar`) are excluded via `.gitignore` to keep the repository lightweight. Place raw input datasets under `data/raw/` if you plan to run preprocessing and full pipeline scripts from scratch.

## How to Run

* Verify PySpark works first:
  ```bash
  python test_spark.py
  ```
* Run pipeline stages in sequence (`01_*.py` through `09_*.py`) or run `main.py` as needed.
* If you only want to inspect outputs without re-running heavy Spark jobs, browse the CSV files in `results/` and PNG charts in `results/figures/`.