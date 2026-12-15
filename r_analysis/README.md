# DiaVigil — R Statistical Analysis Companion (reviewed)

This is a **supplementary, exploratory** analysis of the existing DiaVigil retrospective 30-day readmission research. The model-development notebooks and fitted Python artifacts are **not modified**. The R scripts evaluate saved probabilities, estimate patient-cluster bootstrap uncertainty, and conduct **separate synthetic-data** sample-size and subgroup-precision simulations.

**Status:** Research prototype; not prospectively or externally clinically validated. The original and revised models were compared on an **already-inspected holdout**. The simulation results do **not** establish a sample-size requirement for the actual CatBoost model.

## Reproducibility prerequisites

- Original **trusted** DiaVigil artifacts inside `data/processed/`: `audit_test_cohort.parquet`, `fairness_audit_results.joblib`, and `step23_holdout_evaluation.joblib`.
- Python 3 with `pandas`, `numpy`, `joblib`, `pyarrow` (the original implementation ran in Google Colab).
- R (`Rscript`), base `stats`, `graphics`, and optionally `pmsims` for the two sample-size simulations.
- The captured environment used **R 4.6.2**, **pmsims 1.1.1**, and Ubuntu 24.04.5. See `R_SESSION_INFO.txt`. The recorded session text does **not** capture all Python/package dependency versions; use `capture_environment.R` after setting up the environment. Reproducing exact `pmsims` numbers with different versions is not guaranteed.

The companion directory should be inside the original project as `DiaVigil/r_analysis/`. In the following commands, run from the **DiaVigil repository root**. Replace the path to your trusted artifact folder if necessary.

### 1. Export the already fitted holdout predictions (Python)

```bash
python r_analysis/export_holdout.py \
  --artifact-dir data/processed \
  --output r_analysis/data/holdout_predictions.csv
```

**Important:** The saved prediction arrays contain outcome labels and probabilities, but not encounter IDs. Matching record counts and outcome-label order cannot conclusively establish one-to-one encounter alignment when multiple rows share labels. See the export's `.metadata.json`. Treat this limitation as unresolved unless a separate ID-indexed provenance check is available. Load `joblib` artifacts only from trusted files.

### 2. Audit probabilities and run patient-cluster bootstrap (R)

```bash
Rscript r_analysis/calibration_audit.R r_analysis/data/holdout_predictions.csv r_analysis/outputs
Rscript r_analysis/cluster_bootstrap.R r_analysis/data/holdout_predictions.csv r_analysis/outputs 1000
```

`calibration_audit.R` computes observed prevalence, mean predicted risk, Brier score, calibration intercept-in-the-large (fixed offset slope = 1), calibration slope (free intercept), and fixed-threshold confusion counts. It also produces subgroup descriptive results and a binned reliability plot. The reliability plot uses quantile boundaries **without breaking ties**, so fewer than 10 bins are possible. Calibration metrics for subgroups with fewer than 50 events or fewer than 200 encounters are suppressed in the subgroup table. Suppression is a reporting precaution, not a clinical sample-size rule.

`cluster_bootstrap.R` uses paired resampling **at patient level**, retaining each sampled patient's encounters; the fitted models and thresholds stay fixed. It reports percentile bootstrap intervals. It does **not** propagate uncertainty from refitting models, reselecting thresholds or re-estimating calibration, and it does not validate another hospital.

### 3. Separate synthetic-data simulation studies (R)

```bash
# Only needed for pmsims studies:
Rscript -e 'install.packages("pmsims", repos="https://cloud.r-project.org")'

Rscript r_analysis/sample_size_simulation.R r_analysis/outputs
Rscript r_analysis/pmsims_diagnostics.R \
  r_analysis/outputs/pmsims_result.rds r_analysis/outputs/pmsims_learning_curve.png
Rscript r_analysis/sample_size_simulation_1000.R r_analysis/outputs

Rscript r_analysis/subgroup_precision_simulation.R r_analysis/outputs
Rscript r_analysis/subgroup_calibration_simulation.R r_analysis/outputs
```

The `pmsims` example assumes prevalence 0.1134, **three signal + two noise predictors**, a logistic model, target calibration slope ≥0.85, and assurance mode. These assumptions are *illustrative*, not estimated parameters of DiaVigil's CatBoost system. In `pmsims`, assurance is based on a performance percentile across repeated simulated development samples (default 80% assurance for the criterion). [Official pmsims documentation](https://docs.pmsims.com/reference/simulate_binary.html).

The subgroup FNR-precision simulation uses **independent binomial outcomes** with a common true FNR of 0.70. The calibration-slope simulation also assumes independent synthetic encounters, with a known correct calibration slope of 1. Neither reproduces DiaVigil's within-patient dependence, heterogeneous subgroup risks, or the original model-development process. The plotted slope percentile ranges are distributions of replicate estimates, **not confidence intervals from a real subgroup**.

### 4. Verification and environment

```bash
python -m unittest discover -s r_analysis/tests -p 'test_*.py' -v
Rscript r_analysis/capture_environment.R r_analysis/R_ENVIRONMENT_REPRODUCED.txt
```

This is a targeted test suite, not an end-to-end independent reproduction. The results previously obtained in Google Colab are recorded in `STATISTICAL_FINDINGS.md`; the CSV and RDS simulation outputs are **not shipped**. Because the original holdout prediction data is omitted, users without the original trusted artifacts cannot independently rerun the observed-data results from this package alone. Synthetic simulations can be rerun after installing their R dependencies.

## Privacy and GitHub publishing

The local `data/` and `outputs/` folders are excluded from Git by `.gitignore`, along with `*.joblib`, `*.parquet`, and `*.rds`. **Do not force-add** the encounter-level export, any derived per-encounter predictions or identifiers, raw hospital records, or source model artifacts. Git ignore rules do not untrack files previously committed or override `git add -f`: inspect the staged changes before pushing. Only publish code, documentation, and scientifically appropriate aggregate results.

## Research findings and limitations

See `STATISTICAL_FINDINGS.md`. The original DiaVigil project is at https://github.com/nmemranhussain/DiaVigil.
