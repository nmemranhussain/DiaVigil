# DiaVigil: Supplementary Statistical Analysis in R

**Research type:** Retrospective validation audit and
synthetic-data simulation study

**Software:** R, pmsims 1.1.1, Python

**Status:** Supplementary exploratory research;
not independently clinically validated.

## 1. Research Motivation

DiaVigil motivated questions about how statistical
uncertainty affects the evaluation of clinical
prediction models, particularly within smaller
patient subgroups.

This companion analysis examines calibration,
patient-cluster uncertainty, and the effect
of sample size on estimation precision.

## 2. Retrospective Model Validation

The analysis uses an existing holdout of
19,875 hospital encounters,
including 2,240 recorded
30-day readmission outcomes.

| Metric | Original | Revised |
|---|---:|---:|
| Calibration intercept | -0.0122 | 0.0198 |
| Calibration slope | 0.9406 | 0.9359 |
| Brier score | 0.09615 | 0.09609 |
| Recall | 29.15% | 31.96% |

The fitted workflows were compared using
an existing, previously inspected holdout.
The comparison is exploratory and should not
be interpreted as independent prospective validation.

## 3. Paired Patient-Cluster Bootstrap

The revised model increased recall by
2.81 percentage points.

The R patient-cluster bootstrap estimated a
95% confidence interval of
[1.54,
4.11] percentage points.

Valid replicates: 1,000.

Patient clusters: 14,022.

These intervals quantify sampling uncertainty
for the two fitted models, not retraining or
cross-hospital transport uncertainty.

## 4. Simulation-Based Sample-Size Study

A synthetic binary-outcome scenario was
investigated using pmsims.

Assumptions:
- Outcome prevalence: 11.34%.
- Three signal and two noise predictors.
- Maximum achievable C-statistic: 0.70.
- Logistic regression model.
- Calibration-slope target: 0.85.
- Assurance criterion.
- 1,000 simulation replicates.

Estimated minimum sample size:
1,393 observations.

Learning-curve interval:
[1257,
1482].

Shape-free cross-check:
1309.

These are synthetic-data results and
must not be interpreted as the sample-size
requirement for the actual DiaVigil CatBoost model.

## 5. Subgroup FNR Precision

A separate Monte Carlo experiment assumed
a common true false-negative rate of 70%
and varied the number of positive outcomes.

The experiment used 2,000 replicates per
sample size and Wilson binomial intervals.

Smaller positive-outcome counts produced
wider confidence intervals.

The simulation assumes independent outcomes
rather than the repeated-encounter structure
present in the retrospective DiaVigil dataset.

## 6. Subgroup Calibration-Slope Precision

A synthetic, correctly calibrated
prediction model was evaluated across
different sample sizes.

True calibration slope: 1.0.

Replicates per sample size: 500.

| Encounters | Median slope | 2.5th percentile | 97.5th percentile |
|---|---:|---:|---:|
| 200 | 1.039 | 0.346 | 1.741 |
| 518 | 0.994 | 0.636 | 1.408 |
| 1,000 | 1.010 | 0.736 | 1.324 |
| 4,433 | 1.006 | 0.873 | 1.145 |

The percentile ranges describe variability
across simulated datasets. They are not
confidence intervals estimated from a
single observed subgroup.

## 7. Limitations

- Historical data and limited external generalizability.
- Previously inspected holdout used for retrospective comparisons.
- Prediction-to-encounter alignment relies on the
  saved artifact ordering and validation checks.
- Synthetic simulations do not reproduce the
  complete hospital data-generating mechanism.
- Sample-size results depend on assumed model
  complexity, prevalence, and performance targets.
- No prospective clinical intervention was evaluated.

## 8. Future Research

Investigate simulation-based design methods
for subgroup-specific calibration,
sample-size adequacy, and reliable
clinical prediction under population
heterogeneity and patient-level clustering.

## 9. Reproducibility

See the scripts and generated outputs in
the DiaVigil r_analysis directory.

The original Python modelling artifacts
remain unchanged.
