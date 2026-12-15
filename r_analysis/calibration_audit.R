#!/usr/bin/env Rscript
# Supplementary exploratory analysis of existing holdout predictions.
# Usage: Rscript r_analysis/calibration_audit.R r_analysis/data/holdout_predictions.csv r_analysis/outputs
# Base R only; does not fit, tune or recalibrate original prediction models.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1L) stop("Supply input CSV path")
file <- args[[1]]
outdir <- if (length(args) >= 2L) args[[2]] else "r_analysis/outputs"
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

dat <- read.csv(file, check.names = FALSE, stringsAsFactors = FALSE)
required <- c("patient_group_id", "target", "age", "gender", "race",
              "original_prob", "revised_prob", "original_pred", "revised_pred")
if (!all(required %in% names(dat))) stop("Missing required columns: ",
                                         paste(setdiff(required, names(dat)), collapse = ", "))
if (anyNA(dat[, required])) stop("Missing values in required columns")
if (!all(dat$target %in% 0:1)) stop("target must be binary")
for (p in c("original_prob", "revised_prob")) {
  if (any(!is.finite(dat[[p]]) | dat[[p]] < 0 | dat[[p]] > 1)) stop("Invalid probabilities in ", p)
}
for (p in c("original_pred", "revised_pred")) {
  if (!all(dat[[p]] %in% 0:1)) stop("Invalid binary predictions in ", p)
}

calibration_metrics <- function(y, p) {
  if (length(y) != length(p) || length(y) < 10) stop("Invalid calibration arrays")
  # Brier uses unmodified probabilities; clipping only makes logit finite.
  clipped <- pmin(pmax(p, 1e-6), 1 - 1e-6)
  n_clipped <- sum(p != clipped)
  log_odds <- qlogis(clipped)
  if (length(unique(y)) < 2 || sd(log_odds) < 1e-12) {
    return(data.frame(n = length(y), events = sum(y), mean_pred = mean(p),
                      observed = mean(y), brier = mean((p-y)^2),
                      cal_intercept = NA_real_, cal_slope = NA_real_,
                      clipped_probs = n_clipped))
  }
  fit_intercept <- tryCatch(suppressWarnings(glm(y ~ 1, offset = log_odds,
                                              family = binomial())), error = function(e) NULL)
  fit_slope <- tryCatch(suppressWarnings(glm(y ~ log_odds, family = binomial())),
                        error = function(e) NULL)
  inter <- if (is.null(fit_intercept) || !isTRUE(fit_intercept$converged)) NA_real_ else unname(coef(fit_intercept)[1])
  slope <- if (is.null(fit_slope) || !isTRUE(fit_slope$converged)) NA_real_ else unname(coef(fit_slope)["log_odds"])
  data.frame(n = length(y), events = sum(y), mean_pred = mean(p),
             observed = mean(y), brier = mean((p-y)^2),
             cal_intercept = inter, cal_slope = slope, clipped_probs = n_clipped)
}

class_metrics <- function(y, pred) {
  tp <- sum(y == 1 & pred == 1)
  fn <- sum(y == 1 & pred == 0)
  fp <- sum(y == 0 & pred == 1)
  tn <- sum(y == 0 & pred == 0)
  data.frame(tp = tp, fn = fn, fp = fp, tn = tn,
             recall = if (tp+fn > 0) tp/(tp+fn) else NA_real_,
             fnr = if (tp+fn > 0) fn/(tp+fn) else NA_real_)
}

rows <- list()
for (model in c("original", "revised")) {
  p <- dat[[paste0(model, "_prob")]]
  pred <- dat[[paste0(model, "_pred")]]
  rows[[model]] <- cbind(model = model,
                         calibration_metrics(dat$target, p),
                         class_metrics(dat$target, pred))
}
overall <- do.call(rbind, rows)
write.csv(overall, file.path(outdir, "overall_metrics.csv"), row.names = FALSE)
print(overall, row.names = FALSE)

subgroup_rows <- list()
for (gvar in c("age", "gender", "race")) {
  for (g in unique(dat[[gvar]])) {
    idx <- dat[[gvar]] == g
    if (!any(idx)) next
    for (model in c("original", "revised")) {
      p <- dat[[paste0(model, "_prob")]][idx]
      pred <- dat[[paste0(model, "_pred")]][idx]
      yy <- dat$target[idx]
      # Unstable regression estimates for small groups should not be presented as robust.
      metrics <- calibration_metrics(yy, p)
      if (sum(yy) < 50 || sum(idx) < 200) {
        metrics$cal_intercept <- NA_real_
        metrics$cal_slope <- NA_real_
      }
      subgroup_rows[[length(subgroup_rows) + 1L]] <- cbind(
        subgroup_variable = gvar, subgroup = as.character(g), model = model,
        metrics, class_metrics(yy, pred),
        calibration_estimate_suppressed = sum(yy) < 50 || sum(idx) < 200)
    }
  }
}
subgroups <- do.call(rbind, subgroup_rows)
write.csv(subgroups, file.path(outdir, "subgroup_metrics.csv"), row.names = FALSE)

# Binned reliability plot: descriptive only, not an independent recalibration.
# Use quantile boundaries while keeping identical predictions in the same bin.
# Isotonic calibration often produces tied values; the effective number of bins
# may be less than 10, and group sizes may differ. This is intentional.
reliability_data <- function(y, p, model, bins = 10L) {
  breaks <- unique(as.numeric(quantile(p, probs = seq(0, 1, length.out = bins + 1L),
                                      na.rm = TRUE, names = FALSE)))
  if (length(breaks) < 2L) {
    b <- rep(1L, length(p))
  } else {
    b <- as.integer(cut(p, breaks = breaks, include.lowest = TRUE,
                        right = TRUE, labels = FALSE))
  }
  d <- aggregate(cbind(predicted = p, observed = y),
                 by = list(bin = b), FUN = mean)
  counts <- aggregate(rep(1L, length(p)), by = list(bin = b), FUN = sum)
  d$n <- counts$x[match(d$bin, counts$bin)]
  d$model <- model
  d
}
rel <- rbind(reliability_data(dat$target, dat$original_prob, "Original"),
             reliability_data(dat$target, dat$revised_prob, "Revised"))
write.csv(rel, file.path(outdir, "reliability_bins.csv"), row.names = FALSE)
pdf(file.path(outdir, "reliability_plot.pdf"), width = 7, height = 5)
plot(c(0, max(rel$predicted, rel$observed, 0.15)),
     c(0, max(rel$predicted, rel$observed, 0.15)),
     type = "n", xlab = "Mean predicted probability", ylab = "Observed fraction readmitted",
     main = "DiaVigil holdout reliability (descriptive)")
abline(0, 1, lty = 2, col = "grey60")
for (model in c("Original", "Revised")) {
  z <- rel[rel$model == model, ]
  z <- z[order(z$predicted), ]
  lines(z$predicted, z$observed, type = "b", pch = if (model == "Original") 16 else 17,
        col = if (model == "Original") "#3B71A9" else "#C66B43")
}
legend("topleft", legend = c("Original", "Revised"), pch = c(16, 17),
       col = c("#3B71A9", "#C66B43"), bty = "n")
dev.off()
cat("Saved overall and subgroup calibration tables and reliability plot to:", outdir, "\n")
