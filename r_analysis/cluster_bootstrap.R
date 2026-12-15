#!/usr/bin/env Rscript
# Paired cluster bootstrap of recall difference and descriptive subgroup false-negative rates.
# This resamples patients with replacement, including all encounters each time.
# Models and threshold decisions remain fixed; it does NOT include model refitting uncertainty.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1L) stop("Supply input CSV")
file <- args[[1]]
outdir <- if (length(args) >= 2L) args[[2]] else "r_analysis/outputs"
B <- if (length(args) >= 3L) as.integer(args[[3]]) else 1000L
if (is.na(B) || B < 100L) stop("Choose at least 100 bootstrap replicates")
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)
d <- read.csv(file, stringsAsFactors = FALSE)
needed <- c("patient_group_id", "target", "original_pred", "revised_pred", "age", "gender", "race")
if (!all(needed %in% names(d))) stop("Missing required columns")
if (anyNA(d[, needed])) stop("Missing values not supported; inspect inputs")
if (!all(d$target %in% 0:1) ||
    !all(d$original_pred %in% 0:1) || !all(d$revised_pred %in% 0:1)) stop("Invalid binary values")

# Pairwise recall difference for the exact same patient draws.
patient <- as.integer(factor(d$patient_group_id))
P <- max(patient)
mat <- rowsum(cbind(pos = as.integer(d$target == 1),
                    original_tp = as.integer(d$target == 1 & d$original_pred == 1),
                    revised_tp = as.integer(d$target == 1 & d$revised_pred == 1)),
              group = patient, reorder = TRUE)
calc_delta <- function(indices) {
  s <- colSums(mat[indices, , drop = FALSE])
  if (s["pos"] == 0) return(NA_real_)
  (s["revised_tp"] - s["original_tp"]) / s["pos"]
}
set.seed(42)
observed_delta <- calc_delta(seq_len(P))
boots <- replicate(B, calc_delta(sample.int(P, size = P, replace = TRUE)))
boots <- boots[is.finite(boots)]
if (length(boots) < B * 0.95) stop("Too many degenerate bootstrap replicates")
ci <- unname(quantile(boots, c(0.025, 0.975), na.rm = TRUE))
summary <- data.frame(metric = "revised_minus_original_recall",
                      observed = observed_delta, ci_lower = ci[1], ci_upper = ci[2],
                      requested_replicates = B, valid_replicates = length(boots),
                      patient_clusters = P)
write.csv(summary, file.path(outdir, "paired_recall_bootstrap.csv"), row.names = FALSE)
print(summary)

# Subgroup-specific FNR intervals: same globally sampled patient clusters in each replicate.
# We use preaggregated patient-level counts for efficient repeated resampling.
groups <- list()
for (variable in c("age", "gender", "race")) {
  for (value in unique(as.character(d[[variable]]))) {
    idx <- as.character(d[[variable]]) == value
    positives <- sum(idx & d$target == 1)
    if (positives < 50L) next  # avoids generating very sparse subgroup intervals
    groups[[length(groups) + 1L]] <- list(variable = variable,
                                          value = value, index = idx,
                                          positives = positives)
  }
}
if (length(groups) > 0L) {
  value_columns <- list()
  for (i in seq_along(groups)) {
    g <- groups[[i]]
    value_columns[[paste0("pos_", i)]] <- as.integer(g$index & d$target == 1)
    value_columns[[paste0("fn_", i)]] <- as.integer(g$index & d$target == 1 & d$revised_pred == 0)
  }
  grouped_matrix <- rowsum(as.matrix(as.data.frame(value_columns)),
                            group = patient, reorder = TRUE)
  observed <- colSums(grouped_matrix)
  s_boot <- matrix(NA_real_, nrow = B, ncol = length(groups))
  set.seed(43)
  for (b in seq_len(B)) {
    ids <- sample.int(P, size = P, replace = TRUE)
    s <- colSums(grouped_matrix[ids, , drop = FALSE])
    for (j in seq_along(groups)) {
      npos <- s[paste0("pos_", j)]
      if (npos > 0) s_boot[b, j] <- s[paste0("fn_", j)] / npos
    }
  }
  result <- do.call(rbind, lapply(seq_along(groups), function(j) {
    g <- groups[[j]]
    lohi <- unname(quantile(s_boot[, j], c(0.025, 0.975), na.rm = TRUE))
    data.frame(variable = g$variable, subgroup = g$value,
               n_positive = g$positives,
               revised_fnr = observed[paste0("fn_", j)] / observed[paste0("pos_", j)],
               ci_lower = lohi[1], ci_upper = lohi[2],
               valid_replicates = sum(is.finite(s_boot[, j])))
  }))
  write.csv(result, file.path(outdir, "subgroup_fnr_bootstrap.csv"), row.names = FALSE)
  print(result)
}
cat("Bootstrap tables saved to:", outdir, "\n")
