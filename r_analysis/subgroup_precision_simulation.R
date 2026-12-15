
# Simulate uncertainty in subgroup false-negative rates

set.seed(2027)

args <- commandArgs(trailingOnly = TRUE)
output_dir <- args[1]

dir.create(output_dir, recursive = TRUE,
           showWarnings = FALSE)

# Assumptions
true_fnr <- 0.70
n_reps <- 2000

# Number of actual positive outcomes per subgroup
positive_counts <- c(25, 58, 100, 200, 486)

z <- qnorm(0.975)

# Wilson confidence interval for a binomial proportion
wilson_ci <- function(missed, n) {

  p_hat <- missed / n

  denominator <- 1 + z^2 / n

  center <- (p_hat + z^2 / (2*n)) / denominator

  margin <- (z / denominator) *
    sqrt(
      p_hat * (1 - p_hat) / n +
      z^2 / (4*n^2)
    )

  lower <- pmax(0, center - margin)
  upper <- pmin(1, center + margin)

  list(lower = lower, upper = upper)
}

results <- list()

for (n in positive_counts) {

  # Simulate missed readmissions
  missed <- rbinom(
    n = n_reps,
    size = n,
    prob = true_fnr
  )

  estimated_fnr <- missed / n
  ci <- wilson_ci(missed, n)

  interval_width <- ci$upper - ci$lower

  coverage <- mean(
    ci$lower <= true_fnr &
    ci$upper >= true_fnr
  )

  results[[as.character(n)]] <- data.frame(
    positive_outcomes = n,
    true_fnr = true_fnr,
    average_estimated_fnr = mean(estimated_fnr),
    median_ci_width_pp = median(interval_width) * 100,
    empirical_coverage_percent = coverage * 100,
    simulation_replicates = n_reps
  )
}

summary_table <- do.call(rbind, results)
rownames(summary_table) <- NULL

cat("STEP 12: SUBGROUP PRECISION SIMULATION\n")
cat("========================================\n")
cat("Assumed true FNR:", true_fnr, "\n")
cat("Replicates per sample size:", n_reps, "\n\n")

print(summary_table, row.names = FALSE)

# Save results
write.csv(
  summary_table,
  file.path(output_dir, "subgroup_precision_simulation.csv"),
  row.names = FALSE
)

# Plot sample size versus interval width
png(
  file.path(output_dir, "subgroup_precision_plot.png"),
  width = 1100,
  height = 750,
  res = 130
)

plot(
  summary_table$positive_outcomes,
  summary_table$median_ci_width_pp,
  type = "b",
  pch = 19,
  log = "x",
  xlab = "Number of positive outcomes (log scale)",
  ylab = "Median 95% CI width (percentage points)",
  main = "Subgroup Size and False-Negative Rate Precision"
)

grid()

dev.off()

cat("\nRESULT FILES SAVED SUCCESSFULLY\n")
