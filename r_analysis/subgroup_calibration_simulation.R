
# DiaVigil R Companion
# Subgroup calibration-slope precision study

set.seed(2027)

args <- commandArgs(trailingOnly = TRUE)
output_dir <- args[1]

dir.create(output_dir, recursive = TRUE,
           showWarnings = FALSE)

# Simulation assumptions
prevalence <- 0.1134
n_reps <- 500

# Illustrative subgroup encounter counts
sample_sizes <- c(200, 518, 1000, 4433)

# Construct a correctly calibrated synthetic risk model
beta <- 0.75

reference_x <- qnorm(seq(
  0.0005, 0.9995, length.out = 1000
))

intercept <- uniroot(
  function(a) {
    mean(plogis(a + beta * reference_x)) - prevalence
  },
  interval = c(-5, 0)
)$root

simulate_once <- function(n) {

  x <- rnorm(n)

  # Correctly calibrated probabilities by construction
  p <- plogis(intercept + beta * x)

  # Simulated binary outcomes
  y <- rbinom(n, size = 1, prob = p)

  if (length(unique(y)) < 2) {
    return(c(slope = NA_real_, events = sum(y)))
  }

  # Estimate calibration slope on simulated observations
  fit <- suppressWarnings(
    glm(
      y ~ qlogis(p),
      family = binomial()
    )
  )

  slope <- unname(coef(fit)[2])
  if (!isTRUE(fit$converged) || !is.finite(slope)) slope <- NA_real_
  c(slope = slope, events = sum(y))
}

results <- list()

for (n in sample_sizes) {

  sims <- replicate(n_reps, simulate_once(n))

  slopes <- sims["slope", ]
  events <- sims["events", ]

  valid <- slopes[is.finite(slopes)]
  if (length(valid) < n_reps * 0.95) {
    stop("Too many nonconverged or invalid calibration-slope estimates for n=", n)
  }

  results[[as.character(n)]] <- data.frame(
    encounters = n,
    mean_positive_outcomes = mean(events),
    median_slope = median(valid),
    slope_2_5_percentile = unname(
      quantile(valid, 0.025)
    ),
    slope_97_5_percentile = unname(
      quantile(valid, 0.975)
    ),
    slope_sd = sd(valid),
    valid_replicates = length(valid)
  )
}

summary_table <- do.call(rbind, results)
rownames(summary_table) <- NULL

cat("SUBGROUP CALIBRATION SIMULATION\n")
cat("=======================================\n")
cat("Target prevalence:", prevalence, "\n")
cat("True calibration slope: 1.0\n")
cat("Replicates per sample size:", n_reps, "\n\n")

print(summary_table, row.names = FALSE)

write.csv(
  summary_table,
  file.path(
    output_dir,
    "subgroup_calibration_simulation.csv"
  ),
  row.names = FALSE
)

# Graph
png(
  file.path(
    output_dir,
    "subgroup_calibration_precision.png"
  ),
  width = 1100,
  height = 800,
  res = 130
)

plot(
  summary_table$encounters,
  summary_table$median_slope,
  log = "x",
  ylim = range(
    c(1,
      summary_table$slope_2_5_percentile,
      summary_table$slope_97_5_percentile)
  ),
  pch = 19,
  xlab = "Subgroup encounters (log scale)",
  ylab = "Estimated calibration slope",
  main = "Subgroup Size and Calibration-Slope Precision"
)

segments(
  x0 = summary_table$encounters,
  y0 = summary_table$slope_2_5_percentile,
  x1 = summary_table$encounters,
  y1 = summary_table$slope_97_5_percentile,
  lwd = 2
)

abline(h = 1, lty = 2)

grid()
dev.off()

cat("\nRESULT FILES SAVED SUCCESSFULLY\n")
