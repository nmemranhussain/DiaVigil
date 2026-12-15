
# DiaVigil R Companion
# Preliminary simulation-based sample-size analysis

library(pmsims)

args <- commandArgs(trailingOnly = TRUE)
output_dir <- args[1]

dir.create(output_dir, recursive = TRUE,
           showWarnings = FALSE)

set.seed(42)

cat("DIAVIGIL PMSIMS SIMULATION\n")
cat("====================================\n")
cat("Package version:",
    as.character(packageVersion("pmsims")), "\n")
cat("Outcome prevalence: 0.1134\n")
cat("Model: logistic regression\n")
cat("Target calibration slope: 0.85\n")
cat("Preliminary simulation replicates: 200\n\n")

# Synthetic-data simulation
result <- simulate_binary(
    signal_parameters = 3,
    noise_parameters = 2,
    complexity = 1,
    data_control = list(correlation = 0.3),
    outcome_prevalence = 0.1134,
    maximum_achievable_cstatistic = 0.70,
    model = "glm",
    metric = "calibration_slope",
    target_performance = 0.85,
    n_reps_total = 200,
    mean_or_assurance = "assurance",
    min_sample_size = 200,
    max_sample_size = 15000,
    test_n = 10000,
    progress = FALSE
)

cat("\n====================================\n")
cat("SIMULATION RESULTS\n")
cat("====================================\n")

print(result)

cat("\nSearch status:", result$status, "\n")
cat("Estimated minimum sample size:",
    result$min_n, "\n")

if (!is.null(result$status_message)) {
    cat("Status message:",
        result$status_message, "\n")
}

# Save complete simulation object
saveRDS(
    result,
    file.path(output_dir, "pmsims_result.rds")
)

# Save simple summary
summary_table <- data.frame(
    prevalence = 0.1134,
    signal_predictors = 3,
    noise_predictors = 2,
    assumed_max_cstatistic = 0.70,
    target_calibration_slope = 0.85,
    simulation_replicates = 200,
    search_status = as.character(result$status),
    estimated_minimum_n = as.numeric(result$min_n)
)

write.csv(
    summary_table,
    file.path(output_dir, "pmsims_summary.csv"),
    row.names = FALSE
)

cat("\nRESULT FILES SAVED SUCCESSFULLY\n")
