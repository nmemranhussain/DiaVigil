
library(pmsims)

args <- commandArgs(trailingOnly = TRUE)
output_dir <- args[1]

set.seed(2027)

cat("STEP 11: STABILITY ANALYSIS\n")
cat("========================================\n")
cat("Package:", as.character(packageVersion("pmsims")), "\n")
cat("Replicates: 1000\n")
cat("Target calibration slope: 0.85\n\n")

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
    n_reps_total = 1000,
    mean_or_assurance = "assurance",
    min_sample_size = 200,
    max_sample_size = 15000,
    test_n = 10000,
    method = "curve",
    auto_n_reps_total = FALSE,
    progress = FALSE
)

cat("\n========================================\n")
cat("NEW SIMULATION RESULTS\n")
cat("========================================\n")

print(result)

cat("\nSearch status:", result$status, "\n")
cat("Estimated sample size:", result$min_n, "\n")

ci <- result$diagnostics$curve$n_ci
crosscheck <- result$diagnostics$crosscheck_n

cat("Learning-curve interval:", ci, "\n")
cat("Shape-free estimate:", crosscheck, "\n")

saveRDS(
    result,
    file.path(output_dir, "pmsims_result_1000.rds")
)

summary_table <- data.frame(
    replicates = 1000,
    seed = 2027,
    status = as.character(result$status),
    estimated_n = as.numeric(result$min_n),
    interval_low = ci[1],
    interval_high = ci[2],
    shape_free_n = as.numeric(crosscheck)
)

write.csv(
    summary_table,
    file.path(output_dir, "pmsims_summary_1000.csv"),
    row.names = FALSE
)

png(
    file.path(output_dir, "pmsims_learning_curve_1000.png"),
    width = 1200,
    height = 850,
    res = 130
)

print(plot(result))
dev.off()

cat("\nRESULTS SAVED SUCCESSFULLY\n")
