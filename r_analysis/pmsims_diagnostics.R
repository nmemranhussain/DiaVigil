
args <- commandArgs(trailingOnly = TRUE)

result_file <- args[1]
plot_file <- args[2]

library(pmsims)

result <- readRDS(result_file)

cat("STEP 10: PMSIMS DIAGNOSTIC REVIEW\n")
cat("====================================\n")

cat("Estimated sample size:",
    result$min_n, "\n")

cat("Search status:",
    result$status, "\n")

cat("\nLearning-curve sample-size interval:\n")
print(result$diagnostics$curve$n_ci)

cat("\nShape-free cross-check estimate:\n")
print(result$diagnostics$crosscheck_n)

cat("\nGenerating learning-curve plot...\n")

png(
    filename = plot_file,
    width = 1200,
    height = 850,
    res = 130
)

print(plot(result))
dev.off()

cat("PLOT CREATED SUCCESSFULLY\n")
