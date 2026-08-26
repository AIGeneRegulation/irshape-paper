#!/usr/bin/env Rscript
# Crosswalk v2 -- PART 4 VIPER smoke test (SLURM CPU, LOCAL FILES ONLY, NO NETWORK).
# Identical to script 71 (v1 smoke test) but reads results/crosswalk_smoke_test_v2/
# (built by script 73 from the v2, CO_A-based crosswalk) -- isolates whether the v2
# crosswalk's slightly larger event pool changes the brain-vs-blood VIPER signal.

suppressMessages({
  library(viper)
  library(readr)
  library(dplyr)
  library(tibble)
})

ROOT <- Sys.getenv("IR_NMD_FATE_ROOT", ".")
OUT <- file.path(ROOT, "results/crosswalk_smoke_test_v2")

as_regulon_network <- function(regulons) {
  regulators <- unique(regulons[["regulator"]])
  sapply(regulators, function(regulator_oi) {
    X <- regulons %>% filter(regulator %in% regulator_oi)
    list(tfmode = setNames(X[["tfmode"]], X[["target"]]), likelihood = X[["likelihood"]])
  }, simplify = FALSE)
}

cat("=== Loading combined regulon (v2) ===\n")
reg_tab <- read_tsv(file.path(OUT, "combined_regulon.tsv"), show_col_types = FALSE)
regulon <- as_regulon_network(reg_tab)
cat(sprintf("Factors in combined regulon: %d\n", length(regulon)))

cat("=== Loading signature (v2) ===\n")
sig <- read_tsv(file.path(OUT, "signature.tsv"), show_col_types = FALSE) %>%
  column_to_rownames("EVENT") %>%
  as.matrix()
cat(sprintf("Signature: %d events x %d samples\n", nrow(sig), ncol(sig)))

sample_groups <- read_tsv(file.path(OUT, "sample_groups.tsv"), show_col_types = FALSE)

cat("=== Running VIPER (minsize=20) ===\n")
activities <- viper(sig, regulon, verbose = FALSE, minsize = 20)
cat(sprintf("VIPER ran OK. Activity matrix: %d factors x %d samples\n",
            nrow(activities), ncol(activities)))

act_df <- as.data.frame(activities) %>% rownames_to_column("factor")
write_tsv(act_df, file.path(OUT, "viper_activities.tsv"))

brain_samples <- sample_groups$sample_id[sample_groups$tissue == "Brain - Cortex"]
blood_samples <- sample_groups$sample_id[sample_groups$tissue == "Whole Blood"]

mean_brain <- rowMeans(activities[, brain_samples, drop = FALSE])
mean_blood <- rowMeans(activities[, blood_samples, drop = FALSE])
delta <- mean_brain - mean_blood
res <- data.frame(factor = rownames(activities), mean_brain = mean_brain,
                   mean_blood = mean_blood, delta_brain_minus_blood = delta) %>%
  arrange(desc(abs(delta_brain_minus_blood)))
write_tsv(res, file.path(OUT, "viper_brain_vs_blood_delta.tsv"))

cat("\n=== Top 15 factors by |brain - blood| activity delta ===\n")
print(head(res, 15))

cat("\n=== Soft sanity check: known neural / tissue-specific SFs, if present ===\n")
known <- c("RBFOX2", "RBFOX1", "NOVA1", "NOVA2", "PTBP1", "PTBP2", "MBNL1", "MBNL2",
           "SRRM4", "ESRP1", "ESRP2", "QKI", "CELF1", "CELF2")
present <- known[known %in% res$factor]
if (length(present) > 0) {
  print(res %>% filter(factor %in% present))
} else {
  cat("(none of the probed known neural/tissue SFs made it into the scorable regulon)\n")
}

cat("\nDONE\n")
