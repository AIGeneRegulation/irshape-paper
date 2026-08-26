#!/usr/bin/env Rscript
# Stage 1 -- PART 1f: VIPER activity for all 40 samples (SLURM CPU, LOCAL FILES
# ONLY, NO NETWORK). Same method as the validated smoke test (script 71/74),
# applied to the full 5-tissue, 40-sample cohort with a global-mean-centered
# signature (script 79).

suppressMessages({
  library(viper)
  library(readr)
  library(dplyr)
  library(tibble)
})

ROOT <- Sys.getenv("IR_NMD_FATE_ROOT", ".")
OUT <- file.path(ROOT, "results/stage1")

as_regulon_network <- function(regulons) {
  regulators <- unique(regulons[["regulator"]])
  sapply(regulators, function(regulator_oi) {
    X <- regulons %>% filter(regulator %in% regulator_oi)
    list(tfmode = setNames(X[["tfmode"]], X[["target"]]), likelihood = X[["likelihood"]])
  }, simplify = FALSE)
}

cat("=== Loading combined regulon ===\n")
reg_tab <- read_tsv(file.path(OUT, "activity_regulon.tsv"), show_col_types = FALSE)
regulon <- as_regulon_network(reg_tab)
cat(sprintf("Factors in combined regulon: %d\n", length(regulon)))

cat("=== Loading signature ===\n")
sig <- read_tsv(file.path(OUT, "activity_signature.tsv"), show_col_types = FALSE) %>%
  column_to_rownames("EVENT") %>%
  as.matrix()
cat(sprintf("Signature: %d events x %d samples\n", nrow(sig), ncol(sig)))

cat("=== Running VIPER (minsize=20) ===\n")
activities <- viper(sig, regulon, verbose = FALSE, minsize = 20)
cat(sprintf("VIPER ran OK. Activity matrix: %d factors x %d samples\n",
            nrow(activities), ncol(activities)))

act_df <- as.data.frame(activities) %>% rownames_to_column("factor")
write_tsv(act_df, file.path(OUT, "activity_matrix.tsv"))
cat(sprintf("Wrote %s\n", file.path(OUT, "activity_matrix.tsv")))
cat("DONE\n")
