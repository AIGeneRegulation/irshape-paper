#!/usr/bin/env Rscript
# Brain/blood subregion re-run -- PART 1f: VIPER activity, PER GROUP (SLURM
# CPU, LOCAL FILES ONLY, NO NETWORK). argv[1] = group (CORTEX/BLOOD).
# Identical to scripts/90_factor_ir_viper_activity.R.

args <- commandArgs(trailingOnly = TRUE)
GROUP <- args[1]

suppressMessages({
  library(viper)
  library(readr)
  library(dplyr)
  library(tibble)
})

ROOT <- Sys.getenv("IR_NMD_FATE_ROOT", ".")
OUT <- file.path(ROOT, "results/subregion_rerun", GROUP)

as_regulon_network <- function(regulons) {
  regulators <- unique(regulons[["regulator"]])
  sapply(regulators, function(regulator_oi) {
    X <- regulons %>% filter(regulator %in% regulator_oi)
    list(tfmode = setNames(X[["tfmode"]], X[["target"]]), likelihood = X[["likelihood"]])
  }, simplify = FALSE)
}

cat(sprintf("=== [%s] Loading combined regulon ===\n", GROUP))
reg_tab <- read_tsv(file.path(OUT, "activity_regulon.tsv"), show_col_types = FALSE)
regulon <- as_regulon_network(reg_tab)
cat(sprintf("Factors in combined regulon: %d\n", length(regulon)))

cat(sprintf("=== [%s] Loading signature ===\n", GROUP))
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
cat(sprintf("[%s] DONE\n", GROUP))
