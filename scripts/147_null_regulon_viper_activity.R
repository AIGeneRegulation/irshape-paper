#!/usr/bin/env Rscript
# Null-regulon control -- PART 2: VIPER activity for the 200 null regulons,
# PER TISSUE (SLURM CPU, LOCAL FILES ONLY, NO NETWORK). argv[1] = tissue.
#
# Identical VIPER call to scripts/100_subregion_viper_activity.R (same
# minsize=20) and the SAME per-tissue signature that produced the real
# activity_matrix.tsv -- only the regulon differs (200 null regulons from
# scripts/146_null_regulon_build.py in place of the 208 real factors).

args <- commandArgs(trailingOnly = TRUE)
TISSUE <- args[1]

suppressMessages({
  library(viper)
  library(readr)
  library(dplyr)
  library(tibble)
})

ROOT <- Sys.getenv("IR_NMD_FATE_ROOT", ".")
SUBREGION <- file.path(ROOT, "results/subregion_rerun", TISSUE)
OUT <- file.path(ROOT, "results/trans_biology/null_regulons")

as_regulon_network <- function(regulons) {
  regulators <- unique(regulons[["regulator"]])
  sapply(regulators, function(regulator_oi) {
    X <- regulons %>% filter(regulator %in% regulator_oi)
    list(tfmode = setNames(X[["tfmode"]], X[["target"]]), likelihood = X[["likelihood"]])
  }, simplify = FALSE)
}

cat(sprintf("=== [%s] Loading null regulon ===\n", TISSUE))
reg_tab <- read_tsv(file.path(OUT, sprintf("activity_regulon_null_%s.tsv", TISSUE)), show_col_types = FALSE)
regulon <- as_regulon_network(reg_tab)
cat(sprintf("Null regulons: %d\n", length(regulon)))

cat(sprintf("=== [%s] Loading signature (same signature as the real run) ===\n", TISSUE))
sig <- read_tsv(file.path(SUBREGION, "activity_signature.tsv"), show_col_types = FALSE) %>%
  column_to_rownames("EVENT") %>%
  as.matrix()
cat(sprintf("Signature: %d events x %d samples\n", nrow(sig), ncol(sig)))

cat("=== Running VIPER on null regulons (minsize=20) ===\n")
activities <- viper(sig, regulon, verbose = FALSE, minsize = 20)
cat(sprintf("VIPER ran OK. Null activity matrix: %d null regulons x %d samples\n",
            nrow(activities), ncol(activities)))
if (nrow(activities) != length(regulon)) {
  cat(sprintf("WARNING: %d of %d null regulons dropped by VIPER's minsize filter\n",
              length(regulon) - nrow(activities), length(regulon)))
}

act_df <- as.data.frame(activities) %>% rownames_to_column("factor")
write_tsv(act_df, file.path(OUT, sprintf("activity_matrix_null_%s.tsv", TISSUE)))
cat(sprintf("[%s] DONE\n", TISSUE))
