#!/usr/bin/env python3
import os
"""READ-ONLY: export per-intron per-tissue retention-level summaries from the
existing within-tissue IR data (results/subregion_rerun/{GROUP}/master_table.parquet
-- the same source used by scripts/102 and 111 for the factor-IR correlations).
Does NOT recompute IR. Restricts to each tissue's keep_introns set (n_obs >= 50
donors), matching tissue_correlated_introns.tsv 1:1.

Writes:
  results/trans_biology/intron_retention_by_tissue.tsv
Columns:
  tissue, intron_id, mean_ir, frac_donors_ir_above_0.1, median_retention_confidence, n_donors
"""
import sys

import pandas as pd

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results/subregion_rerun"
OUT = f"{ROOT}/results/trans_biology/intron_retention_by_tissue.tsv"
GROUPS = ["CORTEX", "TESTIS", "MUSCLE", "LIVER", "BLOOD"]
MIN_SAMPLES_PER_INTRON = 50  # of up to 100, matches scripts/102 & 111


def process_group(group):
    df = pd.read_parquet(f"{RES}/{group}/master_table.parquet",
                          columns=["intron_id", "sample_id", "IRratio_corrected", "retention_confidence"])

    n_obs = df.groupby("intron_id")["IRratio_corrected"].apply(lambda s: s.notna().sum())
    keep_introns = n_obs[n_obs >= MIN_SAMPLES_PER_INTRON].index
    df = df[df["intron_id"].isin(keep_introns)]
    df = df.dropna(subset=["IRratio_corrected"])

    g = df.groupby("intron_id")
    out = pd.DataFrame({
        "mean_ir": g["IRratio_corrected"].mean(),
        "frac_donors_ir_above_0.1": g["IRratio_corrected"].apply(lambda s: (s > 0.1).mean()),
        "median_retention_confidence": g["retention_confidence"].median(),
        "n_donors": g["IRratio_corrected"].size(),
    }).reset_index()
    out.insert(0, "tissue", group)
    return out


def main():
    all_rows = []
    for group in GROUPS:
        out = process_group(group)
        print(f"[{group}] n_introns={len(out)}", flush=True)
        all_rows.append(out)

    result = pd.concat(all_rows, ignore_index=True)
    result = result[["tissue", "intron_id", "mean_ir", "frac_donors_ir_above_0.1",
                      "median_retention_confidence", "n_donors"]]
    result.to_csv(OUT, sep="\t", index=False)
    print(f"\nWrote {OUT} ({len(result)} rows)")

    # sanity: compare per-tissue counts and intron_id join to tissue_correlated_introns.tsv
    tci = pd.read_csv(f"{ROOT}/results/trans_biology/tissue_correlated_introns.tsv", sep="\t")
    for group in GROUPS:
        n_here = (result["tissue"] == group).sum()
        n_tci = (tci["tissue"] == group).sum()
        print(f"[{group}] this_file={n_here} tissue_correlated_introns.tsv={n_tci} "
              f"{'MATCH' if n_here == n_tci else 'MISMATCH'}")

    merged = result.merge(tci, on=["tissue", "intron_id"], how="left", indicator=True)
    join_frac = (merged["_merge"] == "both").mean()
    print(f"\nJoin fraction to tissue_correlated_introns.tsv: {join_frac:.4f}")


if __name__ == "__main__":
    sys.exit(main())
