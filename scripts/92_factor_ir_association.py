#!/usr/bin/env python3
"""Factor-IR attribution -- PART 2: genome-wide factor-IR association per
tissue (SLURM CPU, LOCAL FILES ONLY, NO NETWORK).

For each tissue (BRAIN/BLOOD/MUSCLE/TESTIS/LIVER) and each of the (up to 208)
scorable factors: within that tissue, controlling for proliferation +
RIN (the ONLY confound control in scope for this task), quantify how
strongly the factor's activity predicts IR across individuals.

Method: per-intron demean IRratio_corrected within the tissue (removes the
intron's own baseline -- the correct control for a WITHIN-intron,
ACROSS-INDIVIDUAL association, as opposed to Stage 1's cis-FEATURE
regression which only removed the cis-explainable portion of BETWEEN-intron
variance). Then regress the (intron,sample) residual on proliferation_score
+ rin (pooled OLS, one fit per tissue) to remove their average effect. The
resulting residual is correlated (Pearson, per intron, across that intron's
available samples) against each factor's per-sample activity -- this is a
partial correlation of activity vs IR, with the intron's own baseline and
proliferation+RIN partialled out.

Writes:
  results/factor_ir/factor_tissue_association.tsv (the FACTOR x TISSUE table
    -- mean_r, median_r, frac_strong, n_introns per factor per tissue)
  results/factor_ir/named_factor_intron_correlations.tsv (per-intron r for
    PCBP1/TIA1/U2AF2/PTBP1 in each tissue -- input to Part 3's eCLIP check)
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results/factor_ir"
TISSUES = ["BRAIN", "BLOOD", "MUSCLE", "TESTIS", "LIVER"]
MIN_SAMPLES_PER_INTRON = 30  # of up to 60
STRONG_R = 0.3
NAMED_FACTORS = ["PCBP1", "TIA1", "U2AF2", "PTBP1"]


def process_tissue(tissue):
    print(f"=== {tissue} ===", flush=True)
    df = pd.read_parquet(f"{RES}/{tissue}/master_table.parquet")
    factor_cols = [c for c in df.columns if c not in
                   ["intron_id", "IRratio_corrected", "retention_confidence", "sample_id", "tissue",
                    "length", "length_tier", "gc_content", "mappability_score", "host_biotype",
                    "minor_intron_U12", "polyA_site_present", "alt3ss_present", "intron_abundance_Ai",
                    "prolif_score", "log10_depth", "rin"]]
    print(f"[{tissue}] rows={len(df)} introns={df['intron_id'].nunique()} "
          f"samples={df['sample_id'].nunique()} factors={len(factor_cols)}", flush=True)

    pivot_ir = df.pivot_table(index="sample_id", columns="intron_id", values="IRratio_corrected")
    n_obs = pivot_ir.notna().sum(axis=0)
    keep_introns = n_obs[n_obs >= MIN_SAMPLES_PER_INTRON].index
    pivot_ir = pivot_ir[keep_introns]
    print(f"[{tissue}] introns with >={MIN_SAMPLES_PER_INTRON}/60 samples: {len(keep_introns)}", flush=True)

    r0 = pivot_ir.subtract(pivot_ir.mean(axis=0), axis=1)  # per-intron demean

    covar = df.drop_duplicates("sample_id").set_index("sample_id")[["prolif_score", "rin"]]
    covar = covar.reindex(r0.index)

    long = r0.melt(ignore_index=False, var_name="intron_id", value_name="r0").dropna()
    long = long.join(covar)
    lr = LinearRegression().fit(long[["prolif_score", "rin"]], long["r0"])
    long["r1"] = long["r0"] - lr.predict(long[["prolif_score", "rin"]])
    r1 = long.reset_index().pivot(index="sample_id", columns="intron_id", values="r1")
    print(f"[{tissue}] residualized (intron-demean + prolif/rin regressed out)", flush=True)

    activity_by_sample = df.drop_duplicates("sample_id").set_index("sample_id")[factor_cols]
    activity_by_sample = activity_by_sample.reindex(r1.index)

    summary_rows = []
    named_rows = []
    for i, factor in enumerate(factor_cols):
        c = r1.corrwith(activity_by_sample[factor], method="pearson")
        c = c.dropna()
        if len(c) == 0:
            continue
        mean_r = c.mean()
        median_r = c.median()
        frac_strong = (c.abs() > STRONG_R).mean()
        summary_rows.append((factor, tissue, mean_r, median_r, frac_strong, len(c)))
        if factor in NAMED_FACTORS:
            for iid, r in c.items():
                named_rows.append((factor, tissue, iid, r))
        if (i + 1) % 50 == 0:
            print(f"[{tissue}] {i+1}/{len(factor_cols)} factors done", flush=True)

    return summary_rows, named_rows


def main():
    all_summary = []
    all_named = []
    for tissue in TISSUES:
        summary_rows, named_rows = process_tissue(tissue)
        all_summary.extend(summary_rows)
        all_named.extend(named_rows)

    summary_df = pd.DataFrame(all_summary, columns=["factor", "tissue", "mean_r", "median_r",
                                                      "frac_strong", "n_introns"])
    summary_df.to_csv(f"{RES}/factor_tissue_association.tsv", sep="\t", index=False)
    print(f"\nWrote {RES}/factor_tissue_association.tsv ({len(summary_df)} rows)")

    named_df = pd.DataFrame(all_named, columns=["factor", "tissue", "intron_id", "r"])
    named_df.to_csv(f"{RES}/named_factor_intron_correlations.tsv", sep="\t", index=False)
    print(f"Wrote {RES}/named_factor_intron_correlations.tsv ({len(named_df)} rows)")


if __name__ == "__main__":
    sys.exit(main())
