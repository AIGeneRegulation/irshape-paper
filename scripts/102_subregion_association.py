#!/usr/bin/env python3
"""Brain/blood subregion re-run -- PART 2: genome-wide factor-IR association
per group (SLURM CPU, LOCAL FILES ONLY, NO NETWORK). Mirrors
scripts/92_factor_ir_association.py exactly (CORTEX/BLOOD replacing the
5-tissue list; MIN_SAMPLES_PER_INTRON scaled from 30/60 to 50/100 to keep
the same >=50% coverage requirement at the higher n). No eCLIP-input
named-factor table -- Part 3 is dropped for this re-run (K562/HepG2 eCLIP
cannot be validly applied to brain/blood tissue).

For each group (CORTEX/BLOOD) and each of the (up to 208) scorable factors:
within that group, controlling for proliferation + RIN, quantify how
strongly the factor's activity predicts IR across individuals.

Method: per-intron demean IRratio_corrected within the group, regress the
(intron,sample) residual on proliferation_score + rin (pooled OLS, one fit
per group), correlate residual (Pearson, per intron) against each factor's
per-sample activity.

Writes:
  results/subregion_rerun/factor_group_association.tsv (mean_r, median_r,
    frac_strong, n_introns per factor per group)
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results/subregion_rerun"
GROUPS = ["CORTEX", "BLOOD"]
MIN_SAMPLES_PER_INTRON = 50  # of up to 100
STRONG_R = 0.3


def process_group(group):
    print(f"=== {group} ===", flush=True)
    df = pd.read_parquet(f"{RES}/{group}/master_table.parquet")
    factor_cols = [c for c in df.columns if c not in
                   ["intron_id", "IRratio_corrected", "retention_confidence", "sample_id", "group",
                    "length", "length_tier", "gc_content", "mappability_score", "host_biotype",
                    "minor_intron_U12", "polyA_site_present", "alt3ss_present", "intron_abundance_Ai",
                    "prolif_score", "log10_depth", "rin"]]
    print(f"[{group}] rows={len(df)} introns={df['intron_id'].nunique()} "
          f"samples={df['sample_id'].nunique()} factors={len(factor_cols)}", flush=True)

    pivot_ir = df.pivot_table(index="sample_id", columns="intron_id", values="IRratio_corrected")
    n_obs = pivot_ir.notna().sum(axis=0)
    keep_introns = n_obs[n_obs >= MIN_SAMPLES_PER_INTRON].index
    pivot_ir = pivot_ir[keep_introns]
    print(f"[{group}] introns with >={MIN_SAMPLES_PER_INTRON}/100 samples: {len(keep_introns)}", flush=True)

    r0 = pivot_ir.subtract(pivot_ir.mean(axis=0), axis=1)  # per-intron demean

    covar = df.drop_duplicates("sample_id").set_index("sample_id")[["prolif_score", "rin"]]
    covar = covar.reindex(r0.index)

    long = r0.melt(ignore_index=False, var_name="intron_id", value_name="r0").dropna()
    long = long.join(covar)
    lr = LinearRegression().fit(long[["prolif_score", "rin"]], long["r0"])
    long["r1"] = long["r0"] - lr.predict(long[["prolif_score", "rin"]])
    r1 = long.reset_index().pivot(index="sample_id", columns="intron_id", values="r1")
    print(f"[{group}] residualized (intron-demean + prolif/rin regressed out)", flush=True)

    activity_by_sample = df.drop_duplicates("sample_id").set_index("sample_id")[factor_cols]
    activity_by_sample = activity_by_sample.reindex(r1.index)

    summary_rows = []
    for i, factor in enumerate(factor_cols):
        c = r1.corrwith(activity_by_sample[factor], method="pearson")
        c = c.dropna()
        if len(c) == 0:
            continue
        mean_r = c.mean()
        median_r = c.median()
        frac_strong = (c.abs() > STRONG_R).mean()
        summary_rows.append((factor, group, mean_r, median_r, frac_strong, len(c)))
        if (i + 1) % 50 == 0:
            print(f"[{group}] {i+1}/{len(factor_cols)} factors done", flush=True)

    return summary_rows


def main():
    all_summary = []
    for group in GROUPS:
        summary_rows = process_group(group)
        all_summary.extend(summary_rows)

    summary_df = pd.DataFrame(all_summary, columns=["factor", "group", "mean_r", "median_r",
                                                      "frac_strong", "n_introns"])
    summary_df.to_csv(f"{RES}/factor_group_association.tsv", sep="\t", index=False)
    print(f"\nWrote {RES}/factor_group_association.tsv ({len(summary_df)} rows)")


if __name__ == "__main__":
    sys.exit(main())
