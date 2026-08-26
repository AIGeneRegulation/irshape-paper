#!/usr/bin/env python3
"""Trans-regulon biology -- PART 1: per-intron, per-factor activity-IR
correlation (SLURM CPU, LOCAL FILES ONLY, NO NETWORK). One tissue per
invocation (sys.argv[1]).

Identical method to scripts/102_subregion_association.py /
111_subregion_association_3tissue.py (per-intron demean IRratio_corrected
within the group, regress the (intron,sample) residual on
proliferation_score + rin via one pooled OLS fit, correlate residual
against each factor's per-sample activity, Pearson, per intron) -- but
UNLIKE those scripts, this one PERSISTS the full per-intron correlation
(not just the factor-level mean/median/frac_strong summary), for ALL
factor columns present in the tissue's master_table.parquet (not just the
|mean_r|>=0.1 "surviving" factors), because downstream validation
(knockdown, eCLIP) needs correlation-defined target sets for specific
named factors (SRSF1, PCBP1, TIA1, U2AF2, UPF1, PTBP1, FUS, HNRNPC)
regardless of whether they cleared the survivor threshold.

Writes:
  results/trans_biology/factor_intron_r_<TISSUE>.parquet  (factor, intron_id, r)
  results/trans_biology/measurable_introns_<TISSUE>.tsv   (intron_id)  -- the
    per-tissue measurable background (>=50/100 samples with a high-conf
    IRratio_corrected value), shared across all factors in that tissue.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
SUBREGION = f"{ROOT}/results/subregion_rerun"
OUT = f"{ROOT}/results/trans_biology"
MIN_SAMPLES_PER_INTRON = 50  # of up to 100, matches scripts 102/111
os.makedirs(OUT, exist_ok=True)

NON_FACTOR_COLS = ["intron_id", "IRratio_corrected", "retention_confidence", "sample_id", "group",
                   "length", "length_tier", "gc_content", "mappability_score", "host_biotype",
                   "minor_intron_U12", "polyA_site_present", "alt3ss_present", "intron_abundance_Ai",
                   "prolif_score", "log10_depth", "rin"]


def main():
    tissue = sys.argv[1]
    print(f"=== {tissue} ===", flush=True)
    df = pd.read_parquet(f"{SUBREGION}/{tissue}/master_table.parquet")
    factor_cols = [c for c in df.columns if c not in NON_FACTOR_COLS]
    print(f"[{tissue}] rows={len(df)} introns={df['intron_id'].nunique()} "
          f"samples={df['sample_id'].nunique()} factors={len(factor_cols)}", flush=True)

    pivot_ir = df.pivot_table(index="sample_id", columns="intron_id", values="IRratio_corrected")
    n_obs = pivot_ir.notna().sum(axis=0)
    keep_introns = n_obs[n_obs >= MIN_SAMPLES_PER_INTRON].index
    pivot_ir = pivot_ir[keep_introns]
    print(f"[{tissue}] introns with >={MIN_SAMPLES_PER_INTRON}/100 samples: {len(keep_introns)}", flush=True)

    pd.DataFrame({"intron_id": keep_introns}).to_csv(
        f"{OUT}/measurable_introns_{tissue}.tsv", sep="\t", index=False)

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

    out_frames = []
    for i, factor in enumerate(factor_cols):
        c = r1.corrwith(activity_by_sample[factor], method="pearson")
        c = c.dropna()
        if len(c) == 0:
            continue
        out_frames.append(pd.DataFrame({"factor": factor, "intron_id": c.index, "r": c.values}))
        if (i + 1) % 50 == 0:
            print(f"[{tissue}] {i+1}/{len(factor_cols)} factors done", flush=True)

    out = pd.concat(out_frames, ignore_index=True)
    out.to_parquet(f"{OUT}/factor_intron_r_{tissue}.parquet", index=False)
    print(f"\n[{tissue}] wrote {OUT}/factor_intron_r_{tissue}.parquet ({len(out)} rows, "
          f"{out['factor'].nunique()} factors, {out['intron_id'].nunique()} introns)")


if __name__ == "__main__":
    sys.exit(main())
