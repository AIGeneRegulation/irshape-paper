#!/usr/bin/env python3
import os
"""Covariate adjustment -- STEP 1: report-only correlations of (a) each
factor's VIPER activity and (b) each donor's mean retention against RIN,
ischemic time, sequencing depth, donor age, donor sex. SLURM CPU, LOCAL
FILES ONLY, NO NETWORK. argv[1] = tissue.

Mean retention per donor = mean(IRratio_corrected) across the same
>=50/100-sample introns used by scripts/141 (raw, i.e. NOT residualized --
this step is diagnostic, run before any correction).

MEMORY FIX (2026-08-26): the original version called pd.read_parquet() on
the whole master_table.parquet (long format, one row per (sample_id,
intron_id) pair, ~5.9M rows x 176 columns for CORTEX/MUSCLE/TESTIS incl.
every factor-activity column duplicated across every intron row for a
sample) and then pivoted it -- OOM at 16G on the three largest tissues
(CORTEX/MUSCLE/TESTIS; BLOOD/LIVER happened to fit). Rewritten to stream
the parquet file via pyarrow in column-pruned, row-group batches: pass 1
counts per-intron sample coverage (columns: intron_id, IRratio_corrected
only) to find the >=50/100 keep-set; pass 2 accumulates per-donor sum/count
of IRratio_corrected over the kept introns (same 2 columns + sample_id);
factor activity is read batch-wise over (sample_id + factor columns) with
an early stop once all 100 donors have been seen at least once (activity
is constant per sample_id across intron rows, so first-occurrence is
sufficient). Peak memory is now one row-group batch (a few hundred MB) plus
tiny per-donor/per-intron accumulators, never the full table.

Writes: results/trans_biology/step1_covariate_corr_<TISSUE>.tsv
  (tissue, target, target_kind [activity|mean_retention], covariate, r, p, n)
"""
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
SUBREGION = f"{ROOT}/results/subregion_rerun"
OUT = f"{ROOT}/results/trans_biology"

MIN_SAMPLES_PER_INTRON = 50
BATCH_SIZE = 300_000
COVARIATES = ["rin", "ischemic_time", "log10_depth", "age_mid", "sex"]
NON_FACTOR_COLS = ["intron_id", "IRratio_corrected", "retention_confidence", "sample_id", "group",
                   "length", "length_tier", "gc_content", "mappability_score", "host_biotype",
                   "minor_intron_U12", "polyA_site_present", "alt3ss_present", "intron_abundance_Ai",
                   "prolif_score", "log10_depth", "rin"]


def stream_mean_retention(path, min_samples):
    """Two-pass streaming computation of per-donor mean IRratio_corrected
    over introns with >=min_samples/100 non-null observations, without ever
    materializing the full long table or a dense donors x introns matrix."""
    pf = pq.ParquetFile(path)

    intron_counts = {}
    for batch in pf.iter_batches(columns=["intron_id", "IRratio_corrected"], batch_size=BATCH_SIZE):
        d = batch.to_pandas().dropna(subset=["IRratio_corrected"])
        vc = d["intron_id"].value_counts()
        for k, v in vc.items():
            intron_counts[k] = intron_counts.get(k, 0) + int(v)
    keep_introns = {k for k, v in intron_counts.items() if v >= min_samples}
    n_introns = len(keep_introns)

    sums, counts = {}, {}
    for batch in pf.iter_batches(columns=["sample_id", "intron_id", "IRratio_corrected"],
                                  batch_size=BATCH_SIZE):
        d = batch.to_pandas()
        d = d[d["intron_id"].isin(keep_introns)].dropna(subset=["IRratio_corrected"])
        if not len(d):
            continue
        g = d.groupby("sample_id")["IRratio_corrected"].agg(["sum", "count"])
        for sid, row in g.iterrows():
            sums[sid] = sums.get(sid, 0.0) + row["sum"]
            counts[sid] = counts.get(sid, 0) + int(row["count"])

    mean_retention = pd.Series({sid: sums[sid] / counts[sid] for sid in sums})
    return mean_retention, n_introns


def stream_activity_by_sample(path, factor_cols, n_donors_expected):
    """Batch-wise read of (sample_id + factor columns) with an early stop
    once every expected donor has at least one row (activity is constant
    per sample_id across all its intron rows)."""
    pf = pq.ParquetFile(path)
    seen = {}
    for batch in pf.iter_batches(columns=["sample_id"] + factor_cols, batch_size=BATCH_SIZE):
        d = batch.to_pandas()
        d = d[~d["sample_id"].isin(seen.keys())].drop_duplicates("sample_id")
        for _, row in d.iterrows():
            seen[row["sample_id"]] = row[factor_cols].values
        if len(seen) >= n_donors_expected:
            break
    activity_by_sample = pd.DataFrame.from_dict(seen, orient="index", columns=factor_cols)
    activity_by_sample.index.name = "sample_id"
    return activity_by_sample


def corr_rows(target_name, target_kind, x, covar_df):
    rows = []
    for cov in COVARIATES:
        y = covar_df[cov].values
        mask = ~(np.isnan(x) | np.isnan(y))
        if mask.sum() < 10:
            continue
        r, p = stats.pearsonr(x[mask], y[mask])
        rows.append({"target": target_name, "target_kind": target_kind, "covariate": cov,
                     "r": r, "p": p, "n": int(mask.sum())})
    return rows


def main():
    tissue = sys.argv[1]
    print(f"=== [{tissue}] step1 covariate correlations ===", flush=True)

    covar = pd.read_csv(f"{OUT}/covariates_extended_{tissue}.tsv", sep="\t").set_index("sample_id")
    n_donors_expected = len(covar)

    master_path = f"{SUBREGION}/{tissue}/master_table.parquet"
    schema_names = pq.ParquetFile(master_path).schema.names
    factor_cols = [c for c in schema_names if c not in NON_FACTOR_COLS]
    print(f"[{tissue}] factors={len(factor_cols)}", flush=True)

    mean_retention, n_introns = stream_mean_retention(master_path, MIN_SAMPLES_PER_INTRON)
    print(f"[{tissue}] introns with >={MIN_SAMPLES_PER_INTRON}/100 samples: {n_introns}, "
          f"mean retention computed for {len(mean_retention)} donors", flush=True)

    activity_by_sample = stream_activity_by_sample(master_path, factor_cols, n_donors_expected)
    print(f"[{tissue}] activity streamed for {len(activity_by_sample)} donors", flush=True)

    donors = covar.index
    activity_by_sample = activity_by_sample.reindex(donors)
    mean_retention = mean_retention.reindex(donors)
    covar_aligned = covar.reindex(donors)
    assert not activity_by_sample.isna().any().any(), "factor activity has NaN after donor alignment"
    assert not mean_retention.isna().any(), "mean retention has NaN after donor alignment"

    all_rows = []
    all_rows.extend(corr_rows("MEAN_RETENTION", "mean_retention", mean_retention.values, covar_aligned))
    for factor in factor_cols:
        all_rows.extend(corr_rows(factor, "activity", activity_by_sample[factor].values, covar_aligned))

    out_df = pd.DataFrame(all_rows)
    out_df.insert(0, "tissue", tissue)
    out_path = f"{OUT}/step1_covariate_corr_{tissue}.tsv"
    out_df.to_csv(out_path, sep="\t", index=False)
    print(f"[{tissue}] wrote {out_path} ({len(out_df)} rows)", flush=True)

    ret_rows = out_df[out_df["target_kind"] == "mean_retention"]
    print(f"[{tissue}] MEAN_RETENTION vs covariates:", flush=True)
    for _, row in ret_rows.iterrows():
        print(f"    {row['covariate']}: r={row['r']:.3f} p={row['p']:.2e}", flush=True)

    act_rows = out_df[out_df["target_kind"] == "activity"]
    for cov in COVARIATES:
        sub = act_rows[act_rows["covariate"] == cov]
        strongest = sub.reindex(sub["r"].abs().sort_values(ascending=False).index).head(5)
        print(f"[{tissue}] factors most associated with {cov}:", flush=True)
        for _, row in strongest.iterrows():
            print(f"    {row['target']}: r={row['r']:.3f} p={row['p']:.2e}", flush=True)
        ret_r = ret_rows[ret_rows["covariate"] == cov]["r"].iloc[0]
        n_strong_act = (sub["r"].abs() > 0.3).sum()
        if abs(ret_r) > 0.3 and n_strong_act > 0:
            print(f"[{tissue}] NOTE: mean retention (r={ret_r:.3f}) AND {n_strong_act} factors' "
                  f"activity are BOTH associated with {cov} -- candidate confound", flush=True)

    print(f"[{tissue}] DONE", flush=True)


if __name__ == "__main__":
    main()
