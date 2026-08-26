#!/usr/bin/env python3
"""Null-regulon control -- PART 3: run the IDENTICAL correlation +
donor-permutation FDR pipeline of scripts/141_targets_permutation.py, but
on the 200 null regulons' VIPER activity (scripts/146 + scripts/147)
instead of the real factors' activity. SLURM CPU, LOCAL FILES ONLY, NO
NETWORK. argv[1] = tissue.

Everything on the IR (retention) side -- per-intron demean of
IRratio_corrected, regress residual on prolif_score + rin, the vectorized
pairwise-complete Pearson formula, the GRID / N_PERM=200 / FDR_LEVELS
threshold-selection procedure -- is copied verbatim from
scripts/141_targets_permutation.py (same file, same function bodies) so
that any difference between the real and null results traces ONLY to the
factor-activity input, not to a re-derived procedure. The only
substantive differences from 141:
  - factor activity comes from results/trans_biology/null_regulons/
    activity_matrix_null_<TISSUE>.tsv (200 null regulons) instead of
    master_table.parquet's own factor columns (real VIPER activity).
  - the real-factor verification gate (141's REFERENCE dict) does not
    apply here (there are no real factors in this input) and is replaced
    by a generic donor-alignment / NaN sanity check.
  - only the summary file (one row per null regulon x FDR level) is
    written; the full per-target-intron rows and null-quantile files
    that 141 also writes are not needed for the null-vs-real comparison
    and are skipped to save time/disk (200 null regulons x ~5 tissues
    would otherwise repeat 141's largest output at null-control scale).

Writes:
  results/trans_biology/null_regulons/null_targets_permutation_summary_<TISSUE>.tsv
  results/trans_biology/null_regulons/null_permutation_report_<TISSUE>.txt
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
SUBREGION = f"{ROOT}/results/subregion_rerun"
OUT_TB = f"{ROOT}/results/trans_biology"
NULLDIR = f"{OUT_TB}/null_regulons"

MIN_SAMPLES_PER_INTRON = 50
N_PERM = 200
SEED_BASE = 20260000  # distinct stream from 141's SEED_BASE=20240000, offset per tissue below
GRID = np.round(np.arange(0.20, 0.901, 0.01), 2)
FDR_LEVELS = [0.01, 0.05, 0.10]

TISSUES = ["CORTEX", "BLOOD", "MUSCLE", "TESTIS", "LIVER"]

NON_FACTOR_COLS = ["intron_id", "IRratio_corrected", "retention_confidence", "sample_id", "group",
                   "length", "length_tier", "gc_content", "mappability_score", "host_biotype",
                   "minor_intron_U12", "polyA_site_present", "alt3ss_present", "intron_abundance_Ai",
                   "prolif_score", "log10_depth", "rin"]


# --- verbatim from scripts/141_targets_permutation.py ---
def pairwise_pearson(Rz, M, n_j, sum_x, sum_x2, A):
    """Vectorized pairwise-complete Pearson r of columns of R (introns) vs
    columns of A (factors), over a shared donor axis. R has NaNs replaced
    by 0 in Rz, with M the (0/1) validity mask; n_j/sum_x/sum_x2 are the
    per-intron sample counts / sums / sums-of-squares of the (masked) R
    columns, precomputed once since they don't depend on A.
    Reproduces pandas DataFrame.corrwith(..., method='pearson') exactly
    (validated on real data to ~1e-15) because activity (A) has no NaNs,
    so pairwise-complete reduces to R's own per-column mask.
    """
    sum_xy = Rz.T @ A
    sum_y = M.T @ A
    sum_y2 = M.T @ (A ** 2)
    num = n_j[:, None] * sum_xy - sum_x[:, None] * sum_y
    den = np.sqrt((n_j[:, None] * sum_x2[:, None] - sum_x[:, None] ** 2) *
                  (n_j[:, None] * sum_y2 - sum_y ** 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    return out


def main():
    tissue = sys.argv[1]
    tissue_idx = TISSUES.index(tissue)
    report = []

    def log(msg):
        print(msg, flush=True)
        report.append(msg)

    log(f"=== [null] {tissue} ===")

    # --- IR side: identical to 141's residualization block ---
    df = pd.read_parquet(f"{SUBREGION}/{tissue}/master_table.parquet")
    log(f"[{tissue}] rows={len(df)} introns={df['intron_id'].nunique()} "
        f"samples={df['sample_id'].nunique()}")

    pivot_ir = df.pivot_table(index="sample_id", columns="intron_id", values="IRratio_corrected")
    n_obs = pivot_ir.notna().sum(axis=0)
    keep_introns = n_obs[n_obs >= MIN_SAMPLES_PER_INTRON].index
    pivot_ir = pivot_ir[keep_introns]
    n_introns = len(keep_introns)
    log(f"[{tissue}] introns with >={MIN_SAMPLES_PER_INTRON}/100 samples: {n_introns}")

    r0 = pivot_ir.subtract(pivot_ir.mean(axis=0), axis=1)
    covar = df.drop_duplicates("sample_id").set_index("sample_id")[["prolif_score", "rin"]]
    covar = covar.reindex(r0.index)
    long = r0.melt(ignore_index=False, var_name="intron_id", value_name="r0").dropna()
    long = long.join(covar)
    lr = LinearRegression().fit(long[["prolif_score", "rin"]], long["r0"])
    long["r1"] = long["r0"] - lr.predict(long[["prolif_score", "rin"]])
    r1 = long.reset_index().pivot(index="sample_id", columns="intron_id", values="r1")
    log(f"[{tissue}] residualized (intron-demean + prolif/rin regressed out)")

    n_donors = len(r1.index)

    # --- factor side: null activity instead of master_table's real factor_cols ---
    act_path = f"{NULLDIR}/activity_matrix_null_{tissue}.tsv"
    act = pd.read_csv(act_path, sep="\t").set_index("factor").T
    act.index.name = "sample_id"
    factor_cols = act.columns.tolist()
    log(f"[{tissue}] null regulons scored by VIPER: {len(factor_cols)}")

    activity_by_sample = act.reindex(r1.index)
    n_missing_donors = activity_by_sample.isna().any(axis=1).sum()
    if n_missing_donors:
        log(f"[{tissue}] ABORT: {n_missing_donors}/{n_donors} donors missing from null activity matrix "
            f"(sample_id misalignment between master_table.parquet and activity_matrix_null)")
        with open(f"{NULLDIR}/null_permutation_report_{tissue}.txt", "w") as fh:
            fh.write("\n".join(report) + "\n")
        sys.exit(1)
    log(f"[{tissue}] null activity aligned to all {n_donors} donors, no NaNs -- sanity check passed")

    intron_order = r1.columns.tolist()
    R = r1.values
    M = (~np.isnan(R)).astype(np.float64)
    Rz = np.nan_to_num(R, nan=0.0)
    n_j = M.sum(axis=0)
    sum_x = Rz.sum(axis=0)
    sum_x2 = (Rz ** 2).sum(axis=0)
    A = activity_by_sample.values

    # --- observed correlation matrix (introns x null regulons) ---
    Robs = pairwise_pearson(Rz, M, n_j, sum_x, sum_x2, A)
    Robs_df = pd.DataFrame(Robs, index=intron_order, columns=factor_cols)

    # --- observed counts at each grid threshold, per null regulon ---
    abs_obs = np.abs(Robs)
    n_obs_grid = np.zeros((len(GRID), len(factor_cols)))
    for gi, t in enumerate(GRID):
        n_obs_grid[gi] = (abs_obs >= t).sum(axis=0)

    # --- permutations (donor-shuffle, identical procedure to 141) ---
    rng = np.random.default_rng(SEED_BASE + tissue_idx)
    n_null_grid_sum = np.zeros((len(GRID), len(factor_cols)))

    for p in range(N_PERM):
        perm_order = rng.permutation(n_donors)
        A_perm = A[perm_order, :]
        Rnull = pairwise_pearson(Rz, M, n_j, sum_x, sum_x2, A_perm)
        abs_null = np.abs(Rnull)
        for gi, t in enumerate(GRID):
            n_null_grid_sum[gi] += (abs_null >= t).sum(axis=0)
        if (p + 1) % 50 == 0:
            log(f"[{tissue}] permutation {p + 1}/{N_PERM} done")

    n_null_grid_mean = n_null_grid_sum / N_PERM

    # --- threshold selection per null regulon per FDR level ---
    summary_rows = []
    zero_target_counts = {lvl: 0 for lvl in FDR_LEVELS}

    for fi, factor in enumerate(factor_cols):
        n_obs_f = n_obs_grid[:, fi]
        n_null_f = n_null_grid_mean[:, fi]
        with np.errstate(invalid="ignore", divide="ignore"):
            fdr_f = np.where(n_obs_f > 0, n_null_f / np.maximum(n_obs_f, 1e-12), np.nan)

        for level in FDR_LEVELS:
            chosen_t = None
            chosen_gi = None
            for gi, t in enumerate(GRID):
                if n_obs_f[gi] == 0:
                    continue
                if fdr_f[gi] <= level:
                    chosen_t = t
                    chosen_gi = gi
                    break
            if chosen_t is None:
                zero_target_counts[level] += 1
                summary_rows.append({
                    "factor": factor, "tissue": tissue, "fdr_level": level,
                    "r_threshold": np.nan, "n_targets": 0,
                    "n_null_expected": np.nan, "n_introns_tested": n_introns,
                    "n_donors": n_donors,
                })
                continue

            n_targets = int(n_obs_f[chosen_gi])
            n_null_exp = float(n_null_f[chosen_gi])
            summary_rows.append({
                "factor": factor, "tissue": tissue, "fdr_level": level,
                "r_threshold": chosen_t, "n_targets": n_targets,
                "n_null_expected": n_null_exp, "n_introns_tested": n_introns,
                "n_donors": n_donors,
            })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(f"{NULLDIR}/null_targets_permutation_summary_{tissue}.tsv", sep="\t", index=False)
    log(f"[{tissue}] wrote summary: {len(summary_df)} rows "
        f"({len(factor_cols)} null regulons x {len(FDR_LEVELS)} levels)")
    for level in FDR_LEVELS:
        log(f"[{tissue}] FDR {level:.0%}: {zero_target_counts[level]}/{len(factor_cols)} "
            f"null regulons with 0 targets")

    with open(f"{NULLDIR}/null_permutation_report_{tissue}.txt", "w") as fh:
        fh.write("\n".join(report) + "\n")
    log(f"[{tissue}] DONE")


if __name__ == "__main__":
    sys.exit(main())
