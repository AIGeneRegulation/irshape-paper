#!/usr/bin/env python3
"""Covariate adjustment -- STEP 3: residualize BOTH the retention matrix and
the factor-activity matrix on the full covariate set, then rerun the
IDENTICAL 1%/5%/10%-FDR permutation target-definition procedure of
scripts/141_targets_permutation.py (real factors) / scripts/148 (null
regulons). SLURM CPU, LOCAL FILES ONLY, NO NETWORK.
argv[1] = tissue, argv[2] = kind ("real" or "null").

FULL_COVARS (z-scored before regression) = the existing prolif_score + rin
(already regressed by 141/148) PLUS what's new here: ischemic_time,
log10_depth, age_mid, sex, this tissue's composition proxy columns from
scripts/151 (absent for TESTIS -- see that script's docstring), and 5
expression PCs (also scripts/151).

Retention side: identical per-intron-demean-then-pooled-OLS design as 141/
148 (one global regression of the long (intron,donor) residual on the
covariates), just with the larger covariate set -- so any change in the
result traces to the covariate set, not a re-derived procedure.
Activity side: NEW step (141/148 never residualized activity) -- each
factor's (or null regulon's) donor activity vector is itself regressed on
the same covariate set and replaced by its residual, via one pooled
np.linalg.lstsq call across all factor columns at once (same design matrix
for every column).

Donor-shuffle permutation (N_PERM=200, same GRID/FDR_LEVELS as 141/148) is
then run on the RESIDUALIZED retention x RESIDUALIZED activity correlation
matrix.

Writes:
  kind=real: results/trans_biology/targets_permutation_summary_AFTER_<T>.tsv
  kind=null: results/trans_biology/null_regulons/null_targets_permutation_summary_AFTER_<T>.tsv
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
SUBREGION = f"{ROOT}/results/subregion_rerun"
OUT = f"{ROOT}/results/trans_biology"
NULLDIR = f"{OUT}/null_regulons"

MIN_SAMPLES_PER_INTRON = 50
N_PERM = 200
GRID = np.round(np.arange(0.20, 0.901, 0.01), 2)
FDR_LEVELS = [0.01, 0.05, 0.10]
TISSUES = ["CORTEX", "BLOOD", "MUSCLE", "TESTIS", "LIVER"]
SEED_BASE = {"real": 20270000, "null": 20280000}

BASE_COVARS = ["prolif_score", "rin", "ischemic_time", "log10_depth", "age_mid", "sex"]
PC_COVARS = [f"pc{k}" for k in range(1, 6)]

NON_FACTOR_COLS = ["intron_id", "IRratio_corrected", "retention_confidence", "sample_id", "group",
                   "length", "length_tier", "gc_content", "mappability_score", "host_biotype",
                   "minor_intron_U12", "polyA_site_present", "alt3ss_present", "intron_abundance_Ai",
                   "prolif_score", "log10_depth", "rin"]


def pairwise_pearson(Rz, M, n_j, sum_x, sum_x2, A):
    """Verbatim from scripts/141_targets_permutation.py."""
    sum_xy = Rz.T @ A
    sum_y = M.T @ A
    sum_y2 = M.T @ (A ** 2)
    num = n_j[:, None] * sum_xy - sum_x[:, None] * sum_y
    den = np.sqrt((n_j[:, None] * sum_x2[:, None] - sum_x[:, None] ** 2) *
                  (n_j[:, None] * sum_y2 - sum_y ** 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    return out


def load_full_covariates(tissue, log):
    covar = pd.read_csv(f"{OUT}/covariates_extended_{tissue}.tsv", sep="\t").set_index("sample_id")
    comp_pcs = pd.read_csv(f"{OUT}/composition_pcs_{tissue}.tsv", sep="\t").set_index("sample_id")
    comp_cols = [c for c in comp_pcs.columns if c.startswith("comp_")]
    full = covar.join(comp_pcs[comp_cols + PC_COVARS], how="inner")
    covar_cols = BASE_COVARS + comp_cols + PC_COVARS
    assert not full[covar_cols].isna().any().any(), (
        f"NaN in raw (pre-z-score) covariate values -- this means an actual missing donor-level "
        f"measurement, not the zero-variance/z-score degeneracy handled below: "
        f"{full[covar_cols].isna().sum()[lambda s: s > 0].to_dict()}")

    # z-scoring a zero-variance column (e.g. "sex" in TESTIS: 100/100 GTEx testis donors are
    # male, std=0) divides by zero and turns EVERY donor's value into 0/0 = NaN. This is not
    # missing data -- every donor's raw value is known and identical -- and there is nothing to
    # drop-donors or impute; a constant column carries zero regression information by
    # definition, so it is excluded from the z-scored covariate set for THIS TISSUE ONLY, with
    # the reason logged explicitly (not silently).
    stds = full[covar_cols].std()
    zero_var_cols = stds[stds == 0].index.tolist()
    if zero_var_cols:
        for c in zero_var_cols:
            val = full[c].iloc[0]
            log(f"[{tissue}] EXCLUDING zero-variance covariate '{c}' from residualization "
                f"(all {len(full)} donors have {c}={val}; z-score is 0/0=NaN, not a missing-data "
                f"issue -- there is no value to impute or donor to drop)")
        covar_cols = [c for c in covar_cols if c not in zero_var_cols]
    return full, covar_cols


def main():
    tissue = sys.argv[1]
    kind = sys.argv[2]
    assert kind in ("real", "null")
    tissue_idx = TISSUES.index(tissue)
    report = []

    def log(msg):
        print(msg, flush=True)
        report.append(msg)

    log(f"=== [{kind}] {tissue} covariate-adjusted rerun ===")

    full_covar, covar_cols = load_full_covariates(tissue, log)
    log(f"[{tissue}] covariate set ({len(covar_cols)}): {covar_cols}")

    # --- retention side: per-intron demean, then pooled regression on covar_cols ---
    df = pd.read_parquet(f"{SUBREGION}/{tissue}/master_table.parquet")
    pivot_ir = df.pivot_table(index="sample_id", columns="intron_id", values="IRratio_corrected")
    n_obs = pivot_ir.notna().sum(axis=0)
    keep_introns = n_obs[n_obs >= MIN_SAMPLES_PER_INTRON].index
    pivot_ir = pivot_ir[keep_introns]
    n_introns = len(keep_introns)
    log(f"[{tissue}] introns with >={MIN_SAMPLES_PER_INTRON}/100 samples: {n_introns}")

    donors = full_covar.index
    pivot_ir = pivot_ir.reindex(donors)
    covar_z = (full_covar[covar_cols] - full_covar[covar_cols].mean()) / full_covar[covar_cols].std()

    r0 = pivot_ir.subtract(pivot_ir.mean(axis=0), axis=1)
    long = r0.melt(ignore_index=False, var_name="intron_id", value_name="r0").dropna()
    long = long.join(covar_z)

    # NaN guard: long.join is a left join, so any donor present in the retention pivot but
    # absent from covar_z would silently inject NaN covariate rows here instead of raising.
    nan_counts = long[covar_cols].isna().sum()
    if nan_counts.any():
        bad_cols = nan_counts[nan_counts > 0]
        bad_donors = long.index[long[covar_cols].isna().any(axis=1)].unique().tolist()
        raise ValueError(
            f"[{tissue}] NaN in covariates after joining onto the retention long table -- "
            f"per-column NaN counts: {bad_cols.to_dict()}; affected donors "
            f"({len(bad_donors)}): {bad_donors[:10]}{'...' if len(bad_donors) > 10 else ''}. "
            f"ABORTING rather than fitting on NaN input.")

    from sklearn.linear_model import LinearRegression
    lr = LinearRegression().fit(long[covar_cols], long["r0"])
    long["r1"] = long["r0"] - lr.predict(long[covar_cols])
    r1 = long.reset_index().pivot(index="sample_id", columns="intron_id", values="r1")
    r1 = r1.reindex(donors)
    log(f"[{tissue}] retention residualized on full covariate set")

    n_donors = len(donors)

    # --- activity side: load, align, residualize on the same covariates ---
    if kind == "real":
        factor_cols = [c for c in df.columns if c not in NON_FACTOR_COLS]
        activity_by_sample = df.drop_duplicates("sample_id").set_index("sample_id")[factor_cols]
    else:
        act = pd.read_csv(f"{NULLDIR}/activity_matrix_null_{tissue}.tsv", sep="\t").set_index("factor").T
        act.index.name = "sample_id"
        factor_cols = act.columns.tolist()
        activity_by_sample = act
    activity_by_sample = activity_by_sample.reindex(donors)
    assert not activity_by_sample.isna().any().any(), f"NaN in {kind} activity after donor alignment"
    log(f"[{tissue}] {kind} factors/regulons: {len(factor_cols)}")

    X = np.column_stack([np.ones(n_donors), covar_z.values])  # intercept + covariates
    A = activity_by_sample.values
    if np.isnan(X).any():
        bad_cols = [covar_cols[i] for i in np.where(np.isnan(X).any(axis=0)[1:])[0]]
        raise ValueError(f"[{tissue}] NaN in z-scored covariate design matrix for {kind} activity "
                          f"residualization -- columns: {bad_cols}. ABORTING rather than fitting on "
                          f"NaN input.")
    coefs, _, _, _ = np.linalg.lstsq(X, A, rcond=None)
    A_resid = A - X @ coefs
    log(f"[{tissue}] {kind} activity residualized on full covariate set (pooled lstsq, "
        f"{X.shape[1] - 1} covariates + intercept)")

    intron_order = r1.columns.tolist()
    R = r1.values
    M = (~np.isnan(R)).astype(np.float64)
    Rz = np.nan_to_num(R, nan=0.0)
    n_j = M.sum(axis=0)
    sum_x = Rz.sum(axis=0)
    sum_x2 = (Rz ** 2).sum(axis=0)

    Robs = pairwise_pearson(Rz, M, n_j, sum_x, sum_x2, A_resid)
    abs_obs = np.abs(Robs)
    n_obs_grid = np.zeros((len(GRID), len(factor_cols)))
    for gi, t in enumerate(GRID):
        n_obs_grid[gi] = (abs_obs >= t).sum(axis=0)

    rng = np.random.default_rng(SEED_BASE[kind] + tissue_idx)
    n_null_grid_sum = np.zeros((len(GRID), len(factor_cols)))
    for p in range(N_PERM):
        perm_order = rng.permutation(n_donors)
        A_perm = A_resid[perm_order, :]
        Rnull = pairwise_pearson(Rz, M, n_j, sum_x, sum_x2, A_perm)
        abs_null = np.abs(Rnull)
        for gi, t in enumerate(GRID):
            n_null_grid_sum[gi] += (abs_null >= t).sum(axis=0)
        if (p + 1) % 50 == 0:
            log(f"[{tissue}] permutation {p + 1}/{N_PERM} done")
    n_null_grid_mean = n_null_grid_sum / N_PERM

    summary_rows = []
    zero_target_counts = {lvl: 0 for lvl in FDR_LEVELS}
    for fi, factor in enumerate(factor_cols):
        n_obs_f = n_obs_grid[:, fi]
        n_null_f = n_null_grid_mean[:, fi]
        with np.errstate(invalid="ignore", divide="ignore"):
            fdr_f = np.where(n_obs_f > 0, n_null_f / np.maximum(n_obs_f, 1e-12), np.nan)
        for level in FDR_LEVELS:
            chosen_t, chosen_gi = None, None
            for gi, t in enumerate(GRID):
                if n_obs_f[gi] == 0:
                    continue
                if fdr_f[gi] <= level:
                    chosen_t, chosen_gi = t, gi
                    break
            if chosen_t is None:
                zero_target_counts[level] += 1
                summary_rows.append({"factor": factor, "tissue": tissue, "fdr_level": level,
                                      "r_threshold": np.nan, "n_targets": 0, "n_null_expected": np.nan,
                                      "n_introns_tested": n_introns, "n_donors": n_donors})
                continue
            summary_rows.append({"factor": factor, "tissue": tissue, "fdr_level": level,
                                  "r_threshold": chosen_t, "n_targets": int(n_obs_f[chosen_gi]),
                                  "n_null_expected": float(n_null_f[chosen_gi]),
                                  "n_introns_tested": n_introns, "n_donors": n_donors})

    summary_df = pd.DataFrame(summary_rows)
    if kind == "real":
        out_path = f"{OUT}/targets_permutation_summary_AFTER_{tissue}.tsv"
    else:
        out_path = f"{NULLDIR}/null_targets_permutation_summary_AFTER_{tissue}.tsv"
    summary_df.to_csv(out_path, sep="\t", index=False)
    log(f"[{tissue}] wrote {out_path} ({len(summary_df)} rows)")
    for level in FDR_LEVELS:
        log(f"[{tissue}] AFTER FDR {level:.0%}: {zero_target_counts[level]}/{len(factor_cols)} "
            f"{kind} with 0 targets")

    report_path = (f"{OUT}/residualize_report_{kind}_{tissue}.txt")
    with open(report_path, "w") as fh:
        fh.write("\n".join(report) + "\n")
    log(f"[{tissue}] DONE")


if __name__ == "__main__":
    main()
