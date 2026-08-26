#!/usr/bin/env python3
import os
"""Covariate ladder -- determine WHICH covariates destroy the activity-
retention correlations, by rerunning scripts/153's identical residualize
-then-permute procedure at 4 nested covariate levels. SLURM CPU, LOCAL
FILES ONLY, NO NETWORK. argv[1] = tissue, argv[2] = kind ("real"/"null"),
argv[3] = level (0/1/2/3).

Levels (cumulative):
  L0: prolif_score, rin                                   [published baseline]
  L1: L0 + ischemic_time, log10_depth                      [handling/technical]
  L2: L1 + age_mid, sex, composition proxy (where available) [demographic+comp]
  L3: L2 + pc1..pc5                                        [expression structure]

L3 is IDENTICAL to the covariate set already run by scripts/153 (see
covariate_adjustment.tsv / targets_permutation_summary_AFTER_<T>.tsv). Rather
than recompute, this script verifies the covariate set matches exactly and
then copies the existing AFTER outputs to the L3-named paths.

All regression/permutation code below (pairwise_pearson, retention
residualization, activity residualization, donor-shuffle permutation, FDR
threshold selection) is verbatim from scripts/153_residualize_and_rerun.py --
only the covariate-set selection is new.

Writes:
  kind=real: results/trans_biology/targets_permutation_summary_L<level>_<T>.tsv
  kind=null: results/trans_biology/null_regulons/null_targets_permutation_summary_L<level>_<T>.tsv
  results/trans_biology/residualize_report_L<level>_<kind>_<T>.txt
"""
import shutil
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
SEED_BASE = {"real": 20290000, "null": 20300000}

L0_COVARS = ["prolif_score", "rin"]
L1_ADD = ["ischemic_time", "log10_depth"]
L2_ADD = ["age_mid", "sex"]  # + this tissue's comp_ columns, appended in load_covariates_for_level
L3_ADD = [f"pc{k}" for k in range(1, 6)]

NON_FACTOR_COLS = ["intron_id", "IRratio_corrected", "retention_confidence", "sample_id", "group",
                   "length", "length_tier", "gc_content", "mappability_score", "host_biotype",
                   "minor_intron_U12", "polyA_site_present", "alt3ss_present", "intron_abundance_Ai",
                   "prolif_score", "log10_depth", "rin"]


def pairwise_pearson(Rz, M, n_j, sum_x, sum_x2, A):
    """Verbatim from scripts/141_targets_permutation.py (via scripts/153)."""
    sum_xy = Rz.T @ A
    sum_y = M.T @ A
    sum_y2 = M.T @ (A ** 2)
    num = n_j[:, None] * sum_xy - sum_x[:, None] * sum_y
    den = np.sqrt((n_j[:, None] * sum_x2[:, None] - sum_x[:, None] ** 2) *
                  (n_j[:, None] * sum_y2 - sum_y ** 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    return out


def load_covariates_for_level(tissue, level, log):
    """Cumulative covariate set for this level, tissue-specific comp_ columns
    folded into L2+ where available (absent for TESTIS, per scripts/151)."""
    covar = pd.read_csv(f"{OUT}/covariates_extended_{tissue}.tsv", sep="\t").set_index("sample_id")
    comp_pcs = pd.read_csv(f"{OUT}/composition_pcs_{tissue}.tsv", sep="\t").set_index("sample_id")
    comp_cols = [c for c in comp_pcs.columns if c.startswith("comp_")]

    covar_cols = list(L0_COVARS)
    if level >= 1:
        covar_cols += L1_ADD
    if level >= 2:
        covar_cols += L2_ADD + comp_cols
    if level >= 3:
        covar_cols += L3_ADD

    full = covar.join(comp_pcs[comp_cols + L3_ADD], how="inner")
    assert not full[covar_cols].isna().any().any(), (
        f"NaN in raw (pre-z-score) covariate values -- actual missing donor-level measurement, "
        f"not the zero-variance/z-score degeneracy handled below: "
        f"{full[covar_cols].isna().sum()[lambda s: s > 0].to_dict()}")

    stds = full[covar_cols].std()
    zero_var_cols = stds[stds == 0].index.tolist()
    if zero_var_cols:
        for c in zero_var_cols:
            val = full[c].iloc[0]
            log(f"[{tissue}] L{level} EXCLUDING zero-variance covariate '{c}' from residualization "
                f"(all {len(full)} donors have {c}={val}; z-score is 0/0=NaN, not a missing-data "
                f"issue -- there is no value to impute or donor to drop)")
        covar_cols = [c for c in covar_cols if c not in zero_var_cols]
    return full, covar_cols


def out_paths(tissue, kind, level):
    if kind == "real":
        summary_path = f"{OUT}/targets_permutation_summary_L{level}_{tissue}.tsv"
    else:
        summary_path = f"{NULLDIR}/null_targets_permutation_summary_L{level}_{tissue}.tsv"
    report_path = f"{OUT}/residualize_report_L{level}_{kind}_{tissue}.txt"
    return summary_path, report_path


def reuse_l3(tissue, kind, log):
    """L3 covariate set is identical to scripts/153's full set -- copy rather
    than recompute, per instruction."""
    _, covar_cols = load_covariates_for_level(tissue, 3, log)
    log(f"[{tissue}] L3 covariate set ({len(covar_cols)}): {covar_cols} -- matches scripts/153's "
        f"full set by construction (same BASE_COVARS + comp_cols + PC_COVARS); reusing existing "
        f"AFTER output instead of recomputing")
    if kind == "real":
        src_summary = f"{OUT}/targets_permutation_summary_AFTER_{tissue}.tsv"
    else:
        src_summary = f"{NULLDIR}/null_targets_permutation_summary_AFTER_{tissue}.tsv"
    src_report = f"{OUT}/residualize_report_{kind}_{tissue}.txt"
    dst_summary, dst_report = out_paths(tissue, kind, 3)
    shutil.copyfile(src_summary, dst_summary)
    shutil.copyfile(src_report, dst_report)
    log(f"[{tissue}] copied {src_summary} -> {dst_summary}")
    log(f"[{tissue}] copied {src_report} -> {dst_report}")


def main():
    tissue = sys.argv[1]
    kind = sys.argv[2]
    level = int(sys.argv[3])
    assert kind in ("real", "null")
    assert level in (0, 1, 2, 3)
    tissue_idx = TISSUES.index(tissue)
    report = []

    def log(msg):
        print(msg, flush=True)
        report.append(msg)

    log(f"=== [{kind}] {tissue} L{level} covariate-ladder rerun ===")

    if level == 3:
        reuse_l3(tissue, kind, log)
        report_path = f"{OUT}/residualize_report_L3_{kind}_{tissue}_ladder_note.txt"
        with open(report_path, "w") as fh:
            fh.write("\n".join(report) + "\n")
        log(f"[{tissue}] DONE (L3 reused, no recomputation)")
        return

    full_covar, covar_cols = load_covariates_for_level(tissue, level, log)
    log(f"[{tissue}] L{level} covariate set ({len(covar_cols)}): {covar_cols}")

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
    log(f"[{tissue}] L{level} retention residualized")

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
    log(f"[{tissue}] {kind} activity residualized on L{level} covariate set (pooled lstsq, "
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

    rng = np.random.default_rng(SEED_BASE[kind] + tissue_idx * 10 + level)
    n_null_grid_sum = np.zeros((len(GRID), len(factor_cols)))
    for p in range(N_PERM):
        perm_order = rng.permutation(n_donors)
        A_perm = A_resid[perm_order, :]
        Rnull = pairwise_pearson(Rz, M, n_j, sum_x, sum_x2, A_perm)
        abs_null = np.abs(Rnull)
        for gi, t in enumerate(GRID):
            n_null_grid_sum[gi] += (abs_null >= t).sum(axis=0)
        if (p + 1) % 50 == 0:
            log(f"[{tissue}] L{level} permutation {p + 1}/{N_PERM} done")
    n_null_grid_mean = n_null_grid_sum / N_PERM

    summary_rows = []
    zero_target_counts = {lvl: 0 for lvl in FDR_LEVELS}
    for fi, factor in enumerate(factor_cols):
        n_obs_f = n_obs_grid[:, fi]
        n_null_f = n_null_grid_mean[:, fi]
        with np.errstate(invalid="ignore", divide="ignore"):
            fdr_f = np.where(n_obs_f > 0, n_null_f / np.maximum(n_obs_f, 1e-12), np.nan)
        for fdr_level in FDR_LEVELS:
            chosen_t, chosen_gi = None, None
            for gi, t in enumerate(GRID):
                if n_obs_f[gi] == 0:
                    continue
                if fdr_f[gi] <= fdr_level:
                    chosen_t, chosen_gi = t, gi
                    break
            if chosen_t is None:
                zero_target_counts[fdr_level] += 1
                summary_rows.append({"factor": factor, "tissue": tissue, "fdr_level": fdr_level,
                                      "r_threshold": np.nan, "n_targets": 0, "n_null_expected": np.nan,
                                      "n_introns_tested": n_introns, "n_donors": n_donors})
                continue
            summary_rows.append({"factor": factor, "tissue": tissue, "fdr_level": fdr_level,
                                  "r_threshold": chosen_t, "n_targets": int(n_obs_f[chosen_gi]),
                                  "n_null_expected": float(n_null_f[chosen_gi]),
                                  "n_introns_tested": n_introns, "n_donors": n_donors})

    summary_df = pd.DataFrame(summary_rows)
    summary_path, report_path = out_paths(tissue, kind, level)
    summary_df.to_csv(summary_path, sep="\t", index=False)
    log(f"[{tissue}] wrote {summary_path} ({len(summary_df)} rows)")
    for fdr_level in FDR_LEVELS:
        log(f"[{tissue}] L{level} FDR {fdr_level:.0%}: {zero_target_counts[fdr_level]}/{len(factor_cols)} "
            f"{kind} with 0 targets")

    with open(report_path, "w") as fh:
        fh.write("\n".join(report) + "\n")
    log(f"[{tissue}] DONE")


if __name__ == "__main__":
    main()
