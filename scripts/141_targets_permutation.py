#!/usr/bin/env python3
"""Trans-regulon biology -- permutation-defined per-factor target sets,
replacing the fixed top-200-by-|r| definition in regulon_table.tsv.

SLURM CPU, LOCAL FILES ONLY, NO NETWORK. One tissue per invocation
(sys.argv[1]).

Uses the EXACT within-tissue pipeline of scripts/102_subregion_association.py
/ 111_subregion_association_3tissue.py / 129_trans_biology_corr.py: per-intron
demean of IRratio_corrected within the group, regress the (intron,sample)
residual on prolif_score + rin via one pooled OLS fit -> r1 (residualized
retention), then Pearson correlate r1 against each factor's per-sample
activity, across the same 100 donors and same intron sets as
tissue_correlated_introns.tsv / factor_group_association_5tissue.tsv.

The observed correlation is computed via a closed-form pairwise-complete
Pearson formula (matrix form of pandas' corrwith), validated to reproduce
pandas DataFrame.corrwith to float64 precision (max abs diff ~1e-15) on
real CORTEX data before this script was written. This vectorized form is
what makes 200-permutation x ~160-190-factor x 5-tissue null estimation
tractable (the equivalent pandas corrwith loop took ~10-40 min for a SINGLE
pass over one tissue's factors, per the original 129 job logs; the naive
per-factor-per-permutation version would take >100 hours).

For each permutation round, one random reordering of the 100 donors is
drawn and applied identically to ALL factors' activity vectors for that
round (i.e. the r1 matrix's donor axis is fixed; the factor-activity donor
labels are shuffled). This is a standard efficiency trick: it does not
bias any single factor's null (each factor's null still reflects breaking
that factor's real donor-activity pairing), it just amortizes the
permutation draw across factors within a round.

Writes (to a per-tissue staging dir, combined by 142_combine_permutation.py):
  results/trans_biology/tmp_permutation/targets_permutation_<TISSUE>.tsv
  results/trans_biology/tmp_permutation/targets_permutation_summary_<TISSUE>.tsv
  results/trans_biology/tmp_permutation/permutation_null_quantiles_<TISSUE>.tsv
  results/trans_biology/tmp_permutation/permutation_report_<TISSUE>.txt
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
SUBREGION = f"{ROOT}/results/subregion_rerun"
OUT = f"{ROOT}/results/trans_biology"
TMP = f"{OUT}/tmp_permutation"
os.makedirs(TMP, exist_ok=True)

MIN_SAMPLES_PER_INTRON = 50
STRONG_R = 0.3
N_PERM = 200
SEED_BASE = 20240000  # + tissue index, for a distinct but reproducible stream per tissue
GRID = np.round(np.arange(0.20, 0.901, 0.01), 2)
FDR_LEVELS = [0.01, 0.05, 0.10]
FULL_ROWS_CAP = 3_000_000  # per-tissue cap on File-1 rows for a given FDR level before falling back to summary-only

TISSUES = ["CORTEX", "BLOOD", "MUSCLE", "TESTIS", "LIVER"]

# verification-gate reference counts: introns with |r| > 0.3, from
# results/subregion_rerun/factor_group_association_5tissue.tsv (frac_strong * n_introns)
REFERENCE = {
    "CORTEX": [("NOVA1", 14003), ("SRRM4", 14337)],
    "TESTIS": [("MBNL1", 33530)],
    "MUSCLE": [("RBFOX2", 520)],
}

NON_FACTOR_COLS = ["intron_id", "IRratio_corrected", "retention_confidence", "sample_id", "group",
                   "length", "length_tier", "gc_content", "mappability_score", "host_biotype",
                   "minor_intron_U12", "polyA_site_present", "alt3ss_present", "intron_abundance_Ai",
                   "prolif_score", "log10_depth", "rin"]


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

    log(f"=== {tissue} ===")
    df = pd.read_parquet(f"{SUBREGION}/{tissue}/master_table.parquet")
    factor_cols = [c for c in df.columns if c not in NON_FACTOR_COLS]
    log(f"[{tissue}] rows={len(df)} introns={df['intron_id'].nunique()} "
        f"samples={df['sample_id'].nunique()} factors={len(factor_cols)}")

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
    activity_by_sample = df.drop_duplicates("sample_id").set_index("sample_id")[factor_cols]
    activity_by_sample = activity_by_sample.reindex(r1.index)
    assert not activity_by_sample.isna().any().any(), "unexpected NaN in factor activity"

    intron_order = r1.columns.tolist()
    R = r1.values
    M = (~np.isnan(R)).astype(np.float64)
    Rz = np.nan_to_num(R, nan=0.0)
    n_j = M.sum(axis=0)
    sum_x = Rz.sum(axis=0)
    sum_x2 = (Rz ** 2).sum(axis=0)
    A = activity_by_sample.values

    # --- intron_id convention / join-fraction check vs regulon_table.tsv ---
    id_pattern_ok = pd.Series(intron_order).str.match(r"^[^:]+:i\d+:\d+-\d+$").mean()
    reg = pd.read_csv(f"{OUT}/regulon_table.tsv", sep="\t")
    reg_t = reg[reg["tissue"] == tissue]
    join_frac = reg_t["intron_id"].isin(set(intron_order)).mean() if len(reg_t) else float("nan")
    log(f"[{tissue}] intron_id GENE:iIDX:START-END pattern match fraction: {id_pattern_ok:.6f}")
    log(f"[{tissue}] regulon_table.tsv join fraction against this tissue's intron set: {join_frac:.6f}")
    if len(reg_t) and join_frac < 0.999:
        log(f"[{tissue}] ABORT: intron_id join fraction {join_frac:.6f} below 0.999 threshold")
        with open(f"{TMP}/permutation_report_{tissue}.txt", "w") as fh:
            fh.write("\n".join(report) + "\n")
        sys.exit(1)

    # --- observed correlation matrix (introns x factors) ---
    Robs = pairwise_pearson(Rz, M, n_j, sum_x, sum_x2, A)
    Robs_df = pd.DataFrame(Robs, index=intron_order, columns=factor_cols)

    # --- VERIFICATION GATE ---
    gate_ok = True
    for factor, expected in REFERENCE.get(tissue, []):
        if factor not in Robs_df.columns:
            log(f"[{tissue}] GATE FAIL: factor {factor} not present")
            gate_ok = False
            continue
        obs_count = int((Robs_df[factor].abs() > STRONG_R).sum())
        status = "OK" if obs_count == expected else "MISMATCH"
        log(f"[{tissue}] GATE {factor}: observed |r|>0.3 count = {obs_count}, "
            f"reference = {expected} -> {status}")
        if obs_count != expected:
            gate_ok = False

    if not gate_ok:
        log(f"[{tissue}] VERIFICATION GATE FAILED -- ABORTING before permutations")
        with open(f"{TMP}/permutation_report_{tissue}.txt", "w") as fh:
            fh.write("\n".join(report) + "\n")
        sys.exit(1)
    log(f"[{tissue}] VERIFICATION GATE PASSED")

    # --- observed counts at each grid threshold, per factor ---
    abs_obs = np.abs(Robs)  # introns x factors
    n_obs_grid = np.zeros((len(GRID), len(factor_cols)))
    for gi, t in enumerate(GRID):
        n_obs_grid[gi] = (abs_obs >= t).sum(axis=0)

    # --- permutations ---
    rng = np.random.default_rng(SEED_BASE + tissue_idx)
    n_null_grid_sum = np.zeros((len(GRID), len(factor_cols)))
    max_null_per_round = np.zeros((N_PERM, len(factor_cols)))

    for p in range(N_PERM):
        perm_order = rng.permutation(n_donors)
        A_perm = A[perm_order, :]
        Rnull = pairwise_pearson(Rz, M, n_j, sum_x, sum_x2, A_perm)
        abs_null = np.abs(Rnull)
        for gi, t in enumerate(GRID):
            n_null_grid_sum[gi] += (abs_null >= t).sum(axis=0)
        max_null_per_round[p] = np.nanmax(abs_null, axis=0)
        if (p + 1) % 50 == 0:
            log(f"[{tissue}] permutation {p + 1}/{N_PERM} done")

    n_null_grid_mean = n_null_grid_sum / N_PERM

    # --- threshold selection per factor per FDR level ---
    summary_rows = []
    full_rows = {lvl: [] for lvl in FDR_LEVELS}
    unstable_notes = []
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
            if n_null_exp < 2:
                unstable_notes.append((factor, tissue, level, chosen_t, n_null_exp))

            target_mask = Robs_df[factor].abs() >= chosen_t
            targets = Robs_df.loc[target_mask, factor]
            full_rows[level].append(pd.DataFrame({
                "factor": factor, "tissue": tissue, "intron_id": targets.index,
                "r": targets.values, "fdr_level": level, "r_threshold": chosen_t,
            }))

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(f"{TMP}/targets_permutation_summary_{tissue}.tsv", sep="\t", index=False)
    log(f"[{tissue}] wrote summary: {len(summary_df)} rows "
        f"({len(factor_cols)} factors x {len(FDR_LEVELS)} levels)")
    for level in FDR_LEVELS:
        log(f"[{tissue}] FDR {level:.0%}: {zero_target_counts[level]}/{len(factor_cols)} "
            f"factors with 0 targets")

    # --- File 1: full per-target rows, with size cap fallback ---
    full_parts = []
    for level in FDR_LEVELS:
        level_df = pd.concat(full_rows[level], ignore_index=True) if full_rows[level] else pd.DataFrame(
            columns=["factor", "tissue", "intron_id", "r", "fdr_level", "r_threshold"])
        if len(level_df) > FULL_ROWS_CAP:
            log(f"[{tissue}] FDR {level:.0%} level has {len(level_df)} rows > cap "
                f"{FULL_ROWS_CAP} -- OMITTING full rows from File 1 for this level "
                f"(summary-only; see targets_permutation_summary_{tissue}.tsv)")
            continue
        log(f"[{tissue}] FDR {level:.0%} level: {len(level_df)} full target rows")
        full_parts.append(level_df)

    if full_parts:
        full_df = pd.concat(full_parts, ignore_index=True)
    else:
        full_df = pd.DataFrame(columns=["factor", "tissue", "intron_id", "r", "fdr_level", "r_threshold"])
    full_df.to_csv(f"{TMP}/targets_permutation_{tissue}.tsv", sep="\t", index=False)
    log(f"[{tissue}] wrote targets file: {len(full_df)} rows")

    # --- File 3: null quantiles ---
    q_rows = []
    for fi, factor in enumerate(factor_cols):
        col = max_null_per_round[:, fi]
        q_rows.append({
            "factor": factor, "tissue": tissue,
            "q95": float(np.quantile(col, 0.95)),
            "q99": float(np.quantile(col, 0.99)),
            "q999": float(np.quantile(col, 0.999)),
            "max_null_r": float(col.max()),
        })
    q_df = pd.DataFrame(q_rows)
    q_df.to_csv(f"{TMP}/permutation_null_quantiles_{tissue}.tsv", sep="\t", index=False)
    log(f"[{tissue}] wrote null quantiles: {len(q_df)} rows")

    if unstable_notes:
        log(f"[{tissue}] {len(unstable_notes)} (factor, level) picks had N_null_expected < 2 "
            f"at the chosen threshold (unstable FDR estimate):")
        for factor, t_, level, thr, nnull in unstable_notes[:50]:
            log(f"    {factor}/{t_} level={level:.0%} r_threshold={thr:.2f} n_null_expected={nnull:.3f}")
        if len(unstable_notes) > 50:
            log(f"    ... and {len(unstable_notes) - 50} more")
    else:
        log(f"[{tissue}] no (factor, level) picks with N_null_expected < 2")

    with open(f"{TMP}/permutation_report_{tissue}.txt", "w") as fh:
        fh.write("\n".join(report) + "\n")
    log(f"[{tissue}] DONE")


if __name__ == "__main__":
    sys.exit(main())
