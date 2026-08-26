"""Shared helpers for the split-half / cross-tissue target-overlap analysis
(scripts 143/144/145). Kept in one module so the within-tissue
reproducibility-ceiling comparison and the cross-tissue specificity
recomputation are literally the same overlap code, not two implementations
that might silently disagree.

The per-group correlation pipeline (build_group_arrays / pairwise_pearson)
reproduces the EXACT method of scripts/102_subregion_association.py,
111_subregion_association_3tissue.py, 129_trans_biology_corr.py and
141_targets_permutation.py: per-intron demean of IRratio_corrected within
the group, regress the (intron, sample) residual on prolif_score + rin via
one pooled OLS fit, Pearson-correlate the residual against each factor's
per-sample activity. The permutation-FDR threshold selection
(fdr_target_sets) reproduces scripts/136_factor_subset_permtest.py /
141_targets_permutation.py's grid-search procedure exactly.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

NON_FACTOR_COLS = ["intron_id", "IRratio_corrected", "retention_confidence", "sample_id", "group",
                   "length", "length_tier", "gc_content", "mappability_score", "host_biotype",
                   "minor_intron_U12", "polyA_site_present", "alt3ss_present", "intron_abundance_Ai",
                   "prolif_score", "log10_depth", "rin"]

GRID = np.round(np.arange(0.20, 0.901, 0.01), 2)


def pairwise_pearson(Rz, M, n_j, sum_x, sum_x2, A):
    """Vectorized pairwise-complete Pearson r of columns of R (introns) vs
    columns of A (factors), over a shared donor axis. Verbatim from
    scripts/141_targets_permutation.py (validated there to reproduce
    pandas DataFrame.corrwith to ~1e-15).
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


def build_group_arrays(df_group, keep_intron_ids, min_frac=0.5):
    """Run the 102/111/129/141 pipeline for one donor group (a tissue, or
    one half of a tissue's donors), restricted up front to
    `keep_intron_ids` (the tissue's full measurable_introns_<TISSUE>.tsv /
    tissue_correlated_introns.tsv set). `min_frac` is the same
    testability fraction as MIN_SAMPLES_PER_INTRON=50/100=0.5 in
    102/111/129/141, applied to THIS group's own donor count (so a 50-donor
    half uses a 25-donor floor, preserving the original 50% stringency).

    Returns a dict with the observed correlation matrix (Robs_df, index
    intron_id x columns factor) plus everything pairwise_pearson needs to
    run further permutations on this same group.
    """
    df = df_group[df_group["intron_id"].isin(keep_intron_ids)]
    factor_cols = [c for c in df.columns if c not in NON_FACTOR_COLS]

    pivot_ir = df.pivot_table(index="sample_id", columns="intron_id", values="IRratio_corrected")
    n_donors_group = pivot_ir.shape[0]
    min_n = max(2, int(round(min_frac * n_donors_group)))
    n_obs = pivot_ir.notna().sum(axis=0)
    testable = n_obs[n_obs >= min_n].index
    pivot_ir = pivot_ir[testable]

    r0 = pivot_ir.subtract(pivot_ir.mean(axis=0), axis=1)
    covar = df.drop_duplicates("sample_id").set_index("sample_id")[["prolif_score", "rin"]]
    covar = covar.reindex(r0.index)
    long = r0.melt(ignore_index=False, var_name="intron_id", value_name="r0").dropna()
    long = long.join(covar)
    lr = LinearRegression().fit(long[["prolif_score", "rin"]], long["r0"])
    long["r1"] = long["r0"] - lr.predict(long[["prolif_score", "rin"]])
    r1 = long.reset_index().pivot(index="sample_id", columns="intron_id", values="r1")

    activity = df.drop_duplicates("sample_id").set_index("sample_id")[factor_cols]
    activity = activity.reindex(r1.index)
    assert not activity.isna().any().any(), "unexpected NaN in factor activity"

    intron_order = r1.columns.tolist()
    R = r1.values
    M = (~np.isnan(R)).astype(np.float64)
    Rz = np.nan_to_num(R, nan=0.0)
    n_j = M.sum(axis=0)
    sum_x = Rz.sum(axis=0)
    sum_x2 = (Rz ** 2).sum(axis=0)
    A = activity.values

    Robs = pairwise_pearson(Rz, M, n_j, sum_x, sum_x2, A)
    Robs_df = pd.DataFrame(Robs, index=intron_order, columns=factor_cols)

    return {
        "intron_order": intron_order, "factor_cols": factor_cols, "Robs_df": Robs_df,
        "Rz": Rz, "M": M, "n_j": n_j, "sum_x": sum_x, "sum_x2": sum_x2, "A": A,
        "n_donors": len(r1.index), "testable_introns": set(intron_order),
    }


def fdr_target_sets(group, level=0.01, n_perm=200, seed=0, grid=GRID):
    """1% (or `level`) permutation-FDR target set per factor -- exact
    grid threshold-selection logic of scripts/136 and 141. Returns
    {factor: (set(intron_id), r_threshold_or_None, n_targets)}.
    """
    Robs_df = group["Robs_df"]
    factor_cols = group["factor_cols"]
    Rz, M, n_j, sum_x, sum_x2, A = (group["Rz"], group["M"], group["n_j"],
                                     group["sum_x"], group["sum_x2"], group["A"])
    n_donors = group["n_donors"]

    abs_obs = np.abs(Robs_df.values)
    n_obs_grid = np.zeros((len(grid), len(factor_cols)))
    for gi, t in enumerate(grid):
        n_obs_grid[gi] = (abs_obs >= t).sum(axis=0)

    rng = np.random.default_rng(seed)
    n_null_grid_sum = np.zeros((len(grid), len(factor_cols)))
    for _ in range(n_perm):
        perm_order = rng.permutation(n_donors)
        Rnull = pairwise_pearson(Rz, M, n_j, sum_x, sum_x2, A[perm_order, :])
        abs_null = np.abs(Rnull)
        for gi, t in enumerate(grid):
            n_null_grid_sum[gi] += (abs_null >= t).sum(axis=0)
    n_null_grid_mean = n_null_grid_sum / n_perm

    out = {}
    for fi, factor in enumerate(factor_cols):
        n_obs_f = n_obs_grid[:, fi]
        n_null_f = n_null_grid_mean[:, fi]
        with np.errstate(invalid="ignore", divide="ignore"):
            fdr_f = np.where(n_obs_f > 0, n_null_f / np.maximum(n_obs_f, 1e-12), np.nan)
        chosen_t = None
        for gi, t in enumerate(grid):
            if n_obs_f[gi] == 0:
                continue
            if fdr_f[gi] <= level:
                chosen_t = t
                break
        if chosen_t is None:
            out[factor] = (set(), None, 0)
            continue
        mask = Robs_df[factor].abs() >= chosen_t
        targets = set(Robs_df.index[mask])
        out[factor] = (targets, float(chosen_t), len(targets))
    return out


def to_long(Robs_df):
    """Wide (intron_id index x factor columns) -> long (factor, intron_id, r)."""
    long = Robs_df.reset_index().melt(id_vars="index", var_name="factor", value_name="r")
    return long.rename(columns={"index": "intron_id"})


def top_n_sets(long_df, n=200, universe=None):
    """Top-n-by-|r| target set per factor from a long (factor, intron_id, r)
    frame, restricted to `universe` BEFORE ranking if given -- this is the
    'restricted to introns testable in both' step, applied identically for
    the within-tissue split-half comparison (scripts/143) and the
    cross-tissue recomputation (scripts/144). Mirrors the sort+groupby.head
    selection of scripts/131_trans_biology_regulons.py.
    """
    df = long_df.dropna(subset=["r"])
    if universe is not None:
        df = df[df["intron_id"].isin(universe)]
    df = df.assign(abs_r=df["r"].abs()).sort_values("abs_r", ascending=False)
    out = {}
    for factor, sub in df.groupby("factor", sort=False):
        out[factor] = set(sub["intron_id"].head(n))
    return out


def fdr_sets_from_long(long_df, universe=None):
    """{factor: set(intron_id)} from a long frame that already IS a
    permutation-FDR target table (e.g. targets_permutation_fdr01.tsv),
    restricted to `universe`.
    """
    df = long_df
    if universe is not None:
        df = df[df["intron_id"].isin(universe)]
    out = {}
    for factor, sub in df.groupby("factor"):
        out[factor] = set(sub["intron_id"])
    return out


def overlap_row(setA, setB, universe_size):
    """(n_overlap, pct_overlap, chance_count, fold_over_chance).
    pct_overlap = 100 * overlap / |A| (A is the 'reference' set -- half1 for
    split-half rows, tissue_a for cross-tissue rows; the reference is an
    arbitrary label so this is symmetric in distribution over many rows).
    chance_count = |A|*|B|/universe_size (hypergeometric expectation).
    """
    nA, nB = len(setA), len(setB)
    n_overlap = len(setA & setB)
    pct_overlap = 100.0 * n_overlap / nA if nA else float("nan")
    chance = (nA * nB / universe_size) if universe_size else 0.0
    fold = (n_overlap / chance) if chance > 0 else float("nan")
    return n_overlap, pct_overlap, chance, fold
