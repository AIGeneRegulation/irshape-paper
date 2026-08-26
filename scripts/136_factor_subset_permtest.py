#!/usr/bin/env python3
import os
"""Ad hoc READ-ONLY-INTENT diagnostic (not part of the numbered pipeline
proper) -- permutation null for the strong-subset (|r|>=0.3) count, for a
short list of "featured" factors, to test whether a subset-based statistic
would reorder factor rankings relative to mean_r. SLURM CPU, LOCAL FILES
ONLY, NO NETWORK.

Identical residualization to scripts/102_subregion_association.py /
111_subregion_association_3tissue.py / 129_trans_biology_corr.py
(per-intron demean IRratio_corrected within the group, regress the
(intron,sample) residual on proliferation_score + rin via one pooled OLS
fit -> r1). For each named factor: real per-intron Pearson r (r1 vs that
factor's activity) as at PART2a already available in factor_group_association_5tissue.tsv
(frac_strong column, threshold '>'); this script instead recomputes with
threshold '>=' for exact parity with the diagnostic ask, then builds an
empirical permutation null by shuffling the factor's activity across
donors N_PERM times and recomputing the per-intron correlation + strong
count each time.

Writes:
  results/subregion_rerun/factor_subset_permtest_<TISSUE>.tsv
    (factor, n_introns, obs_count, obs_frac, null_mean, null_std, excess, p_emp)
"""
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
SUBREGION = f"{ROOT}/results/subregion_rerun"
MIN_SAMPLES_PER_INTRON = 50
STRONG_R = 0.3
N_PERM = 100
SEED = 0

NAMED_FACTORS = {
    "CORTEX": ["NOVA1", "SRRM3", "SRRM4", "PTBP1", "FUS"],
    "TESTIS": ["RBFOX1", "MBNL1"],
    "MUSCLE": ["RBFOX2"],
}

NON_FACTOR_COLS = ["intron_id", "IRratio_corrected", "retention_confidence", "sample_id", "group",
                   "length", "length_tier", "gc_content", "mappability_score", "host_biotype",
                   "minor_intron_U12", "polyA_site_present", "alt3ss_present", "intron_abundance_Ai",
                   "prolif_score", "log10_depth", "rin"]


def main():
    tissue = sys.argv[1]
    named = NAMED_FACTORS[tissue]
    print(f"=== {tissue}: {named} ===", flush=True)

    df = pd.read_parquet(f"{SUBREGION}/{tissue}/master_table.parquet")
    pivot_ir = df.pivot_table(index="sample_id", columns="intron_id", values="IRratio_corrected")
    n_obs = pivot_ir.notna().sum(axis=0)
    keep_introns = n_obs[n_obs >= MIN_SAMPLES_PER_INTRON].index
    pivot_ir = pivot_ir[keep_introns]
    print(f"[{tissue}] introns >={MIN_SAMPLES_PER_INTRON}/100 samples: {len(keep_introns)}", flush=True)

    r0 = pivot_ir.subtract(pivot_ir.mean(axis=0), axis=1)
    covar = df.drop_duplicates("sample_id").set_index("sample_id")[["prolif_score", "rin"]]
    covar = covar.reindex(r0.index)
    long = r0.melt(ignore_index=False, var_name="intron_id", value_name="r0").dropna()
    long = long.join(covar)
    lr = LinearRegression().fit(long[["prolif_score", "rin"]], long["r0"])
    long["r1"] = long["r0"] - lr.predict(long[["prolif_score", "rin"]])
    r1 = long.reset_index().pivot(index="sample_id", columns="intron_id", values="r1")
    print(f"[{tissue}] residualized (intron-demean + prolif/rin regressed out)", flush=True)

    activity = df.drop_duplicates("sample_id").set_index("sample_id")[named]
    activity = activity.reindex(r1.index)

    rng = np.random.default_rng(SEED)
    rows = []
    for factor in named:
        obs_r = r1.corrwith(activity[factor], method="pearson").dropna()
        n_introns = len(obs_r)
        obs_count = int((obs_r.abs() >= STRONG_R).sum())
        obs_frac = obs_count / n_introns

        null_counts = np.empty(N_PERM, dtype=int)
        for p in range(N_PERM):
            a_perm = pd.Series(rng.permutation(activity[factor].values), index=activity.index)
            c = r1.corrwith(a_perm, method="pearson").dropna()
            null_counts[p] = int((c.abs() >= STRONG_R).sum())

        null_mean = null_counts.mean()
        null_std = null_counts.std()
        excess = obs_count - null_mean
        p_emp = (np.sum(null_counts >= obs_count) + 1) / (N_PERM + 1)
        rows.append((factor, n_introns, obs_count, obs_frac, null_mean, null_std, excess, p_emp))
        print(f"[{tissue}] {factor}: n_introns={n_introns} obs_count={obs_count} "
              f"obs_frac={obs_frac:.4f} null_mean={null_mean:.2f} null_std={null_std:.2f} "
              f"excess={excess:.2f} p_emp={p_emp:.4f}", flush=True)

    out = pd.DataFrame(rows, columns=["factor", "n_introns", "obs_count", "obs_frac",
                                       "null_mean", "null_std", "excess", "p_emp"])
    out_path = f"{SUBREGION}/factor_subset_permtest_{tissue}.tsv"
    out.to_csv(out_path, sep="\t", index=False)
    print(f"\nWrote {out_path} ({len(out)} rows)")


if __name__ == "__main__":
    sys.exit(main())
