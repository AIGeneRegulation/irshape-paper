#!/usr/bin/env python3
"""Trans-regulon biology -- within-tissue split-half reproducibility ceiling
for the cross-tissue target-overlap statistic.

WHY: the headline claim is that a median 95.5% of a factor's targets in one
tissue are targets in no other tissue. That is only interpretable relative
to what two independent measurements of the SAME tissue produce. This
script runs the EXACT scripts/102/111/129/141 pipeline independently on two
random halves of a tissue's 100 donors, for a chunk of random splits, and
measures how much a factor's target set (top-200-by-|r| AND the 1%
permutation-FDR set) reproduces between the two halves.

SLURM CPU, LOCAL FILES ONLY, NO NETWORK.
Invocation: python3 143_splithalf_reproducibility.py <TISSUE> <CHUNK_IDX>
CHUNK_IDX in 0..N_CHUNKS-1 selects which slice of the N_SPLITS_TOTAL random
splits this array task runs (parallelizes the >=50-split requirement across
the SLURM array instead of one task looping over all 50).

Writes:
  results/trans_biology/tmp_splithalf/splithalf_<TISSUE>_<CHUNK>.tsv
    (factor, tissue, split_id, set_type, n_half1, n_half2, n_overlap,
     pct_overlap, fold_over_chance, universe_size)
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import target_overlap_lib as tol

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
SUBREGION = f"{ROOT}/results/subregion_rerun"
OUT = f"{ROOT}/results/trans_biology"
TMP = f"{OUT}/tmp_splithalf"
os.makedirs(TMP, exist_ok=True)

TISSUES = ["CORTEX", "BLOOD", "MUSCLE", "TESTIS", "LIVER"]
N_SPLITS_TOTAL = 50
N_CHUNKS = 5
SPLITS_PER_CHUNK = N_SPLITS_TOTAL // N_CHUNKS
SEED_BASE = 30240000  # distinct stream from 141's SEED_BASE=20240000
FDR_LEVEL = 0.01
N_PERM = 200
TOP_N = 200
MIN_FRAC = 0.5  # same 50/100 fraction as 102/111/129/141, applied to each 50-donor half (-> 25-donor floor)


def main():
    tissue = sys.argv[1]
    chunk = int(sys.argv[2])
    tissue_idx = TISSUES.index(tissue)
    splits = list(range(chunk * SPLITS_PER_CHUNK, (chunk + 1) * SPLITS_PER_CHUNK))

    df = pd.read_parquet(f"{SUBREGION}/{tissue}/master_table.parquet")
    tissue_universe = set(pd.read_csv(f"{OUT}/measurable_introns_{tissue}.tsv", sep="\t")["intron_id"])
    donors = sorted(df["sample_id"].unique())
    assert len(donors) == 100, f"[{tissue}] expected 100 donors, got {len(donors)}"
    print(f"[{tissue}] chunk={chunk} splits={splits} donors={len(donors)} "
          f"tissue_universe={len(tissue_universe)}", flush=True)

    rows = []
    for split_id in splits:
        seed = SEED_BASE + tissue_idx * 10_000 + split_id
        rng = np.random.default_rng(seed)
        perm = rng.permutation(donors)
        half1_donors, half2_donors = set(perm[:50]), set(perm[50:])

        g1 = tol.build_group_arrays(df[df["sample_id"].isin(half1_donors)], tissue_universe, MIN_FRAC)
        g2 = tol.build_group_arrays(df[df["sample_id"].isin(half2_donors)], tissue_universe, MIN_FRAC)
        shared_universe = g1["testable_introns"] & g2["testable_introns"]
        print(f"[{tissue}] split {split_id}: half1_testable={len(g1['testable_introns'])} "
              f"half2_testable={len(g2['testable_introns'])} shared={len(shared_universe)}", flush=True)

        long1, long2 = tol.to_long(g1["Robs_df"]), tol.to_long(g2["Robs_df"])
        top1 = tol.top_n_sets(long1, n=TOP_N, universe=shared_universe)
        top2 = tol.top_n_sets(long2, n=TOP_N, universe=shared_universe)

        fdr1_raw = tol.fdr_target_sets(g1, level=FDR_LEVEL, n_perm=N_PERM, seed=seed * 2 + 1)
        fdr2_raw = tol.fdr_target_sets(g2, level=FDR_LEVEL, n_perm=N_PERM, seed=seed * 2 + 2)
        fdr1 = {f: (s & shared_universe) for f, (s, _, _) in fdr1_raw.items()}
        fdr2 = {f: (s & shared_universe) for f, (s, _, _) in fdr2_raw.items()}

        factor_cols = g1["factor_cols"]
        for factor in factor_cols:
            for set_type, d1, d2 in [("top200", top1, top2), ("fdr01", fdr1, fdr2)]:
                s1, s2 = d1.get(factor, set()), d2.get(factor, set())
                n_overlap, pct_overlap, chance, fold = tol.overlap_row(s1, s2, len(shared_universe))
                rows.append({
                    "factor": factor, "tissue": tissue, "split_id": split_id, "set_type": set_type,
                    "n_half1": len(s1), "n_half2": len(s2), "n_overlap": n_overlap,
                    "pct_overlap": pct_overlap, "fold_over_chance": fold,
                    "universe_size": len(shared_universe),
                })
        print(f"[{tissue}] split {split_id} done ({len(factor_cols)} factors x 2 set types)", flush=True)

    out_df = pd.DataFrame(rows)
    out_path = f"{TMP}/splithalf_{tissue}_{chunk}.tsv"
    out_df.to_csv(out_path, sep="\t", index=False)
    print(f"[{tissue}] chunk {chunk} wrote {len(out_df)} rows -> {out_path}")


if __name__ == "__main__":
    sys.exit(main())
