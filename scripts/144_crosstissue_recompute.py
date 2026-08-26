#!/usr/bin/env python3
"""Trans-regulon biology -- recompute the published cross-tissue
target-overlap statistic with the SAME restrict+top-200 / FDR-set overlap
code used for the within-tissue split-half ceiling (scripts/143), so the
headline cross-tissue number and the split-half ceiling come from one
implementation instead of two.

Uses the EXISTING full-100-donor observed correlations
(factor_intron_r_<TISSUE>.parquet, from scripts/129) and the EXISTING 1%
permutation-FDR target sets (targets_permutation_fdr01.tsv, from
scripts/141 / job 41499685) -- no new permutations are run here; this
script only recomputes the OVERLAP statistic itself, for all 10 tissue
pairs among CORTEX/BLOOD/MUSCLE/TESTIS/LIVER.

SLURM CPU, LOCAL FILES ONLY, NO NETWORK.

Writes: results/trans_biology/crosstissue_recompute.tsv
  (factor, tissue_a, tissue_b, set_type, n_a, n_b, n_overlap, pct_overlap,
   fold_over_chance, universe_size)
"""
import itertools
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import target_overlap_lib as tol

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
OUT = f"{ROOT}/results/trans_biology"
TISSUES = ["CORTEX", "BLOOD", "MUSCLE", "TESTIS", "LIVER"]
TOP_N = 200


def main():
    universes = {t: set(pd.read_csv(f"{OUT}/measurable_introns_{t}.tsv", sep="\t")["intron_id"])
                 for t in TISSUES}
    corr_long = {t: pd.read_parquet(f"{OUT}/factor_intron_r_{t}.parquet") for t in TISSUES}
    fdr01 = pd.read_csv(f"{OUT}/targets_permutation_fdr01.tsv", sep="\t")

    rows = []
    for ta, tb in itertools.combinations(TISSUES, 2):
        shared = universes[ta] & universes[tb]
        print(f"[{ta} vs {tb}] shared testable universe = {len(shared)}", flush=True)

        top_a = tol.top_n_sets(corr_long[ta], n=TOP_N, universe=shared)
        top_b = tol.top_n_sets(corr_long[tb], n=TOP_N, universe=shared)

        fdr_a = tol.fdr_sets_from_long(fdr01[fdr01["tissue"] == ta], universe=shared)
        fdr_b = tol.fdr_sets_from_long(fdr01[fdr01["tissue"] == tb], universe=shared)

        factors = sorted(set(top_a) & set(top_b))
        for factor in factors:
            for set_type, da, db in [("top200", top_a, top_b), ("fdr01", fdr_a, fdr_b)]:
                sa, sb = da.get(factor, set()), db.get(factor, set())
                n_overlap, pct_overlap, chance, fold = tol.overlap_row(sa, sb, len(shared))
                rows.append({
                    "factor": factor, "tissue_a": ta, "tissue_b": tb, "set_type": set_type,
                    "n_a": len(sa), "n_b": len(sb), "n_overlap": n_overlap,
                    "pct_overlap": pct_overlap, "fold_over_chance": fold, "universe_size": len(shared),
                })
        print(f"[{ta} vs {tb}] {len(factors)} shared factors", flush=True)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(f"{OUT}/crosstissue_recompute.tsv", sep="\t", index=False)
    print(f"wrote {OUT}/crosstissue_recompute.tsv ({len(out_df)} rows)")


if __name__ == "__main__":
    sys.exit(main())
