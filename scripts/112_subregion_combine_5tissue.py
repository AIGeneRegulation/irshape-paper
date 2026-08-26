#!/usr/bin/env python3
import os
"""Within-tissue association extension -- PART 3: combine CORTEX+BLOOD
(original, untouched) with MUSCLE+TESTIS+LIVER (new) into one 5-tissue
table. SLURM CPU, LOCAL FILES ONLY, NO NETWORK.

Writes: results/subregion_rerun/factor_group_association_5tissue.tsv
Leaves results/subregion_rerun/factor_group_association.tsv (CORTEX+BLOOD)
and factor_group_association_3tissue.tsv (MUSCLE/TESTIS/LIVER) intact.
"""
import sys

import pandas as pd

RES = os.environ.get("IR_NMD_FATE_ROOT", ".") + "/results/subregion_rerun"
STRONG_THRESH = 0.10


def main():
    original = pd.read_csv(f"{RES}/factor_group_association.tsv", sep="\t")
    extra = pd.read_csv(f"{RES}/factor_group_association_3tissue.tsv", sep="\t")

    combined = pd.concat([original, extra], ignore_index=True)
    combined.to_csv(f"{RES}/factor_group_association_5tissue.tsv", sep="\t", index=False)
    print(f"Wrote {RES}/factor_group_association_5tissue.tsv "
          f"({len(combined)} rows, groups={sorted(combined['group'].unique())})")

    print("\n=== factors with |mean_r| >= 0.1, per tissue ===")
    for group in ["CORTEX", "BLOOD", "MUSCLE", "TESTIS", "LIVER"]:
        sub = combined[combined["group"] == group]
        strong = sub[sub["mean_r"].abs() >= STRONG_THRESH].sort_values(
            "mean_r", key=lambda s: s.abs(), ascending=False)
        print(f"\n{group}: {len(strong)}/{len(sub)} factors |r|>=0.1")
        for _, r in strong.iterrows():
            print(f"  {r['factor']}\tmean_r={r['mean_r']:.4f}")


if __name__ == "__main__":
    sys.exit(main())
