#!/usr/bin/env python3
"""Factor-IR attribution -- PART 1g: assemble the per-tissue (intron x
sample) master table (SLURM CPU, LOCAL FILES ONLY, NO NETWORK). argv[1] =
tissue.

Same high-confidence filter and cis-feature-reference-from-FULL-table fix as
Stage 1 (script 83). Joins covariates (script 88) and this tissue's own
VIPER activity matrix (script 90).

Writes: results/factor_ir/<tissue>/master_table.parquet
"""
import os
import sys

import pandas as pd

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
INFORM_MIN = 20
CIS_COLS = ["length", "length_tier", "gc_content", "mappability_score",
            "host_biotype", "minor_intron_U12", "polyA_site_present", "alt3ss_present",
            "intron_abundance_Ai"]

TISSUE = sys.argv[1]
OUT = f"{RES}/factor_ir/{TISSUE}"
IR_DIR = f"{RES}/factor_ir/ir"


def main():
    grp = pd.read_csv(f"{ROOT}/data/external/factor_ir/sample_groups.tsv", sep="\t")
    grp = grp[grp["tissue"] == TISSUE]
    covar = pd.read_csv(f"{OUT}/../covariates.tsv", sep="\t")
    act = pd.read_csv(f"{OUT}/activity_matrix.tsv", sep="\t").set_index("factor").T
    act.index.name = "sample_id"
    act = act.reset_index()
    factor_cols = [c for c in act.columns if c != "sample_id"]
    print(f"[{TISSUE}] activity factors: {len(factor_cols)}")

    sample_ids = grp["sample_id"].tolist()
    cis_ref = None
    frames = []
    for sample_id in sample_ids:
        path = f"{IR_DIR}/{sample_id}.tsv"
        if not os.path.exists(path):
            print(f"MISSING: {path}", flush=True)
            continue
        df = pd.read_csv(path, sep="\t", low_memory=False)
        df = df[df["mask_policy"] == "best_perf"].copy()
        if cis_ref is None:
            cis_ref = df[["intron_id"] + CIS_COLS].drop_duplicates(subset="intron_id").set_index("intron_id")
        ae = df[["splice_left", "splice_right"]].max(axis=1)
        inform = df["intron_abundance_Ai"].fillna(0) + ae.fillna(0)
        hiconf = (inform >= INFORM_MIN) & (df["warn_LowCover"] == False)  # noqa: E712
        df = df[hiconf]
        df = df[["intron_id", "IRratio_corrected", "retention_confidence"]].copy()
        df["sample_id"] = sample_id
        frames.append(df)
        print(f"[{TISSUE}] {sample_id}: {len(df)} high-confidence introns", flush=True)

    master = pd.concat(frames, ignore_index=True)
    master = master.merge(cis_ref, left_on="intron_id", right_index=True, how="left")
    master = master.merge(covar.drop(columns=["tissue"]), on="sample_id", how="left")
    master = master.merge(act, on="sample_id", how="left")
    master = master.dropna(subset=["IRratio_corrected", "gc_content", "mappability_score"])

    master.to_parquet(f"{OUT}/master_table.parquet", index=False)
    print(f"[{TISSUE}] Wrote {OUT}/master_table.parquet ({len(master)} rows, "
          f"{master['intron_id'].nunique()} unique introns, {master['sample_id'].nunique()} samples)")


if __name__ == "__main__":
    sys.exit(main())
