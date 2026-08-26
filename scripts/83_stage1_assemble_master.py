#!/usr/bin/env python3
"""Stage 1 -- PART 1h: assemble the master (intron x sample) table (SLURM CPU,
LOCAL FILES ONLY, NO NETWORK).

Reads all 40 per-sample irshape outputs (results/stage1/ir/<sample>.tsv),
keeps mask_policy=="best_perf" rows, applies the CLAUDE.md-mandatory
high-confidence depth filter (informative reads = intron_abundance_Ai +
max(splice_left,splice_right) >= 20 AND warn_LowCover==False -- the latter is
a sufficient proxy for flank coverage>=10, same convention as script 67),
joins the sample-level covariates (script 81) and the VIPER activity matrix
(script 80, transposed to sample x factor), and writes ONE long-format master
table: one row per (intron_id, sample_id) that passed the filter, with cis
features (intron-constant, taken once), IRratio_corrected (the modeling
target), and all covariate/activity columns already joined in wide sample-
level form (so parts 2-4 don't need to re-join).

Writes:
  results/stage1/master_table.parquet
  results/stage1/master_summary.md (row counts, per-tissue coverage)
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
OUT = f"{RES}/stage1"
IR_DIR = f"{OUT}/ir"
INFORM_MIN = 20

CIS_COLS = ["length", "length_tier", "gc_content", "mappability_score",
            "host_biotype", "minor_intron_U12", "polyA_site_present", "alt3ss_present"]


def main():
    grp = pd.read_csv(f"{ROOT}/data/external/stage1/sample_groups.tsv", sep="\t")
    covar = pd.read_csv(f"{OUT}/covariates.tsv", sep="\t")
    act = pd.read_csv(f"{OUT}/activity_matrix.tsv", sep="\t").set_index("factor").T
    act.index.name = "sample_id"
    act = act.reset_index()
    factor_cols = [c for c in act.columns if c != "sample_id"]
    print(f"activity factors: {len(factor_cols)}")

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
            # cis features are annotation-only, intron-level constants -- build this from the
            # FULL best_perf table (not the hi-conf subset), else introns confidently measured
            # in a LATER sample but not in this first one silently get NaN cis features after
            # the merge (bug found: 35% of rows affected before this fix).
            cis_ref = df[["intron_id"] + CIS_COLS].drop_duplicates(subset="intron_id").set_index("intron_id")
        ae = df[["splice_left", "splice_right"]].max(axis=1)
        inform = df["intron_abundance_Ai"].fillna(0) + ae.fillna(0)
        hiconf = (inform >= INFORM_MIN) & (df["warn_LowCover"] == False)  # noqa: E712
        df = df[hiconf]
        df = df[["intron_id", "IRratio_corrected", "retention_confidence"]].copy()
        df["sample_id"] = sample_id
        frames.append(df)
        print(f"{sample_id}: {len(df)} high-confidence introns", flush=True)

    master = pd.concat(frames, ignore_index=True)
    master = master.merge(cis_ref, left_on="intron_id", right_index=True, how="left")
    master = master.merge(grp[["sample_id", "tissue"]], on="sample_id", how="left")
    master = master.merge(covar.drop(columns=["tissue"]), on="sample_id", how="left")
    master = master.merge(act, on="sample_id", how="left")

    master.to_parquet(f"{OUT}/master_table.parquet", index=False)
    print(f"\nWrote {OUT}/master_table.parquet ({len(master)} rows, "
          f"{master['intron_id'].nunique()} unique introns, {master['sample_id'].nunique()} samples)")

    with open(f"{OUT}/master_summary.md", "w") as md:
        md.write("# Stage 1 master table summary\n\n")
        md.write(f"- rows (intron x sample, high-confidence only): {len(master)}\n")
        md.write(f"- unique introns: {master['intron_id'].nunique()}\n")
        md.write(f"- samples: {master['sample_id'].nunique()}\n")
        md.write(f"- activity factors joined: {len(factor_cols)}\n\n")
        md.write("## high-confidence introns per sample\n\n")
        md.write(master.groupby("sample_id").size().to_frame("n_hiconf_introns").to_markdown())
        md.write("\n\n## per-tissue row counts\n\n")
        md.write(master.groupby("tissue").size().to_frame("n_rows").to_markdown())
        md.write("\n\n## introns observed (high-confidence) in all 40 samples\n\n")
        n_per_intron = master.groupby("intron_id").size()
        md.write(f"- introns hi-conf in all 40 samples: {(n_per_intron == 40).sum()}\n")
        md.write(f"- introns hi-conf in >=30/40 samples: {(n_per_intron >= 30).sum()}\n")
        md.write(f"- introns hi-conf in >=1 sample per tissue (all 5 tissues): "
                 f"(computed downstream)\n")
    print(f"Wrote {OUT}/master_summary.md")


if __name__ == "__main__":
    sys.exit(main())
