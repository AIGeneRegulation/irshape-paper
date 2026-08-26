#!/usr/bin/env python3
"""Brain/blood subregion re-run -- PART 1a: sample selection (LOGIN NODE --
local joins only, no network, no heavy compute; same pattern as script 85).

Fixes the composition confound in results/factor_ir_attribution.md /
results/brain_subregion_check.md: the original BRAIN group pooled 12 GTEx
subregions (cerebellum, cortex, basal ganglia, hypothalamus, spinal cord,
...) and BLOOD included 11 EBV-transformed lymphocyte samples alongside
Whole Blood.

New design:
  - CORTEX: ONE brain subregion only -- whichever of "Brain - Cortex" /
    "Brain - Frontal Cortex (BA9)" has more eligible samples (present in the
    splicing-embeddings psi matrix AND the GTEx v8 gene TPM matrix AND
    recount3's GTEx project metadata). Target n=100.
  - BLOOD: "Whole Blood" ONLY -- EBV-transformed lymphocyte samples are
    excluded by construction (SMTSD filter). Target n=100.

Deterministic (sorted by SAMPID, first N) -- no randomness.

Writes: data/external/subregion_rerun/sample_groups.tsv
  columns: sample_id, external_id_suffixed, group (CORTEX/BLOOD),
           recount3_study (BRAIN/BLOOD -- needed for the recount3 URL, which
           is bucketed by the top-level study, not by SMTSD), smtsd,
           rail_id, bucket2, smrin, smrdttl
"""
import os
import sys

import pandas as pd
import pyarrow.parquet as pq

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
GTEX_RAW = os.environ.get("SPLICING_EMBEDDINGS_ROOT", ".") + "/data/raw/gtex"
PSI_DIR = os.environ.get("SPLICING_EMBEDDINGS_ROOT", ".") + "/data/processed/psi"
OUT_DIR = f"{ROOT}/data/external/subregion_rerun"
os.makedirs(OUT_DIR, exist_ok=True)

N_PER_GROUP = 100
RECOUNT3_MD_LOCAL = f"{ROOT}/data/external/stage1/gtex.recount_project.MD.gz"  # reuse, already fetched
CORTEX_CANDIDATES = ["Brain - Cortex", "Brain - Frontal Cortex (BA9)"]
BLOOD_SMTSD = "Whole Blood"


def eligible_pool(r3, psi_samples, tpm_samples, attrs, study):
    cand = r3[r3["study"] == study].copy()
    cand = cand[cand["sample_id"].isin(psi_samples) & cand["sample_id"].isin(tpm_samples)]
    cand = cand.merge(attrs, left_on="sample_id", right_on="SAMPID", how="left")
    return cand


def main():
    print("=== recount3 GTEx project metadata (already local, reused from Stage 1) ===")
    r3 = pd.read_csv(RECOUNT3_MD_LOCAL, sep="\t")
    r3["sample_id"] = r3["external_id"].str.rsplit(".", n=1).str[0]
    print(f"recount3 metadata: {len(r3)} rows")

    pf = pq.ParquetFile(f"{PSI_DIR}/psi_matrix.parquet")
    psi_samples = set(c for c in pf.schema_arrow.names if c != "event_id")

    with __import__("gzip").open(f"{GTEX_RAW}/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_tpm.gct.gz", "rt") as fh:
        fh.readline(); fh.readline()
        tpm_samples = set(fh.readline().rstrip("\n").split("\t")[2:])

    attrs = pd.read_csv(f"{GTEX_RAW}/GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt",
                        sep="\t", usecols=["SAMPID", "SMTSD", "SMRIN", "SMRDTTL"], low_memory=False)

    rows = []

    # --- CORTEX: pick the larger of the two candidate subregions ---
    brain_pool = eligible_pool(r3, psi_samples, tpm_samples, attrs, "BRAIN")
    counts = brain_pool["SMTSD"].value_counts()
    print("\n=== BRAIN eligible-pool SMTSD counts (candidates) ===")
    for c in CORTEX_CANDIDATES:
        print(f"  {c}: {counts.get(c, 0)}")
    chosen_cortex = max(CORTEX_CANDIDATES, key=lambda c: counts.get(c, 0))
    print(f"Chosen cortex subregion: {chosen_cortex} (n_eligible={counts.get(chosen_cortex, 0)})")

    cortex = brain_pool[brain_pool["SMTSD"] == chosen_cortex].sort_values("sample_id").head(N_PER_GROUP)
    n_cortex = len(cortex)
    print(f"CORTEX: {n_cortex}/{N_PER_GROUP} selected")
    for _, r in cortex.iterrows():
        rows.append({
            "sample_id": r["sample_id"], "external_id_suffixed": r["external_id"],
            "group": "CORTEX", "recount3_study": "BRAIN", "smtsd": r["SMTSD"],
            "rail_id": r["rail_id"], "bucket2": r["sample_id"][-2:],
            "smrin": r["SMRIN"], "smrdttl": r["SMRDTTL"],
        })

    # --- BLOOD: Whole Blood only ---
    blood_pool = eligible_pool(r3, psi_samples, tpm_samples, attrs, "BLOOD")
    blood_counts = blood_pool["SMTSD"].value_counts()
    print("\n=== BLOOD eligible-pool SMTSD counts ===")
    print(blood_counts.to_string())
    n_ebv_excluded = int(blood_counts.get("Cells - EBV-transformed lymphocytes", 0))

    blood = blood_pool[blood_pool["SMTSD"] == BLOOD_SMTSD].sort_values("sample_id").head(N_PER_GROUP)
    n_blood = len(blood)
    print(f"BLOOD (Whole Blood only): {n_blood}/{N_PER_GROUP} selected; "
          f"{n_ebv_excluded} EBV-transformed-lymphocyte samples excluded from the eligible pool")
    for _, r in blood.iterrows():
        rows.append({
            "sample_id": r["sample_id"], "external_id_suffixed": r["external_id"],
            "group": "BLOOD", "recount3_study": "BLOOD", "smtsd": r["SMTSD"],
            "rail_id": r["rail_id"], "bucket2": r["sample_id"][-2:],
            "smrin": r["SMRIN"], "smrdttl": r["SMRDTTL"],
        })

    out = pd.DataFrame(rows)
    n_ebv_in_final = (out["smtsd"] == "Cells - EBV-transformed lymphocytes").sum()
    n_subregion_mixed = out[out["group"] == "CORTEX"]["smtsd"].nunique()
    assert n_ebv_in_final == 0, "EBV-transformed lymphocyte sample leaked into final selection"
    assert n_subregion_mixed == 1, "CORTEX group is not a single subregion"

    out.to_csv(f"{OUT_DIR}/sample_groups.tsv", sep="\t", index=False)
    print(f"\nWrote {OUT_DIR}/sample_groups.tsv ({len(out)} samples)")
    print(out.groupby("group").size())
    print(f"\nCORTEX subregion = {chosen_cortex}, n={n_cortex}")
    print(f"BLOOD = Whole Blood only, n={n_blood}, EBV samples confirmed = 0")


if __name__ == "__main__":
    sys.exit(main())
