#!/usr/bin/env python3
"""Factor-IR attribution -- PART 1a: sample selection (LOGIN NODE -- local
joins only; reuses the already-fetched recount3 GTEx metadata from Stage 1,
no new network fetch).

Picks N_PER_TISSUE=60 GTEx v8 samples per tissue (BRAIN, BLOOD, MUSCLE,
TESTIS, LIVER -- recount3's own 'study' bucket, matching the 2931/1048/881/
410/251 counts from the vast-tools recon, NOT a single SMTSD subtype -- so
brain sub-regions are pooled, a stated limitation) that satisfy ALL of:
  - present as a column in splicing-embeddings' psi_matrix.parquet
  - present in the GTEx v8 gene TPM matrix
  - present in recount3's own GTEx project metadata (for rail_id/external_id)
RIN/depth are joined from SampleAttributesDS by SAMPID directly (no SMTSD
filter -- available regardless of sub-region).

Deterministic (sorted by SAMPID, first N) -- no randomness.

Writes: data/external/factor_ir/sample_groups.tsv
"""
import os
import sys

import pandas as pd
import pyarrow.parquet as pq

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
GTEX_RAW = os.environ.get("SPLICING_EMBEDDINGS_ROOT", ".") + "/data/raw/gtex"
PSI_DIR = os.environ.get("SPLICING_EMBEDDINGS_ROOT", ".") + "/data/processed/psi"
OUT_DIR = f"{ROOT}/data/external/factor_ir"
os.makedirs(OUT_DIR, exist_ok=True)

N_PER_TISSUE = 60
TISSUES = ["BRAIN", "BLOOD", "MUSCLE", "TESTIS", "LIVER"]
RECOUNT3_MD_LOCAL = f"{ROOT}/data/external/stage1/gtex.recount_project.MD.gz"  # reuse, already fetched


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
                        sep="\t", usecols=["SAMPID", "SMRIN", "SMRDTTL"], low_memory=False)

    rows = []
    for study in TISSUES:
        cand = r3[r3["study"] == study].copy()
        cand = cand[cand["sample_id"].isin(psi_samples) & cand["sample_id"].isin(tpm_samples)]
        cand = cand.merge(attrs, left_on="sample_id", right_on="SAMPID", how="left")
        cand = cand.sort_values("sample_id").head(N_PER_TISSUE)
        print(f"{study}: {len(cand)}/{N_PER_TISSUE} selected")
        assert len(cand) == N_PER_TISSUE, f"only found {len(cand)} usable {study} samples"
        for _, r in cand.iterrows():
            rows.append({
                "sample_id": r["sample_id"],
                "external_id_suffixed": r["external_id"],
                "tissue": study,
                "rail_id": r["rail_id"],
                "bucket2": r["sample_id"][-2:],
                "smrin": r["SMRIN"],
                "smrdttl": r["SMRDTTL"],
            })

    out = pd.DataFrame(rows)
    out.to_csv(f"{OUT_DIR}/sample_groups.tsv", sep="\t", index=False)
    print(f"\nWrote {OUT_DIR}/sample_groups.tsv ({len(out)} samples)")
    print(out.groupby("tissue").size())


if __name__ == "__main__":
    sys.exit(main())
