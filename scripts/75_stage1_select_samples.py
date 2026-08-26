#!/usr/bin/env python3
"""Stage 1 -- PART 1a: sample selection (LOGIN NODE -- one small metadata fetch,
then local joins only; no compute-node work here).

Picks N_PER_TISSUE GTEx v8 samples per tissue (brain, whole blood, muscle,
testis, liver) that satisfy ALL of:
  - present as a column in splicing-embeddings' psi_matrix.parquet (for SF
    activity, script 76+)
  - present in GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt with the
    matching SMTSD label (for tissue identity + RIN/depth covariates)
  - present in the GTEx v8 gene TPM matrix (for the MKI67/PCNA proliferation
    proxy)
  - present in recount3's own GTEx project metadata (for the rail_id/
    external_id+suffix needed to build the bigwig/junction URLs)

Deterministic selection (sorted by SAMPID, first N) -- no randomness.

Writes: data/external/stage1/sample_groups.tsv
  columns: sample_id (base SAMPID, matches psi_matrix/TPM columns),
           external_id_suffixed (recount3 external_id incl. .N, for bigwig URL),
           tissue, rail_id, bucket2 (last 2 chars of sample_id's SM-code, for
           the bigwig path), smrin, smrdttl
"""
import gzip
import os
import sys

import pandas as pd
import pyarrow.parquet as pq

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
GTEX_RAW = os.environ.get("SPLICING_EMBEDDINGS_ROOT", ".") + "/data/raw/gtex"
PSI_DIR = os.environ.get("SPLICING_EMBEDDINGS_ROOT", ".") + "/data/processed/psi"
OUT_DIR = f"{ROOT}/data/external/stage1"
os.makedirs(OUT_DIR, exist_ok=True)

N_PER_TISSUE = 8
TISSUES = {
    "Brain - Cortex": "BRAIN",       # SMTSD label -> recount3 'study' label
    "Whole Blood": "BLOOD",
    "Muscle - Skeletal": "MUSCLE",
    "Testis": "TESTIS",
    "Liver": "LIVER",
}

RECOUNT3_MD_URL = "https://recount-opendata.s3.amazonaws.com/recount3/release/human/data_sources/gtex/metadata/gtex.recount_project.MD.gz"
RECOUNT3_MD_LOCAL = f"{OUT_DIR}/gtex.recount_project.MD.gz"


def fetch_recount3_metadata():
    if not os.path.exists(RECOUNT3_MD_LOCAL):
        os.system(f"curl -sL -o {RECOUNT3_MD_LOCAL} '{RECOUNT3_MD_URL}'")
    return pd.read_csv(RECOUNT3_MD_LOCAL, sep="\t")


def main():
    print("=== recount3 GTEx project metadata (login-node fetch, 221KB) ===")
    r3 = fetch_recount3_metadata()
    r3["sample_id"] = r3["external_id"].str.rsplit(".", n=1).str[0]
    print(f"recount3 metadata: {len(r3)} rows")

    print("=== PSI matrix columns ===")
    pf = pq.ParquetFile(f"{PSI_DIR}/psi_matrix.parquet")
    psi_samples = set(c for c in pf.schema_arrow.names if c != "event_id")
    print(f"psi_matrix samples: {len(psi_samples)}")

    print("=== SampleAttributes (tissue, RIN, depth) ===")
    attrs = pd.read_csv(f"{GTEX_RAW}/GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt",
                        sep="\t", usecols=["SAMPID", "SMTSD", "SMRIN", "SMRDTTL"],
                        low_memory=False)

    print("=== GTEx v8 gene TPM matrix (header only, sample columns) ===")
    with gzip.open(f"{GTEX_RAW}/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_tpm.gct.gz", "rt") as fh:
        fh.readline()
        fh.readline()
        tpm_samples = set(fh.readline().rstrip("\n").split("\t")[2:])
    print(f"TPM matrix samples: {len(tpm_samples)}")

    rows = []
    for smtsd, study in TISSUES.items():
        cand = attrs[attrs["SMTSD"] == smtsd].copy()
        cand = cand[cand["SAMPID"].isin(psi_samples) & cand["SAMPID"].isin(tpm_samples)]
        cand = cand.merge(r3[r3["study"] == study][["rail_id", "sample_id", "external_id"]],
                           left_on="SAMPID", right_on="sample_id", how="inner")
        cand = cand.sort_values("SAMPID").head(N_PER_TISSUE)
        print(f"{smtsd} ({study}): {len(cand)}/{N_PER_TISSUE} selected "
              f"(candidates before recount3 join: "
              f"{len(attrs[(attrs['SMTSD']==smtsd) & attrs['SAMPID'].isin(psi_samples) & attrs['SAMPID'].isin(tpm_samples)])})")
        assert len(cand) == N_PER_TISSUE, f"only found {len(cand)} usable {smtsd} samples"
        for _, r in cand.iterrows():
            rows.append({
                "sample_id": r["SAMPID"],
                "external_id_suffixed": r["external_id"],
                "tissue": study,
                "rail_id": r["rail_id"],
                "bucket2": r["SAMPID"][-2:],
                "smrin": r["SMRIN"],
                "smrdttl": r["SMRDTTL"],
            })

    out = pd.DataFrame(rows)
    out.to_csv(f"{OUT_DIR}/sample_groups.tsv", sep="\t", index=False)
    print(f"\nWrote {OUT_DIR}/sample_groups.tsv ({len(out)} samples, "
          f"{out['tissue'].nunique()} tissues, {N_PER_TISSUE}/tissue)")
    print(out.groupby("tissue").size())


if __name__ == "__main__":
    sys.exit(main())
