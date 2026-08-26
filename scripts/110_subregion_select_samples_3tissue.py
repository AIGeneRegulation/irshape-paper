#!/usr/bin/env python3
"""Within-tissue association extension -- PART 1a: sample selection for
MUSCLE, TESTIS, LIVER (LOGIN NODE -- local joins only, no network, no heavy
compute; same pattern as scripts/95_subregion_select_samples.py).

Composition is already confirmed single-subregion for these three tissues at
n=60 (results/brain_subregion_check.md: Muscle - Skeletal, Testis, Liver each
exactly one SMTSD) -- unlike BRAIN/BLOOD, no subregion candidate-picking or
cell-type exclusion is needed. Same eligibility filters as script 95: present
in the splicing-embeddings PSI matrix AND the GTEx v8 gene TPM matrix AND
recount3's own GTEx project metadata. Deterministic (sorted by SAMPID, first
N=100) -- no randomness.

APPENDS to the existing data/external/subregion_rerun/sample_groups.tsv
(CORTEX/BLOOD rows untouched) rather than overwriting it.

Writes: data/external/subregion_rerun/sample_groups.tsv (201 -> 501 lines)
"""
import os
import sys

import pandas as pd
import pyarrow.parquet as pq

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
GTEX_RAW = os.environ.get("SPLICING_EMBEDDINGS_ROOT", ".") + "/data/raw/gtex"
PSI_DIR = os.environ.get("SPLICING_EMBEDDINGS_ROOT", ".") + "/data/processed/psi"
OUT_DIR = f"{ROOT}/data/external/subregion_rerun"
GRPTSV = f"{OUT_DIR}/sample_groups.tsv"

N_PER_GROUP = 100
RECOUNT3_MD_LOCAL = f"{ROOT}/data/external/stage1/gtex.recount_project.MD.gz"  # reuse, already fetched
TISSUES = {"MUSCLE": "Muscle - Skeletal", "TESTIS": "Testis", "LIVER": "Liver"}


def eligible_pool(r3, psi_samples, tpm_samples, attrs, study):
    cand = r3[r3["study"] == study].copy()
    cand = cand[cand["sample_id"].isin(psi_samples) & cand["sample_id"].isin(tpm_samples)]
    cand = cand.merge(attrs, left_on="sample_id", right_on="SAMPID", how="left")
    return cand


def main():
    existing = pd.read_csv(GRPTSV, sep="\t")
    print(f"existing sample_groups.tsv: {len(existing)} rows, groups={sorted(existing['group'].unique())}")

    print("\n=== recount3 GTEx project metadata (already local, reused from Stage 1) ===")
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
    for study, expected_smtsd in TISSUES.items():
        pool = eligible_pool(r3, psi_samples, tpm_samples, attrs, study)
        counts = pool["SMTSD"].value_counts()
        print(f"\n=== {study} eligible-pool SMTSD counts ===")
        print(counts.to_string())

        sel = pool[pool["SMTSD"] == expected_smtsd].sort_values("sample_id").head(N_PER_GROUP)
        n_sel = len(sel)
        print(f"{study}: {n_sel}/{N_PER_GROUP} selected (SMTSD={expected_smtsd})")
        assert n_sel == N_PER_GROUP, f"only found {n_sel} usable {study} samples"
        for _, r in sel.iterrows():
            rows.append({
                "sample_id": r["sample_id"], "external_id_suffixed": r["external_id"],
                "group": study, "recount3_study": study, "smtsd": r["SMTSD"],
                "rail_id": r["rail_id"], "bucket2": r["sample_id"][-2:],
                "smrin": r["SMRIN"], "smrdttl": r["SMRDTTL"],
            })

    new = pd.DataFrame(rows)
    n_subregion_mixed = new.groupby("group")["smtsd"].nunique()
    assert (n_subregion_mixed == 1).all(), f"non-single-subregion group(s): {n_subregion_mixed[n_subregion_mixed != 1]}"

    out = pd.concat([existing, new], ignore_index=True)
    assert len(out) == len(existing) + 3 * N_PER_GROUP
    out.to_csv(GRPTSV, sep="\t", index=False)
    print(f"\nAppended {len(new)} rows -> {GRPTSV} ({len(out)} total)")
    print(out.groupby("group").size())


if __name__ == "__main__":
    sys.exit(main())
