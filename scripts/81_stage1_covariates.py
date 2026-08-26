#!/usr/bin/env python3
"""Stage 1 -- PART 1g: covariates (SLURM CPU, LOCAL FILES ONLY, NO NETWORK).

Proliferation/transcription-rate proxy: MKI67 + PCNA TPM individually, plus a
composite z-scored mean of a small canonical proliferation/cell-cycle gene
set (MKI67, PCNA, TOP2A, CCNB1, CCNB2, CDK1, MCM2, PLK1, AURKA, BUB1) from the
already-local GTEx v8 gene TPM matrix -- this is the MANDATORY proliferation
control the task requires to exist before any activity model is fit.

Technical covariates: SMRIN (RIN) and SMRDTTL (total reads, log10) from
data/external/stage1/sample_groups.tsv (already joined in script 75).

Writes: results/stage1/covariates.tsv
  (sample_id, tissue, mki67_tpm, pcna_tpm, prolif_score, log10_depth, rin)
"""
import gzip
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
GTEX_RAW = os.environ.get("SPLICING_EMBEDDINGS_ROOT", ".") + "/data/raw/gtex"
RES = f"{ROOT}/results"
OUT = f"{RES}/stage1"
os.makedirs(OUT, exist_ok=True)
GRPTSV = f"{ROOT}/data/external/stage1/sample_groups.tsv"

PROLIF_GENES = {
    "MKI67": "ENSG00000148773", "PCNA": "ENSG00000132646", "TOP2A": "ENSG00000131747",
    "CCNB1": "ENSG00000134057", "CCNB2": "ENSG00000157456", "CDK1": "ENSG00000170312",
    "MCM2": "ENSG00000073111", "PLK1": "ENSG00000166851", "AURKA": "ENSG00000087586",
    "BUB1": "ENSG00000169679",
}


def main():
    grp = pd.read_csv(GRPTSV, sep="\t")
    samples = grp["sample_id"].tolist()

    print("=== Loading GTEx v8 gene TPM matrix (target genes + our 40 samples only) ===")
    with gzip.open(f"{GTEX_RAW}/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_tpm.gct.gz", "rt") as fh:
        fh.readline()
        fh.readline()
        header = fh.readline().rstrip("\n").split("\t")
        col_idx = {c: i for i, c in enumerate(header)}
        sample_idx = {s: col_idx[s] for s in samples}
        ensg_base_to_symbol = {v: k for k, v in PROLIF_GENES.items()}
        wanted_rows = {}
        for line in fh:
            f = line.split("\t")
            ensg_base = f[0].split(".")[0]
            if ensg_base in ensg_base_to_symbol:
                symbol = ensg_base_to_symbol[ensg_base]
                wanted_rows[symbol] = [float(f[sample_idx[s]]) for s in samples]
    print(f"found {len(wanted_rows)}/{len(PROLIF_GENES)} proliferation genes in TPM matrix: "
          f"{sorted(wanted_rows)}")

    tpm_df = pd.DataFrame(wanted_rows, index=samples)
    log_tpm = np.log2(tpm_df + 1)
    z = (log_tpm - log_tpm.mean()) / log_tpm.std()
    prolif_score = z.mean(axis=1)

    out = grp[["sample_id", "tissue", "smrin", "smrdttl"]].set_index("sample_id")
    out["mki67_tpm"] = tpm_df["MKI67"]
    out["pcna_tpm"] = tpm_df["PCNA"]
    out["prolif_score"] = prolif_score
    out["log10_depth"] = np.log10(out["smrdttl"])
    out = out.rename(columns={"smrin": "rin"}).drop(columns=["smrdttl"])
    out = out.reset_index()
    out.to_csv(f"{OUT}/covariates.tsv", sep="\t", index=False)
    print(f"Wrote {OUT}/covariates.tsv ({len(out)} samples)")
    print(out.groupby("tissue")[["mki67_tpm", "pcna_tpm", "prolif_score"]].mean())


if __name__ == "__main__":
    sys.exit(main())
