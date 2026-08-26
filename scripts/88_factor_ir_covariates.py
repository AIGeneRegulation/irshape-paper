#!/usr/bin/env python3
"""Factor-IR attribution -- PART 1d: covariates (SLURM CPU, LOCAL FILES ONLY,
NO NETWORK). Same proliferation proxy as Stage 1 (MKI67/PCNA + composite
cell-cycle z-score) + RIN + log10 depth, for the 300 factor-ir samples.
Proliferation is the ONLY confound control per this task's scope -- no
transcription-rate proxy added.

Writes: results/factor_ir/covariates.tsv
"""
import gzip
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
GTEX_RAW = os.environ.get("SPLICING_EMBEDDINGS_ROOT", ".") + "/data/raw/gtex"
OUT = f"{ROOT}/results/factor_ir"
os.makedirs(OUT, exist_ok=True)
GRPTSV = f"{ROOT}/data/external/factor_ir/sample_groups.tsv"

PROLIF_GENES = {
    "MKI67": "ENSG00000148773", "PCNA": "ENSG00000132646", "TOP2A": "ENSG00000131747",
    "CCNB1": "ENSG00000134057", "CCNB2": "ENSG00000157456", "CDK1": "ENSG00000170312",
    "MCM2": "ENSG00000073111", "PLK1": "ENSG00000166851", "AURKA": "ENSG00000087586",
    "BUB1": "ENSG00000169679",
}


def main():
    grp = pd.read_csv(GRPTSV, sep="\t")
    samples = grp["sample_id"].tolist()

    with gzip.open(f"{GTEX_RAW}/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_tpm.gct.gz", "rt") as fh:
        fh.readline(); fh.readline()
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
    print(f"found {len(wanted_rows)}/{len(PROLIF_GENES)} proliferation genes")

    tpm_df = pd.DataFrame(wanted_rows, index=samples)
    log_tpm = np.log2(tpm_df + 1)
    z = (log_tpm - log_tpm.mean()) / log_tpm.std()
    prolif_score = z.mean(axis=1)

    out = grp[["sample_id", "tissue", "smrin", "smrdttl"]].set_index("sample_id")
    out["prolif_score"] = prolif_score
    out["log10_depth"] = np.log10(out["smrdttl"])
    out = out.rename(columns={"smrin": "rin"}).drop(columns=["smrdttl"]).reset_index()
    out.to_csv(f"{OUT}/covariates.tsv", sep="\t", index=False)
    print(f"Wrote {OUT}/covariates.tsv ({len(out)} samples)")
    print(out.groupby("tissue")["prolif_score"].mean())


if __name__ == "__main__":
    sys.exit(main())
