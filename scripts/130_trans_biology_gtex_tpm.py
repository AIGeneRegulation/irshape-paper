#!/usr/bin/env python3
"""Trans-regulon biology -- PART: GTEx tissue expression for the Analysis-3
background gate (TPM>=1) and the Analysis-4 tissue-enrichment test (SLURM
CPU, LOCAL FILES ONLY, NO NETWORK).

Uses the full GTEx v8 gene-TPM matrix already on disk
($SPLICING_EMBEDDINGS_ROOT/data/raw/gtex/, a different
project's downloaded flat file, read-only here) and the matching sample
attributes file for SMTSD tissue labels. Deliberately uses the FULL
GTEx cohort per tissue (not just this project's 100-sample subregion draw)
for power: Brain-Cortex n=325, Whole Blood n=3288, Muscle-Skeletal n=1132,
Testis n=406, Liver n=251.

Tissue-enrichment test: per gene, per tissue, Mann-Whitney U (normal
approximation, ties not corrected -- large-n regime, n>=251/group) of TPM
in that tissue vs pooled TPM in the other 4 tissues, one-sided (tissue >
rest). log2FC = log2(median_tissue + 0.01) - log2(median_rest + 0.01).
CUTOFF (stated): tissue-enriched = log2FC >= 2 AND BH-FDR < 0.05 (FDR
computed jointly across all gene x tissue tests, 5 x n_genes).

Writes:
  results/trans_biology/gtex_tissue_median_tpm.tsv   (gene_id, gene_symbol,
    median_tpm_CORTEX, ..._BLOOD, ..._MUSCLE, ..._TESTIS, ..._LIVER)
  results/trans_biology/gtex_tissue_enriched_genes.tsv (gene_id, gene_symbol,
    tissue, log2fc, pval, fdr, tissue_enriched)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, norm

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
OUT = f"{ROOT}/results/trans_biology"
GTEX_DIR = os.environ.get("SPLICING_EMBEDDINGS_ROOT", ".") + "/data/raw/gtex"
GCT = f"{GTEX_DIR}/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_tpm.gct.gz"
ATTR = f"{GTEX_DIR}/GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt"
os.makedirs(OUT, exist_ok=True)

SMTSD_TO_TISSUE = {
    "Brain - Cortex": "CORTEX",
    "Whole Blood": "BLOOD",
    "Muscle - Skeletal": "MUSCLE",
    "Testis": "TESTIS",
    "Liver": "LIVER",
}
TISSUES = ["CORTEX", "BLOOD", "MUSCLE", "TESTIS", "LIVER"]
LOG2FC_MIN = 2.0
FDR_MAX = 0.05


def main():
    attr = pd.read_csv(ATTR, sep="\t", usecols=["SAMPID", "SMTSD"], low_memory=False)
    attr = attr[attr["SMTSD"].isin(SMTSD_TO_TISSUE)].copy()
    attr["tissue"] = attr["SMTSD"].map(SMTSD_TO_TISSUE)
    sample_to_tissue = dict(zip(attr["SAMPID"], attr["tissue"]))
    print(f"sample attributes: {attr['tissue'].value_counts().to_dict()}", flush=True)

    header = pd.read_csv(GCT, sep="\t", skiprows=2, nrows=0).columns.tolist()
    header_samples = header[2:]
    wanted_samples = [s for s in header_samples if s in sample_to_tissue]
    print(f"gct header samples: {len(header_samples)}; matched to our 5 tissues: {len(wanted_samples)}",
          flush=True)

    usecols = ["Name"] + wanted_samples
    dtype = {s: "float32" for s in wanted_samples}
    df = pd.read_csv(GCT, sep="\t", skiprows=2, usecols=usecols, dtype=dtype)
    print(f"loaded TPM matrix: {df.shape}", flush=True)

    gene_id = df["Name"].values
    mat = df[wanted_samples].to_numpy(dtype=np.float32)
    tissue_of_col = np.array([sample_to_tissue[s] for s in wanted_samples])

    # ---- median TPM per gene per tissue ----
    median_df = pd.DataFrame({"gene_id": gene_id})
    for t in TISSUES:
        cols = tissue_of_col == t
        median_df[f"median_tpm_{t}"] = np.median(mat[:, cols], axis=1)
    median_df.to_csv(f"{OUT}/gtex_tissue_median_tpm.tsv", sep="\t", index=False)
    print(f"wrote {OUT}/gtex_tissue_median_tpm.tsv ({len(median_df)} genes)", flush=True)

    # ---- tissue enrichment: rank once over the full 5-tissue sample pool,
    # reused for every tissue-vs-rest test (same pool, different group split) ----
    print("ranking (genes x samples) once for all tissue tests...", flush=True)
    ranks = rankdata(mat, axis=1)
    n_total = mat.shape[1]

    rows = []
    for t in TISSUES:
        a_idx = tissue_of_col == t
        nA = a_idx.sum()
        nB = n_total - nA
        R_A = ranks[:, a_idx].sum(axis=1)
        U = R_A - nA * (nA + 1) / 2
        mu = nA * nB / 2
        sigma = np.sqrt(nA * nB * (n_total + 1) / 12)
        z = (U - mu) / sigma
        pval = 1 - norm.cdf(z)  # one-sided: tissue > rest

        med_t = median_df[f"median_tpm_{t}"].to_numpy()
        med_rest = np.median(mat[:, ~a_idx], axis=1)
        log2fc = np.log2(med_t + 0.01) - np.log2(med_rest + 0.01)

        rows.append(pd.DataFrame({
            "gene_id": gene_id, "tissue": t, "log2fc": log2fc, "pval": pval,
        }))
        print(f"[{t}] n={nA} vs rest n={nB}, median pval={np.median(pval):.3g}", flush=True)

    enrich = pd.concat(rows, ignore_index=True)
    # global BH-FDR across all gene x tissue tests
    order = np.argsort(enrich["pval"].values)
    ranks_bh = np.empty(len(order), dtype=float)
    ranks_bh[order] = np.arange(1, len(order) + 1)
    fdr = enrich["pval"].values * len(enrich) / ranks_bh
    fdr_sorted = fdr[order]
    fdr_sorted = np.minimum.accumulate(fdr_sorted[::-1])[::-1]
    fdr_final = np.empty_like(fdr_sorted)
    fdr_final[order] = np.clip(fdr_sorted, 0, 1)
    enrich["fdr"] = fdr_final
    enrich["tissue_enriched"] = (enrich["log2fc"] >= LOG2FC_MIN) & (enrich["fdr"] < FDR_MAX)

    # gene symbols not loaded here (gct "Description" col dropped by usecols) --
    # downstream scripts join gene_id -> symbol via results/intron_universe.tsv
    enrich.to_csv(f"{OUT}/gtex_tissue_enriched_genes.tsv", sep="\t", index=False)
    print(f"wrote {OUT}/gtex_tissue_enriched_genes.tsv ({len(enrich)} rows)", flush=True)
    print(enrich.groupby("tissue")["tissue_enriched"].sum())


if __name__ == "__main__":
    sys.exit(main())
