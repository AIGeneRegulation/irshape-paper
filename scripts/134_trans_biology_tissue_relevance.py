#!/usr/bin/env python3
"""Trans-regulon biology -- ANALYSIS 4: tissue relevance of the surviving
factors' IR targets (SLURM CPU, LOCAL FILES ONLY, NO NETWORK). Light
compute: set joins + Fisher exact tests.

Per tissue T: are the IR target genes of T's surviving factors
(|mean_r|>=0.1 in results/subregion_rerun/factor_group_association_5tissue.tsv,
both directions pooled) enriched for T's GTEx tissue-ENRICHED genes
(results/trans_biology/gtex_tissue_enriched_genes.tsv, tissue_enriched==True,
i.e. log2FC>=2 and BH-FDR<0.05 vs the other 4 tissues), against the AGREED
background (median TPM>=1 in T AND >=1 measurable intron in T)? Fisher
exact, one-sided by construction of the OR direction reported.

Then the 5x5 matrix: for target-tissue T, test against EACH of the 5
tissues' enriched-gene sets (not just T's own), using T's background
throughout a row -- this is the key test of whether T's factors preferentially
recover T-relevant biology specifically, vs any tissue's biology generically.

Gene IDs are matched with the GENCODE version suffix stripped: intron_universe.tsv
is versioned against gencode.v44, while gene_id in the GTEx-derived TPM/enrichment
tables comes from the GTEx v8 GCT file (GENCODE v26). A raw-string join on the
versioned ID was collapsing the background and the enriched-gene sets to ~1-2%
of their true size (FIXED 2026-07-31).

Writes:
  results/trans_biology/tissue_relevance_matrix.tsv (long: target_tissue,
    geneset_tissue, odds_ratio, pval, fdr, n_target, n_geneset_in_bg, n_bg)
  results/trans_biology/tissue_relevance_matrix_OR.tsv (wide, OR only, for
    quick reading)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
OUT = f"{RES}/trans_biology"
TISSUES = ["CORTEX", "BLOOD", "MUSCLE", "TESTIS", "LIVER"]
SURVIVOR_R = 0.1


def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.arange(1, n + 1)
    fdr = p * n / ranks
    fdr_sorted = np.minimum.accumulate(fdr[order][::-1])[::-1]
    out = np.empty(n, dtype=float)
    out[order] = np.clip(fdr_sorted, 0, 1)
    return out


def main():
    assoc = pd.read_csv(f"{RES}/subregion_rerun/factor_group_association_5tissue.tsv", sep="\t")
    survivors = assoc[assoc["mean_r"].abs() >= SURVIVOR_R]
    regulon = pd.read_csv(f"{OUT}/regulon_table.tsv", sep="\t")
    intron_map = pd.read_csv(f"{RES}/intron_universe.tsv", sep="\t",
                              usecols=["intron_id", "gene", "gene_id"]).drop_duplicates("intron_id")
    # intron_universe.tsv gene_id is versioned against gencode.v44; gene_id in
    # gtex_tissue_median_tpm.tsv / gtex_tissue_enriched_genes.tsv comes from the
    # GTEx v8 GCT file (GENCODE v26). Same base Ensembl ID, different version
    # suffix for most genes -- join on the version-stripped ID, not the raw string.
    intron_map["gene_id_base"] = intron_map["gene_id"].str.split(".").str[0]
    tpm = pd.read_csv(f"{OUT}/gtex_tissue_median_tpm.tsv", sep="\t")
    tpm["gene_id_base"] = tpm["gene_id"].str.split(".").str[0]
    enriched = pd.read_csv(f"{OUT}/gtex_tissue_enriched_genes.tsv", sep="\t")
    enriched["gene_id_base"] = enriched["gene_id"].str.split(".").str[0]
    gene_id_to_symbol = intron_map.drop_duplicates("gene_id_base").set_index("gene_id_base")["gene"]

    # target gene set per tissue: union across that tissue's surviving factors, both directions
    target_genes_by_tissue = {}
    for tissue in TISSUES:
        surv_factors = set(survivors.loc[survivors["group"] == tissue, "factor"])
        sub = regulon[(regulon["tissue"] == tissue) & (regulon["factor"].isin(surv_factors))]
        target_genes_by_tissue[tissue] = set(sub["target_gene"])
        print(f"[{tissue}] {len(surv_factors)} surviving factors -> {len(target_genes_by_tissue[tissue])} "
              f"unique target genes", flush=True)

    # tissue-enriched gene symbol sets
    enriched_symbols_by_tissue = {}
    for tissue in TISSUES:
        gids = set(enriched.loc[(enriched["tissue"] == tissue) & (enriched["tissue_enriched"]), "gene_id_base"])
        syms = set(gene_id_to_symbol.reindex(list(gids)).dropna())
        enriched_symbols_by_tissue[tissue] = syms
        print(f"[{tissue}] {len(gids)} tissue-enriched genes -> {len(syms)} mapped to a symbol "
              f"with intron annotation", flush=True)

    rows = []
    for t_target in TISSUES:
        measurable = set(pd.read_csv(f"{OUT}/measurable_introns_{t_target}.tsv", sep="\t")["intron_id"])
        measurable_genes = intron_map[intron_map["intron_id"].isin(measurable)][["gene", "gene_id_base"]].drop_duplicates()
        expr_col = f"median_tpm_{t_target}"
        expressed_gene_ids = set(tpm.loc[tpm[expr_col] >= 1.0, "gene_id_base"])
        background = set(measurable_genes.loc[measurable_genes["gene_id_base"].isin(expressed_gene_ids), "gene"])

        target = target_genes_by_tissue[t_target] & background
        for t_geneset in TISSUES:
            geneset = enriched_symbols_by_tissue[t_geneset] & background
            a = len(target & geneset)
            b = len(target) - a
            c = len(geneset) - a
            d = len(background) - a - b - c
            if a + b == 0 or c + d == 0 or a + c == 0:
                odds, p = float("nan"), float("nan")
            else:
                odds, p = fisher_exact([[a, b], [c, d]])
            rows.append({
                "target_tissue": t_target, "geneset_tissue": t_geneset, "odds_ratio": odds, "pval": p,
                "n_target": len(target), "n_geneset_in_bg": len(geneset), "n_overlap": a, "n_bg": len(background),
            })

    df = pd.DataFrame(rows)
    df["fdr"] = bh_fdr(df["pval"].fillna(1.0))
    df.to_csv(f"{OUT}/tissue_relevance_matrix.tsv", sep="\t", index=False)
    print(f"\nwrote {OUT}/tissue_relevance_matrix.tsv ({len(df)} rows)")

    wide_or = df.pivot(index="target_tissue", columns="geneset_tissue", values="odds_ratio").reindex(
        index=TISSUES, columns=TISSUES)
    wide_or.to_csv(f"{OUT}/tissue_relevance_matrix_OR.tsv", sep="\t")
    print(f"wrote {OUT}/tissue_relevance_matrix_OR.tsv")
    print(wide_or)


if __name__ == "__main__":
    sys.exit(main())
