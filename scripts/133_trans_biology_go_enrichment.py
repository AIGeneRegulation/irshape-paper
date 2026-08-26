#!/usr/bin/env python3
"""Trans-regulon biology -- ANALYSIS 3: functional coherence of each
factor's IR target gene set (SLURM CPU, LOCAL FILES ONLY, NO NETWORK).
Light compute: hypergeometric enrichment against a fixed background.

GO Biological Process only (goa_human.gaf.gz + go-basic.obo, both already
local under ir-longread-project/data/go/). No local Reactome gene-set file
exists on this cluster and none was fetched (would require a new
third-party download decision) -- GO BP is used as the functional-coherence
check and this is stated as a scope limit, not silently substituted.

BACKGROUND (agreed, per tissue): genes with median TPM>=1 in that tissue
(results/trans_biology/gtex_tissue_median_tpm.tsv) AND >=1 measurable
intron in that tissue (results/trans_biology/measurable_introns_<T>.tsv,
mapped to gene via results/intron_universe.tsv), further restricted to
genes carrying at least one GO-BP annotation (genes with zero GO
annotations can never be "enriched" for any term and would only dilute N).
Gene IDs are matched with the GENCODE version suffix stripped: intron_universe.tsv
is versioned against gencode.v44, gtex_tissue_median_tpm.tsv's gene_id comes
straight from the GTEx v8 GCT file (GENCODE v26) -- same base Ensembl ID for
>96% of genes, but a different version suffix, so a raw-string join was
collapsing the background to ~1-2% of its true size (FIXED 2026-07-31).

For each factor x tissue x direction in regulon_table.tsv: hypergeometric
test per GO-BP term (term background size >=3), BH-FDR within each
factor/tissue/direction family. Report FDR<0.05.

Writes:
  results/trans_biology/go_enrichment.tsv
  results/trans_biology/go_background_sizes.tsv (per-tissue background gene
    count, for the report)
"""
import os
import sys
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
OUT = f"{RES}/trans_biology"
GO_DIR = os.environ.get("IR_LONGREAD_ROOT", ".") + "/data/go"
TISSUES = ["CORTEX", "BLOOD", "MUSCLE", "TESTIS", "LIVER"]
MIN_TERM_BG = 3
FDR_MAX = 0.05


def load_obo(path):
    terms = {}
    cur = None
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line == "[Term]":
                cur = {}
            elif line.startswith("[") and line != "[Term]":
                cur = None
            elif cur is not None:
                if line.startswith("id: "):
                    cur["id"] = line[4:]
                elif line.startswith("name: "):
                    cur["name"] = line[6:]
                elif line.startswith("namespace: "):
                    cur["namespace"] = line[11:]
                elif line == "is_obsolete: true":
                    cur["obsolete"] = True
                elif line == "":
                    if cur.get("id") and not cur.get("obsolete"):
                        terms[cur["id"]] = cur
                    cur = None
    if cur is not None and cur.get("id") and not cur.get("obsolete"):
        terms[cur["id"]] = cur
    return terms


def load_gaf_bp(path, bp_term_ids):
    gene_to_terms = defaultdict(set)
    with pd.read_csv(path, sep="\t", comment="!", header=None, usecols=[2, 3, 4, 8],
                      names=["symbol", "qualifier", "go_id", "aspect"],
                      chunksize=500_000, low_memory=False) as reader:
        for chunk in reader:
            chunk = chunk[chunk["aspect"] == "P"]
            chunk = chunk[chunk["go_id"].isin(bp_term_ids)]
            chunk = chunk[~chunk["qualifier"].astype(str).str.startswith("NOT")]
            for sym, go_id in zip(chunk["symbol"], chunk["go_id"]):
                gene_to_terms[sym].add(go_id)
    return gene_to_terms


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
    print("loading GO OBO + GAF...", flush=True)
    obo = load_obo(f"{GO_DIR}/go-basic.obo")
    bp_terms = {tid: t["name"] for tid, t in obo.items() if t.get("namespace") == "biological_process"}
    gene_to_terms = load_gaf_bp(f"{GO_DIR}/goa_human.gaf.gz", set(bp_terms))
    print(f"GO-BP terms: {len(bp_terms)}; annotated gene symbols: {len(gene_to_terms)}", flush=True)

    intron_map = pd.read_csv(f"{RES}/intron_universe.tsv", sep="\t",
                              usecols=["intron_id", "gene", "gene_id"]).drop_duplicates("intron_id")
    # intron_universe.tsv gene_id is versioned against gencode.v44; the GTEx
    # GCT-derived gene_id in gtex_tissue_median_tpm.tsv is versioned against
    # GENCODE v26 (GTEx v8). Same base Ensembl ID, different version suffix
    # for most genes -- join on the version-stripped ID, not the raw string.
    intron_map["gene_id_base"] = intron_map["gene_id"].str.split(".").str[0]
    tpm = pd.read_csv(f"{OUT}/gtex_tissue_median_tpm.tsv", sep="\t")
    tpm["gene_id_base"] = tpm["gene_id"].str.split(".").str[0]
    regulon = pd.read_csv(f"{OUT}/regulon_table.tsv", sep="\t")

    bg_size_rows = []
    go_rows = []
    for tissue in TISSUES:
        measurable = set(pd.read_csv(f"{OUT}/measurable_introns_{tissue}.tsv", sep="\t")["intron_id"])
        measurable_genes = intron_map[intron_map["intron_id"].isin(measurable)][["gene", "gene_id_base"]].drop_duplicates()
        expr_col = f"median_tpm_{tissue}"
        expressed_gene_ids = set(tpm.loc[tpm[expr_col] >= 1.0, "gene_id_base"])
        bg_genes_df = measurable_genes[measurable_genes["gene_id_base"].isin(expressed_gene_ids)]
        background_symbols = set(bg_genes_df["gene"]) & set(gene_to_terms)
        bg_size_rows.append({"tissue": tissue, "n_measurable_genes": measurable_genes["gene"].nunique(),
                              "n_tpm_ge1": len(expressed_gene_ids),
                              "n_background_measurable_and_expressed": bg_genes_df["gene"].nunique(),
                              "n_background_with_go_annotation": len(background_symbols)})
        print(f"[{tissue}] background (measurable & TPM>=1 & GO-annotated): {len(background_symbols)} genes",
              flush=True)

        term_to_bg = defaultdict(set)
        for g in background_symbols:
            for t in gene_to_terms[g]:
                term_to_bg[t].add(g)
        term_to_bg = {t: genes for t, genes in term_to_bg.items() if len(genes) >= MIN_TERM_BG}
        N = len(background_symbols)

        sub = regulon[regulon["tissue"] == tissue]
        for (factor, direction), grp in sub.groupby(["factor", "direction"]):
            target_symbols = set(grp["target_gene"]) & background_symbols
            n = len(target_symbols)
            if n < 3:
                continue
            term_hits = Counter()
            for g in target_symbols:
                for t in gene_to_terms.get(g, ()):
                    if t in term_to_bg:
                        term_hits[t] += 1
            if not term_hits:
                continue
            terms = list(term_hits)
            k = np.array([term_hits[t] for t in terms])
            K = np.array([len(term_to_bg[t]) for t in terms])
            pvals = hypergeom.sf(k - 1, N, K, n)
            fdrs = bh_fdr(pvals)
            for t, kk, KK, p, fdr in zip(terms, k, K, pvals, fdrs):
                fold = (kk / n) / (KK / N)
                go_rows.append({
                    "factor": factor, "tissue": tissue, "direction": direction, "go_id": t,
                    "term_name": bp_terms.get(t, ""), "n_target_in_term": int(kk), "n_target": n,
                    "n_bg_in_term": int(KK), "n_bg": N, "fold_enrichment": fold, "pval": p, "fdr": fdr,
                })

    go_df = pd.DataFrame(go_rows)
    # written under a distinct name (not go_enrichment.tsv) so the prior,
    # broken-background run stays on disk for before/after comparison
    go_df.to_csv(f"{OUT}/go_enrichment_fixed.tsv", sep="\t", index=False)
    print(f"\nwrote {OUT}/go_enrichment_fixed.tsv ({len(go_df)} rows tested, "
          f"{(go_df['fdr'] < FDR_MAX).sum() if len(go_df) else 0} FDR<{FDR_MAX})")

    pd.DataFrame(bg_size_rows).to_csv(f"{OUT}/go_background_sizes.tsv", sep="\t", index=False)
    print(f"wrote {OUT}/go_background_sizes.tsv")


if __name__ == "__main__":
    sys.exit(main())
