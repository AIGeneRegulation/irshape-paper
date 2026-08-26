#!/usr/bin/env python3
import os
"""READ-ONLY export of the two inputs that reproduce go_enrichment_fixed.tsv
(script 133's fixed run): a gene-to-GO-BP mapping and per-tissue background
gene lists. Does NOT recompute enrichment -- it re-derives exactly the
background/GO join logic from 133_trans_biology_go_enrichment.py and adds
identifier-convention verification plus a one-row Fisher reproduction check.

Writes:
  results/trans_biology/go_bp_mapping.tsv
  results/trans_biology/go_background_genes.tsv
  results/trans_biology/go_export_verification.txt  (report of all checks)
"""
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
GATE = {"BLOOD": 5134, "CORTEX": 7400, "LIVER": 6101, "MUSCLE": 6082, "TESTIS": 9497}

report = []


def log(msg):
    print(msg, flush=True)
    report.append(msg)


# ---- exact copies of script 133's loaders ----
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
    log("=== GO enrichment input export / verification ===")
    log("loading GO OBO + GAF (identical logic to script 133)...")
    obo = load_obo(f"{GO_DIR}/go-basic.obo")
    bp_terms = {tid: t["name"] for tid, t in obo.items() if t.get("namespace") == "biological_process"}
    gene_to_terms = load_gaf_bp(f"{GO_DIR}/goa_human.gaf.gz", set(bp_terms))
    log(f"GO-BP terms: {len(bp_terms)}; annotated gene symbols (GAF convention): {len(gene_to_terms)}")

    intron_map = pd.read_csv(f"{RES}/intron_universe.tsv", sep="\t",
                              usecols=["intron_id", "gene", "gene_id"]).drop_duplicates("intron_id")
    intron_map["gene_id_base"] = intron_map["gene_id"].str.split(".").str[0]
    tpm = pd.read_csv(f"{OUT}/gtex_tissue_median_tpm.tsv", sep="\t")
    tpm["gene_id_base"] = tpm["gene_id"].str.split(".").str[0]
    regulon = pd.read_csv(f"{OUT}/regulon_table.tsv", sep="\t")
    regulon["gene_id_base"] = regulon["gene_id"].str.split(".").str[0]

    # ---- identifier convention report ----
    log("\n--- identifier convention check ---")
    log(f"regulon_table.tsv gene_id sample: {regulon['gene_id'].iloc[0]} (versioned ENSG, gencode v44)")
    log(f"regulon_table.tsv target_gene sample: {regulon['target_gene'].iloc[0]} (gene symbol)")
    log(f"intron_universe.tsv gene_id sample: {intron_map['gene_id'].iloc[0]} (versioned ENSG, gencode v44)")
    log(f"GAF symbol sample: {next(iter(gene_to_terms))!r} (gene symbol, GOA convention)")

    # symbol<->gene_id_base ambiguity check on the intron_map universe
    pairs = intron_map[["gene", "gene_id_base"]].drop_duplicates()
    sym_counts = pairs.groupby("gene")["gene_id_base"].nunique()
    gid_counts = pairs.groupby("gene_id_base")["gene"].nunique()
    ambiguous_syms = sym_counts[sym_counts > 1]
    ambiguous_gids = gid_counts[gid_counts > 1]
    log(f"intron_universe.tsv symbol<->gene_id_base pairs: {len(pairs)}")
    log(f"symbols mapping to >1 gene_id_base: {len(ambiguous_syms)} / {len(sym_counts)}")
    log(f"gene_id_base mapping to >1 symbol: {len(ambiguous_gids)} / {len(gid_counts)}")

    # does regulon_table's own (target_gene, gene_id_base) agree with intron_map's?
    reg_pairs = regulon[["target_gene", "gene_id_base"]].drop_duplicates()
    merged_check = reg_pairs.merge(pairs, left_on="target_gene", right_on="gene", how="left",
                                    suffixes=("_reg", "_im"))
    mismatch = merged_check[merged_check["gene_id_base_reg"] != merged_check["gene_id_base_im"]]
    log(f"regulon_table (target_gene,gene_id_base) pairs disagreeing with intron_universe.tsv: "
        f"{len(mismatch)} / {len(reg_pairs)}")

    # build a clean symbol -> gene_id_base map for genes with NO ambiguity (used for export)
    unambig_pairs = pairs[~pairs["gene"].isin(ambiguous_syms.index)]
    symbol_to_gid = dict(zip(unambig_pairs["gene"], unambig_pairs["gene_id_base"]))
    if len(ambiguous_syms):
        log(f"NOTE: {len(ambiguous_syms)} ambiguous symbols excluded from symbol->gene_id map "
            f"(no single gene_id to assign): {list(ambiguous_syms.index)[:10]}")

    # ---- KEY FINDING: reproduce script 133's ACTUAL join key ----
    # Script 133 builds background_symbols and gene_to_terms keyed by SYMBOL, and
    # matches regulon's target_gene (symbol) against background_symbols -- the
    # version-stripped gene_id join is used ONLY upstream, to intersect
    # intron_universe (gencode v44) with the GTEx v8 GCT table (gencode v26) and
    # obtain the TPM-filtered gene set. The actual background/GO/regulon match is
    # by gene SYMBOL, not by gene_id. Exported files below carry BOTH the gene_id
    # (via this project's intron_universe-derived, unambiguous symbol->gene_id_base
    # map) and are verified to join correctly to regulon_table.tsv's own gene_id.
    log("\n--- reproducing script 133 background/GO logic per tissue ---")

    bg_rows = []
    all_gene_ids_with_go = set()
    gate_pass = True
    tissue_bg_symbols = {}
    for tissue in TISSUES:
        measurable = set(pd.read_csv(f"{OUT}/measurable_introns_{tissue}.tsv", sep="\t")["intron_id"])
        measurable_genes = intron_map[intron_map["intron_id"].isin(measurable)][["gene", "gene_id_base"]].drop_duplicates()
        expr_col = f"median_tpm_{tissue}"
        expressed_gene_ids = set(tpm.loc[tpm[expr_col] >= 1.0, "gene_id_base"])
        bg_genes_df = measurable_genes[measurable_genes["gene_id_base"].isin(expressed_gene_ids)]
        background_symbols = set(bg_genes_df["gene"]) & set(gene_to_terms)
        n = len(background_symbols)
        ok = (n == GATE[tissue])
        gate_pass &= ok
        log(f"[{tissue}] n_background_with_go_annotation reproduced = {n}, gate = {GATE[tissue]}, "
            f"{'PASS' if ok else 'FAIL'}")
        tissue_bg_symbols[tissue] = background_symbols

        for sym in sorted(background_symbols):
            gid = symbol_to_gid.get(sym)
            if gid is None:
                # fall back: unique gene_id_base for this symbol within this tissue's
                # measurable_genes table (still unambiguous in practice; only used if
                # the global map dropped it for ambiguity elsewhere)
                cand = bg_genes_df.loc[bg_genes_df["gene"] == sym, "gene_id_base"].unique()
                gid = cand[0] if len(cand) == 1 else None
            if gid is None:
                continue
            bg_rows.append({"tissue": tissue, "gene_id": gid})
            all_gene_ids_with_go.add(gid)

    if not gate_pass:
        log("\nGATE FAILED -- not writing output files. Stopping.")
        with open(f"{OUT}/go_export_verification.txt", "w") as fh:
            fh.write("\n".join(report) + "\n")
        sys.exit(1)

    bg_df = pd.DataFrame(bg_rows).drop_duplicates()
    for tissue in TISSUES:
        n_written = (bg_df["tissue"] == tissue).sum()
        n_expected = GATE[tissue]
        log(f"[{tissue}] rows written to go_background_genes.tsv: {n_written} "
            f"(expected {n_expected}) {'OK' if n_written == n_expected else 'MISMATCH -- gene_id collision or drop'}")
        if n_written != n_expected:
            gate_pass = False

    if not gate_pass:
        log("\nPost-mapping row count no longer matches gate after symbol->gene_id translation. "
            "Stopping without writing files.")
        with open(f"{OUT}/go_export_verification.txt", "w") as fh:
            fh.write("\n".join(report) + "\n")
        sys.exit(1)

    # ---- File 1: gene_id, go_id, term_name (BP only), restricted to genes in
    # the intron_universe id space (the only genes that can ever enter a
    # background/regulon join) ----
    map_rows = []
    for sym, gids in gene_to_terms.items():
        gid = symbol_to_gid.get(sym)
        if gid is None:
            continue
        for go_id in gids:
            map_rows.append({"gene_id": gid, "go_id": go_id, "term_name": bp_terms.get(go_id, "")})
    map_df = pd.DataFrame(map_rows).drop_duplicates(subset=["gene_id", "go_id"])
    log(f"\nFile 1 (go_bp_mapping.tsv): {len(map_df)} gene-GO_BP pairs, "
        f"{map_df['gene_id'].nunique()} unique genes")

    # ---- join-fraction diagnostics vs regulon_table.tsv ----
    log("\n--- regulon_table.tsv join fractions ---")
    regulon_gids = set(regulon["gene_id_base"])
    map_gids = set(map_df["gene_id"])
    bg_gids = set(bg_df["gene_id"])
    frac_map = len(regulon_gids & map_gids) / len(regulon_gids)
    frac_bg = len(regulon_gids & bg_gids) / len(regulon_gids)
    log(f"fraction of regulon_table.tsv unique gene_ids (version-stripped) present in File 1 (GO mapping): {frac_map:.4f}")
    log(f"fraction of regulon_table.tsv unique gene_ids (version-stripped) present in File 2 (any tissue background): {frac_bg:.4f}")

    # direction that matters: every regulon row that WAS actually testable in the
    # fixed run (i.e. target_gene in that tissue's background_symbols) must have
    # a background entry under gene_id convention too
    testable_rows = 0
    testable_covered = 0
    for tissue in TISSUES:
        sub = regulon[regulon["tissue"] == tissue]
        bgsym = tissue_bg_symbols[tissue]
        bg_ids_here = set(bg_df.loc[bg_df["tissue"] == tissue, "gene_id"])
        is_testable = sub["target_gene"].isin(bgsym)
        testable_rows += is_testable.sum()
        testable_covered += (is_testable & sub["gene_id_base"].isin(bg_ids_here)).sum()
    log(f"regulon rows that WERE testable (target_gene in tissue background) also covered by "
        f"File 2 under gene_id: {testable_covered} / {testable_rows} "
        f"({'FULL COVERAGE' if testable_covered == testable_rows else 'GAP -- see below'})")

    # ---- reproduction check: pick a significant row and recompute via Fisher ----
    log("\n--- reproduction check against go_enrichment_fixed.tsv ---")
    fixed = pd.read_csv(f"{OUT}/go_enrichment_fixed.tsv", sep="\t")
    sig = fixed[(fixed["fdr"] < 0.05)]
    target_row = None
    for _, r in sig.iterrows():
        if r["factor"] in ("NOVA1", "DDX21"):
            target_row = r
            break
    if target_row is None:
        target_row = sig.iloc[0]
    factor, tissue, direction, go_id = (target_row["factor"], target_row["tissue"],
                                         target_row["direction"], target_row["go_id"])
    log(f"picked row: factor={factor} tissue={tissue} direction={direction} go_id={go_id} "
        f"term={target_row['term_name']}")

    bgsym = tissue_bg_symbols[tissue]
    bg_ids_here = bg_df.loc[bg_df["tissue"] == tissue, "gene_id"]
    N = len(bg_ids_here)
    term_to_bg_ids = set(map_df.loc[map_df["go_id"] == go_id, "gene_id"]) & set(bg_ids_here)
    K = len(term_to_bg_ids)

    sub = regulon[(regulon["tissue"] == tissue) & (regulon["factor"] == factor) & (regulon["direction"] == direction)]
    target_ids = set(sub["gene_id_base"]) & set(bg_ids_here)
    n = len(target_ids)
    k = len(target_ids & term_to_bg_ids)
    p = hypergeom.sf(k - 1, N, K, n) if n and K else float("nan")
    fold = (k / n) / (K / N) if n and K else float("nan")

    log(f"reproduced: n_target_in_term={k} (orig {target_row['n_target_in_term']}), "
        f"n_target={n} (orig {target_row['n_target']}), n_bg_in_term={K} (orig {target_row['n_bg_in_term']}), "
        f"n_bg={N} (orig {target_row['n_bg']}), fold_enrichment={fold:.6f} (orig {target_row['fold_enrichment']:.6f}), "
        f"pval={p:.6g} (orig {target_row['pval']:.6g})")

    reproduces = (k == target_row["n_target_in_term"] and n == target_row["n_target"] and
                  K == target_row["n_bg_in_term"] and N == target_row["n_bg"] and
                  np.isclose(fold, target_row["fold_enrichment"], rtol=1e-6) and
                  np.isclose(p, target_row["pval"], rtol=1e-6))
    log(f"REPRODUCTION: {'PASS' if reproduces else 'FAIL'}")

    if not reproduces:
        log("\nReproduction FAILED -- not writing output files (per task instructions).")
        with open(f"{OUT}/go_export_verification.txt", "w") as fh:
            fh.write("\n".join(report) + "\n")
        sys.exit(1)

    # ---- all gates passed: write files ----
    map_df = map_df.sort_values(["gene_id", "go_id"]).reset_index(drop=True)
    bg_df = bg_df.sort_values(["tissue", "gene_id"]).reset_index(drop=True)
    map_df.to_csv(f"{OUT}/go_bp_mapping.tsv", sep="\t", index=False)
    bg_df.to_csv(f"{OUT}/go_background_genes.tsv", sep="\t", index=False)
    log(f"\nWrote {OUT}/go_bp_mapping.tsv ({len(map_df)} rows)")
    log(f"Wrote {OUT}/go_background_genes.tsv ({len(bg_df)} rows)")
    log("gene_id convention used in both files: version-stripped Ensembl gene ID "
        "(e.g. ENSG00000186092), matching regulon_table.tsv's gene_id column with "
        "the GENCODE version suffix stripped.")

    with open(f"{OUT}/go_export_verification.txt", "w") as fh:
        fh.write("\n".join(report) + "\n")
    log(f"\nWrote {OUT}/go_export_verification.txt")


if __name__ == "__main__":
    sys.exit(main())
