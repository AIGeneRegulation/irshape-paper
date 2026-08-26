#!/usr/bin/env python3
"""Trans-regulon biology -- ANALYSIS 1: factor -> IR regulon resource
(local, read-heavy / light compute -- joins only).

For each factor in each tissue (all factors scored in that tissue's
master_table, from scripts/129), define its IR target set as the top 200
introns by |activity-IR correlation| (script 129's per-intron r), map
introns to genes via results/intron_universe.tsv, and tag each with a
direction (sign of r): positive r = activity promotes retention,
negative r = activity represses retention.

Writes:
  results/trans_biology/regulon_table.tsv (factor, tissue, direction,
    target_gene, gene_id, intron_id, r)
  results/trans_biology/regulon_summary.tsv (factor, tissue, n_targets,
    n_unique_genes, n_pos, n_neg) -- one row per factor x tissue, for the
    report and for Analysis 2/3/4 to know which factor x tissue pairs have
    a defined regulon.
"""
import os
import sys

import pandas as pd

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
OUT = f"{RES}/trans_biology"
TISSUES = ["CORTEX", "BLOOD", "MUSCLE", "TESTIS", "LIVER"]
TOP_N = 200


def main():
    intron_map = pd.read_csv(f"{RES}/intron_universe.tsv", sep="\t",
                              usecols=["intron_id", "gene", "gene_id"])
    intron_map = intron_map.drop_duplicates("intron_id").set_index("intron_id")

    regulon_frames = []
    summary_rows = []
    for tissue in TISSUES:
        corr = pd.read_parquet(f"{OUT}/factor_intron_r_{tissue}.parquet")
        corr["abs_r"] = corr["r"].abs()
        corr = corr.join(intron_map, on="intron_id")
        n_unmapped = corr["gene"].isna().sum()
        if n_unmapped:
            print(f"[{tissue}] {n_unmapped}/{len(corr)} intron rows unmapped to a gene (dropped)",
                  flush=True)
        corr = corr.dropna(subset=["gene"])

        top = (corr.sort_values("abs_r", ascending=False)
                    .groupby("factor", sort=False)
                    .head(TOP_N)
                    .copy())
        top["tissue"] = tissue
        top["direction"] = top["r"].apply(lambda x: "promotes_retention" if x > 0 else "represses")
        top = top.rename(columns={"gene": "target_gene"})
        regulon_frames.append(top[["factor", "tissue", "direction", "target_gene", "gene_id",
                                    "intron_id", "r"]])

        for factor, sub in top.groupby("factor"):
            summary_rows.append({
                "factor": factor, "tissue": tissue, "n_targets": len(sub),
                "n_unique_genes": sub["target_gene"].nunique(),
                "n_pos": (sub["r"] > 0).sum(), "n_neg": (sub["r"] < 0).sum(),
            })
        print(f"[{tissue}] {top['factor'].nunique()} factors, {len(top)} target rows", flush=True)

    regulon = pd.concat(regulon_frames, ignore_index=True)
    regulon.to_csv(f"{OUT}/regulon_table.tsv", sep="\t", index=False)
    print(f"\nwrote {OUT}/regulon_table.tsv ({len(regulon)} rows)")

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(f"{OUT}/regulon_summary.tsv", sep="\t", index=False)
    print(f"wrote {OUT}/regulon_summary.tsv ({len(summary)} rows)")


if __name__ == "__main__":
    sys.exit(main())
