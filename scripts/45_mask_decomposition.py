#!/usr/bin/env python3
"""MASK Part 1 (SLURM, local files only) -- decompose WHY masked bases are masked, for
every pooled-RETENTION intron that is shape-unfittable due to MASKING (not shortness) at
the LENIENT operating point (results/shape_shortread_metrics_pooled_sweep.tsv).

Mask currently in irlib.py, verified: mask_intron()/mask_introns_sorted() -- the CORRECTED
mask, subtracts ONLY other-gene exon overlap; same-gene alt-isoform exons are never
subtracted on their own. This is the fix put in after the CORRECTED mask replaced an
earlier over-aggressive one that had destroyed the CLK1 intron-4 signal by subtracting
same-gene exons (Part A history). Confirmed by reading the current docstrings/code before
running anything here.

Categories (irlib.mask_categories_sorted, added for this investigation):
  OTHER_GENE        : masked base, no same-gene exon here, other-gene is not snoRNA/miRNA
                       -- legitimately excluded material from an unrelated gene
  SAME_GENE_OVERLAP  : masked base that ALSO overlaps a same-gene alt-isoform exon --
                       the current mask still excludes it because a DIFFERENT gene's exon
                       independently overlaps the same base (nested/overlapping loci);
                       candidate over-masking
  SNORNA_MIRNA_HOST   : masked base whose masking other-gene exon belongs to a snoRNA/miRNA
                       gene (priority over SAME_GENE_OVERLAP if both apply)
  (low-mappability/repeat, "other"): the current mask has NO mappability/repeat component
                       at all -- it is purely GTF-exon-overlap-driven, so this category is
                       structurally empty here; verified, not assumed (see printed check).

Output: results/mask_decomposition.tsv
"""
import os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import irlib

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"

print("mask in use (confirm CORRECTED mask, not the over-aggressive same-gene-subtracting one):")
for l in irlib.mask_intron.__doc__.strip().splitlines():
    print("  " + l.strip())

# ---- 1. target set: MASK_HEAVY-unfittable pooled RETENTION at LENIENT ----
target = {}
with open(f"{RES}/shape_shortread_metrics_pooled_sweep.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        if f[ci["setting"]] != "LENIENT" or f[ci["pooled_cls"]] != "RETENTION":
            continue
        if f[ci["insufficient_bins"]] != "True" or int(f[ci["n_bins"]]) == 0:
            continue   # only MASK_HEAVY (n_bins>0 but too few valid), not SHORT
        target[f[ci["intron_id"]]] = f[ci["gene"]]
print(f"\ntarget: {len(target)} MASK_HEAVY-unfittable pooled-RETENTION introns", flush=True)

# ---- 2. coordinates + gene_id ----
coords = {}
with open(f"{RES}/shape_longread_labels_pooled.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        iid = f[ci["intron_id"]]
        if iid in target:
            coords[iid] = (f[ci["chrom"]], int(f[ci["start"]]), int(f[ci["end"]]), f[ci["strand"]])

spans = irlib.gene_spans(want_genes=set(target.values()))
gene_id_of = {iid: spans.get(gene, (None,)*5)[4] for iid, gene in target.items()}
missing_gid = sum(1 for v in gene_id_of.values() if v is None)
print(f"gene_id resolved for {len(gene_id_of) - missing_gid}/{len(target)} target introns "
      f"({missing_gid} missing, dropped)", flush=True)

# ---- 3. exon index + smallRNA gene_id set ----
print("building exon index...", flush=True)
exidx = irlib.exon_index()
smallrna_spans = irlib.gene_type_spans(want_types={"snoRNA", "miRNA"})
smallrna_gene_ids = {gid for lst in smallrna_spans.values() for (s, e, gid) in lst}
print(f"snoRNA/miRNA gene_ids: {len(smallrna_gene_ids)}", flush=True)

# ---- 4. per-chrom sweep ----
by_chrom = defaultdict(list)
for iid, (chrom, istart, iend, strand) in coords.items():
    gid = gene_id_of.get(iid)
    if gid is None:
        continue
    by_chrom[chrom].append((iid, istart, iend, gid))

cat_of = {}
for chrom, items in by_chrom.items():
    items.sort(key=lambda t: t[1])
    cat_of.update(irlib.mask_categories_sorted(items, exidx.get(chrom, []), smallrna_gene_ids))
print(f"categorized {len(cat_of)} introns", flush=True)

# ---- 5. aggregate + write ----
out = open(f"{RES}/mask_decomposition.tsv", "w")
out.write("intron_id\tgene\tlength\tn_free\tn_other_gene\tn_same_gene_overlap\t"
          "n_snorna_mirna_host\tn_unexplained\tprimary_masked_reason\t"
          "frac_masked_other_gene\tfrac_masked_same_gene_overlap\tfrac_masked_snorna_mirna\n")

tot_other = tot_same = tot_small = tot_unexplained = tot_masked = 0
primary_counts = defaultdict(int)
for iid, cat in cat_of.items():
    gene = target[iid]
    L = len(cat)
    n_free = int((cat == 0).sum())
    n_other = int((cat == 1).sum())
    n_same = int((cat == 2).sum())
    n_small = int((cat == 3).sum())
    n_masked = n_other + n_same + n_small
    n_unexplained = L - n_free - n_masked   # sanity check; should be 0 always
    counts = {"OTHER_GENE": n_other, "SAME_GENE_OVERLAP": n_same, "SNORNA_MIRNA_HOST": n_small}
    primary = max(counts, key=counts.get) if n_masked > 0 else "NONE"
    if n_masked > 0:
        primary_counts[primary] += 1
    fo = n_other / n_masked if n_masked else float("nan")
    fs = n_same / n_masked if n_masked else float("nan")
    fsm = n_small / n_masked if n_masked else float("nan")
    out.write(f"{iid}\t{gene}\t{L}\t{n_free}\t{n_other}\t{n_same}\t{n_small}\t{n_unexplained}\t"
              f"{primary}\t{fo:.4f}\t{fs:.4f}\t{fsm:.4f}\n")
    tot_other += n_other; tot_same += n_same; tot_small += n_small
    tot_unexplained += n_unexplained; tot_masked += n_masked
out.close()

print(f"\n=== aggregate (all {len(cat_of)} target introns pooled) ===")
print(f"  total masked bases: {tot_masked}")
print(f"    OTHER_GENE:         {tot_other:8d} ({100*tot_other/tot_masked:.1f}%)")
print(f"    SAME_GENE_OVERLAP:  {tot_same:8d} ({100*tot_same/tot_masked:.1f}%)  <- candidate over-masking")
print(f"    SNORNA_MIRNA_HOST:  {tot_small:8d} ({100*tot_small/tot_masked:.1f}%)")
print(f"  unexplained (should be exactly 0 -- current mask has no mappability/repeat "
      f"component, verifying): {tot_unexplained}")
print(f"\n=== per-intron PRIMARY masked reason (n={len(cat_of)} introns) ===")
for k in ["OTHER_GENE", "SAME_GENE_OVERLAP", "SNORNA_MIRNA_HOST", "NONE"]:
    n = primary_counts.get(k, 0)
    print(f"  {k:20s} {n:5d} ({100*n/len(cat_of):.1f}%)")
print("\ndone: wrote results/mask_decomposition.tsv", flush=True)
