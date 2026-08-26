#!/usr/bin/env python3
"""STEP 3-redo, part 0 (SLURM CPU, LOCAL FILES ONLY, NO NETWORK) -- common
genome-wide intron universe for all three fate axes.

Universe = ALL gencode.v44 PROTEIN-CODING genes' best-transcript (MANE_Select
> Ensembl_canonical > longest) introns -- NOT a curated/coverage-picked gene
panel. Every axis (3A/3B/3C) is computed over exactly this intron set so a
given intron can carry all three measurements.

Mask: CORRECTED (irlib.mask_introns_sorted -- a genome-scale two-pointer
sweep; irlib.mask_intron() itself rescans from index 0 per call, which is
too slow at ~150k introns). Subtracts only OTHER-gene exons; same-gene
alt-isoform exons are kept.

Small-RNA host flag: gencode.v44 already carries snoRNA/miRNA as separate
gene_type records (942 snoRNA + 1879 miRNA gene records) -- these are
frequently nested inside a host gene's intron. No external small-RNA
annotation download needed; irlib.gene_type_spans() reads it straight out of
the same GTF. host_ncRNA = intron overlaps >=1 snoRNA or miRNA gene record.

Writes:
  results/intron_universe.tsv          (intron_id, gene, gene_id, chrom,
                                         start, end, strand, host_ncRNA)
  data/processed/universe_masked.bed   (name=I|intron_id, reused by 3A/3B/3C)
  data/processed/universe_flank.bed    (name=F|intron_id, reused by 3A/3B/3C)
"""
import os, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(__file__))
import irlib

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
PROC = f"{ROOT}/data/processed"
os.makedirs(PROC, exist_ok=True)

# -----------------------------------------------------------------------
# protein-coding gene set (transcript_introns/transcript_exons don't filter
# by biotype themselves, so scope them via want_genes)
# -----------------------------------------------------------------------
print("scanning GTF for protein-coding gene names...", flush=True)
protein_coding = set()
with open(irlib.GTF) as fh:
    for line in fh:
        if line.startswith("#"):
            continue
        f = line.split("\t")
        if f[2] != "gene":
            continue
        if irlib._attr(f[8], "gene_type") == "protein_coding":
            protein_coding.add(irlib._attr(f[8], "gene_name"))
print(f"protein-coding genes: {len(protein_coding)}", flush=True)

print("selecting best transcript + introns per gene...", flush=True)
introns_by_gene = irlib.transcript_introns(want_genes=protein_coding)
print(f"genes with >=1 intron: {len(introns_by_gene)}", flush=True)

print("selecting best transcript + exon list per gene (for flanks)...", flush=True)
txdata = irlib.transcript_exons(want_genes=protein_coding)

print("building genome-wide exon index (ALL genes, for other-gene mask)...", flush=True)
exidx = irlib.exon_index()
n_exons = sum(len(v) for v in exidx.values())
print(f"exon index: {n_exons} exons across {len(exidx)} chromosomes/scaffolds", flush=True)

print("building snoRNA/miRNA gene-span index...", flush=True)
smallrna = irlib.gene_type_spans(want_types={"snoRNA", "miRNA"})
n_smallrna = sum(len(v) for v in smallrna.values())
print(f"snoRNA/miRNA gene records: {n_smallrna}", flush=True)

# -----------------------------------------------------------------------
# assemble intron list + flank exons, grouped by chrom
# -----------------------------------------------------------------------
by_chrom = defaultdict(list)   # chrom -> [(iid, istart, iend, own_gid)]
meta = {}                       # iid -> (gene, gene_id, chrom, istart, iend, strand)
flank_of = {}                   # iid -> [(chrom,bs,be,len)]

for gene, ints in introns_by_gene.items():
    gdat = txdata.get(gene)
    if not gdat:
        continue
    _, strand, exons, gid = gdat
    for (chrom, istart, iend, strand2, idx) in ints:
        iid = f"{gene}:i{idx}:{istart}-{iend}"
        by_chrom[chrom].append((iid, istart, iend, gid))
        meta[iid] = (gene, gid, chrom, istart, iend, strand2)
        for k in range(len(exons) - 1):
            tx_istart = exons[k][1] + 1
            tx_iend = exons[k + 1][0] - 1
            if tx_istart == istart and tx_iend == iend:
                for (xs, xe) in [exons[k], exons[k + 1]]:
                    bbs, bbe = xs - 1, xe
                    flank_of.setdefault(iid, []).append((chrom, bbs, bbe, bbe - bbs))
                break

n_introns = sum(len(v) for v in by_chrom.values())
print(f"total introns: {n_introns} across {len(by_chrom)} chromosomes/scaffolds", flush=True)

# -----------------------------------------------------------------------
# per-chromosome two-pointer mask sweep + small-RNA-host overlap sweep
# -----------------------------------------------------------------------
sub_of = {}       # iid -> [(chrom,bs,be,len)] masked sub-intervals
host_ncrna = {}   # iid -> bool

for chrom, items in by_chrom.items():
    items.sort(key=lambda t: t[1])   # sort by istart
    masked = irlib.mask_introns_sorted(items, exidx.get(chrom, []))
    for iid, parts in masked.items():
        for (s, e) in parts:
            sub_of.setdefault(iid, []).append((chrom, s - 1, e, e - (s - 1)))
    hits = irlib.overlaps_any_sorted(items, smallrna.get(chrom, []))
    host_ncrna.update(hits)
    print(f"  {chrom}: {len(items)} introns masked, "
          f"{sum(1 for v in hits.values() if v)} snoRNA/miRNA-host", flush=True)

# -----------------------------------------------------------------------
# write outputs
# -----------------------------------------------------------------------
with open(f"{RES}/intron_universe.tsv", "w") as o:
    o.write("intron_id\tgene\tgene_id\tchrom\tstart\tend\tstrand\thost_ncRNA\n")
    for iid, (gene, gid, chrom, istart, iend, strand) in sorted(
            meta.items(), key=lambda kv: (kv[1][2], kv[1][3])):
        o.write(f"{iid}\t{gene}\t{gid}\t{chrom}\t{istart}\t{iend}\t{strand}\t"
                f"{host_ncrna.get(iid, False)}\n")
print(f"wrote {len(meta)} rows -> {RES}/intron_universe.tsv", flush=True)

bed_rows_i, bed_rows_f = [], []
for iid, parts in sub_of.items():
    for (chrom, bs, be, ln) in parts:
        bed_rows_i.append((chrom, bs, be, f"I|{iid}"))
for iid, parts in flank_of.items():
    for (chrom, bs, be, ln) in parts:
        bed_rows_f.append((chrom, bs, be, f"F|{iid}"))
bed_rows_i.sort(key=lambda r: (r[0], r[1]))
bed_rows_f.sort(key=lambda r: (r[0], r[1]))

with open(f"{PROC}/universe_masked.bed", "w") as o:
    for chrom, bs, be, name in bed_rows_i:
        o.write(f"{chrom}\t{bs}\t{be}\t{name}\n")
with open(f"{PROC}/universe_flank.bed", "w") as o:
    for chrom, bs, be, name in bed_rows_f:
        o.write(f"{chrom}\t{bs}\t{be}\t{name}\n")
print(f"wrote {len(bed_rows_i)} masked-intron intervals -> {PROC}/universe_masked.bed", flush=True)
print(f"wrote {len(bed_rows_f)} flank-exon intervals -> {PROC}/universe_flank.bed", flush=True)
print(f"\nsummary: {n_introns} introns, {sum(host_ncrna.values())} snoRNA/miRNA-host "
      f"({100*sum(host_ncrna.values())/n_introns:.1f}%)", flush=True)
