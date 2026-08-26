#!/usr/bin/env python3
"""SHAPE secondary check (SLURM, pysam) -- light-touch replication of Part 2's
long-read shape patterns (flat retention / IPA cliff) in HEYA8 and Hct116 dRNA
alone. NOT a full reprocessing: takes the top-15-by-depth A549 RETENTION- and
IPA-confident introns from results/shape_longread_profiles_A549.tsv and just
recomputes the same depth-track + uniformity/cliff metrics against the HEYA8
and Hct116 SG-NEx BAMs for those SAME introns, reporting how many have enough
reads in the other cell line to even ask the question, and whether the shape
looks similar where it can be asked.

Output: results/shape_lr_replicate_check.tsv
"""
import os, sys, csv, glob, statistics
import numpy as np
import pysam
sys.path.insert(0, os.path.dirname(__file__))
import irlib

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
BAMDIR = os.environ.get("IR_LONGREAD_ROOT", ".") + "/data/raw/sgnex"
OVERHANG = 8
MIN_LEN_FOR_SHAPE = 20
SMOOTH_WIN = 5
MIN_READS_FOR_CHECK = 15
TOPN = 15

CELL_LINES = {
    "HEYA8": sorted(glob.glob(f"{BAMDIR}/SGNex_HEYA8_directRNA_*.bam")),
    "Hct116": sorted(glob.glob(f"{BAMDIR}/SGNex_Hct116_directRNA_*.bam")),
}
print("BAM availability:", {k: len(v) for k, v in CELL_LINES.items()}, flush=True)

rows = []
with open(f"{RES}/shape_longread_profiles_A549.tsv") as fh:
    r = csv.DictReader(fh, delimiter="\t")
    for row in r:
        if row["too_short"] == "True":
            continue
        rows.append(row)
ret = sorted([r for r in rows if r["cls"] == "RETENTION"], key=lambda r: -int(r["total_informative"]))[:TOPN]
ipa = sorted([r for r in rows if r["cls"] == "IPA"], key=lambda r: -int(r["total_informative"]))[:TOPN]
targets = ret + ipa
print(f"checking {len(targets)} A549-confident introns ({len(ret)} RETENTION, {len(ipa)} IPA)", flush=True)

# intron_id -> (chrom,start,end,strand)
introns_by_gene = irlib.transcript_introns(want_genes={r["gene"] for r in targets})
lookup = {}
for gene, ints in introns_by_gene.items():
    for (chrom, istart, iend, strand, idx) in ints:
        lookup[f"{gene}:i{idx}:{istart}-{iend}"] = (chrom, istart, iend, strand)

def smooth(arr, w):
    if len(arr) < w:
        return arr.astype(float)
    csum = np.cumsum(np.insert(arr, 0, 0.0))
    return (csum[w:] - csum[:-w]) / w

def depth_and_metrics(handles, bam_chroms, chrom, istart, iend, strand):
    lo, hi = istart - 1, iend
    bchrom = irlib.to_bam_chrom(chrom)
    if bchrom not in bam_chroms:
        return None
    arr = np.zeros(hi - lo, dtype=np.int32)
    n_reads = 0
    for h in handles:
        try:
            it = h.fetch(bchrom, lo, hi)
        except ValueError:
            continue
        for r in it:
            if r.is_unmapped or r.is_secondary or r.is_supplementary:
                continue
            n_reads += 1
            for (bs, be) in r.get_blocks():
                a = bs if bs > lo else lo
                b = be if be < hi else hi
                if b > a:
                    arr[a - lo: b - lo] += 1
    if n_reads < MIN_READS_FOR_CHECK:
        return dict(n_reads=n_reads, insufficient=True)
    if strand == "-":
        arr = arr[::-1]
    trimmed = arr[OVERHANG: len(arr) - OVERHANG] if len(arr) > 2 * OVERHANG else np.array([])
    if len(trimmed) < MIN_LEN_FOR_SHAPE:
        return dict(n_reads=n_reads, insufficient=True)
    trimmed = trimmed.astype(float)
    mean_d = float(trimmed.mean())
    uniformity = max(0.0, 1.0 - trimmed.std() / mean_d) if mean_d > 0 else 0.0
    w = min(SMOOTH_WIN, len(trimmed))
    sm = smooth(trimmed, w)
    cliff_mag = 0.0
    if len(sm) > 1:
        drop = (sm[:-1] - sm[1:]) / np.maximum(sm[:-1], 1.0)
        cliff_mag = float(drop.max())
    return dict(n_reads=n_reads, insufficient=False, mean_depth=mean_d,
                uniformity=uniformity, cliff_mag=cliff_mag)

out = open(f"{RES}/shape_lr_replicate_check.tsv", "w")
out.write("intron_id\tgene\ta549_cls\ta549_total_informative\ta549_uniformity\ta549_cliff_mag\t"
          "cell_line\tn_reads\tinsufficient\tmean_depth\tuniformity\tcliff_mag\n")

for cell, bams in CELL_LINES.items():
    if not bams:
        for r in targets:
            out.write(f"{r['intron_id']}\t{r['gene']}\t{r['cls']}\t{r['total_informative']}\t"
                       f"{r['uniformity']}\t{r['cliff_mag']}\t{cell}\t0\tTrue\t\t\t\n")
        continue
    handles = [pysam.AlignmentFile(b, "rb") for b in bams]
    bam_chroms = set(handles[0].references)
    for r in targets:
        loc = lookup.get(r["intron_id"])
        if loc is None:
            continue
        chrom, istart, iend, strand = loc
        res = depth_and_metrics(handles, bam_chroms, chrom, istart, iend, strand)
        if res is None:
            out.write(f"{r['intron_id']}\t{r['gene']}\t{r['cls']}\t{r['total_informative']}\t"
                       f"{r['uniformity']}\t{r['cliff_mag']}\t{cell}\t0\tTrue\t\t\t\n")
        elif res["insufficient"]:
            out.write(f"{r['intron_id']}\t{r['gene']}\t{r['cls']}\t{r['total_informative']}\t"
                       f"{r['uniformity']}\t{r['cliff_mag']}\t{cell}\t{res['n_reads']}\tTrue\t\t\t\n")
        else:
            out.write(f"{r['intron_id']}\t{r['gene']}\t{r['cls']}\t{r['total_informative']}\t"
                       f"{r['uniformity']}\t{r['cliff_mag']}\t{cell}\t{res['n_reads']}\tFalse\t"
                       f"{res['mean_depth']:.2f}\t{res['uniformity']:.4f}\t{res['cliff_mag']:.4f}\n")
    for h in handles:
        h.close()
    print(f"{cell} done", flush=True)

out.close()
print("wrote results/shape_lr_replicate_check.tsv", flush=True)
