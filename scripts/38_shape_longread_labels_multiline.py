#!/usr/bin/env python3
"""SHAPE reanalysis Part A (SLURM, pysam) -- same classification as script 33
(SPANNING/INTERNAL-END/SPLICED, MIN_GENE_READS=5 floor, MIN_INFORMATIVE/DOMINANCE_FRAC
applied downstream), rerun against a different SG-NEx cell line's dRNA BAMs, to build a
cross-line pooled retention/IPA label set (script 39 merges the outputs).

Usage: python3 38_shape_longread_labels_multiline.py <CELLLINE>
  CELLLINE in {HEYA8, Hct116}  (A549 reuses the existing script-33 output, not rerun)

Output: results/shape_longread_labels_<CELLLINE>.tsv  (identical schema to script 33's
A549 output, so script 39 can concatenate/compare directly)
"""
import os, sys, glob, statistics
import pysam
sys.path.insert(0, os.path.dirname(__file__))
import irlib

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
BAMDIR = os.environ.get("IR_LONGREAD_ROOT", ".") + "/data/raw/sgnex"
OVERHANG = 8
RET_FRAC = 0.7
SPL_FRAC = 0.3
MIN_GENE_READS = 5
MAX_POS_LIST = 50
os.makedirs(RES, exist_ok=True)

CELL = sys.argv[1]
assert CELL in ("HEYA8", "Hct116"), "usage: 38_shape_longread_labels_multiline.py {HEYA8|Hct116}"

bams = sorted(glob.glob(f"{BAMDIR}/SGNex_{CELL}_directRNA_*.bam"))
print(f"{CELL} dRNA BAMs: {len(bams)}", flush=True)
for b in bams:
    print("  ", os.path.basename(b), flush=True)

print("stage1: counting reads per gene ...", flush=True)
spans = irlib.gene_spans()
handles = [pysam.AlignmentFile(b, "rb") for b in bams]
bam_chroms = set(handles[0].references)
counts = {}
for gi, (gene, (chrom, gs, ge, strand, gid)) in enumerate(spans.items()):
    bchrom = irlib.to_bam_chrom(chrom)
    if bchrom not in bam_chroms:
        continue
    c = 0
    for h in handles:
        try:
            c += h.count(bchrom, max(0, gs - 1), ge,
                         read_callback=lambda r: not (r.is_unmapped or r.is_secondary or r.is_supplementary))
        except (ValueError, OverflowError):
            pass
    if c:
        counts[gene] = c
    if gi % 5000 == 0:
        print(f"   ... {gi} genes scanned", flush=True)

selected = [g for g, c in counts.items() if c >= MIN_GENE_READS]
print(f"stage1: genes with any dRNA reads: {len(counts)}; "
      f"genes with >= {MIN_GENE_READS} reads (selected): {len(selected)}", flush=True)

print("stage2: classifying reads per intron ...", flush=True)
introns_by_gene = irlib.transcript_introns(want_genes=set(selected))

def cigar_ngaps(read):
    gaps = []
    pos = read.reference_start
    for op, ln in read.cigartuples:
        if op in (0, 7, 8):
            pos += ln
        elif op == 2:
            pos += ln
        elif op == 3:
            gaps.append((pos, pos + ln))
            pos += ln
    return gaps

out = open(f"{RES}/shape_longread_labels_{CELL}.tsv", "w")
out.write("intron_id\tgene\tchrom\tstart\tend\tstrand\tintron_idx\tgene_dRNA_reads\t"
          "n_spanning\tn_internal_end\tn_spliced\tn_other\t"
          "internal_end_median_pos\tinternal_end_iqr\tinternal_end_positions\n")

n_written = 0
n_genes_done = 0
for gene in selected:
    ints = introns_by_gene.get(gene, [])
    if not ints:
        continue
    chrom = ints[0][0]
    bchrom = irlib.to_bam_chrom(chrom)
    if bchrom not in bam_chroms:
        continue
    gs = min(i[1] for i in ints); ge = max(i[2] for i in ints)
    reads = []
    for h in handles:
        try:
            fetch_iter = h.fetch(bchrom, max(0, gs - 1), ge)
        except ValueError:
            continue
        for r in fetch_iter:
            if r.is_unmapped or r.is_secondary or r.is_supplementary or r.cigartuples is None:
                continue
            reads.append((r.reference_start, r.reference_end, r.get_blocks(), cigar_ngaps(r)))

    for (c, istart, iend, strand, idx) in ints:
        lo = istart - 1
        hi = iend
        L = hi - lo
        n_span = n_ie = n_spl = n_oth = 0
        ie_positions = []
        for (rs, re, blocks, ngaps) in reads:
            if re <= lo or rs >= hi:
                continue
            if (lo, hi) in ngaps:
                n_spl += 1
                continue
            if rs <= lo - OVERHANG and re >= hi + OVERHANG:
                cov = 0
                for (bs, be) in blocks:
                    a = bs if bs > lo else lo
                    b = be if be < hi else hi
                    if b > a:
                        cov += b - a
                frac = cov / L if L > 0 else 0.0
                if frac >= RET_FRAC:
                    n_span += 1
                else:
                    n_oth += 1
                continue
            if strand == "+":
                enters_5p = rs <= lo - OVERHANG
                edge3p = re
                inside = lo < edge3p < hi
                pos1based = edge3p
            else:
                enters_5p = re >= hi + OVERHANG
                edge3p = rs
                inside = lo < edge3p < hi
                pos1based = edge3p + 1
            if enters_5p and inside:
                n_ie += 1
                if len(ie_positions) < MAX_POS_LIST:
                    ie_positions.append(pos1based)
            else:
                n_oth += 1
        if n_span + n_ie + n_spl + n_oth == 0:
            continue
        med = statistics.median(ie_positions) if ie_positions else ""
        if len(ie_positions) >= 2:
            qs = statistics.quantiles(ie_positions, n=4, method="inclusive")
            iqr = qs[2] - qs[0]
        else:
            iqr = ""
        iid = f"{gene}:i{idx}:{istart}-{iend}"
        out.write(f"{iid}\t{gene}\t{c}\t{istart}\t{iend}\t{strand}\t{idx}\t{counts.get(gene,0)}\t"
                  f"{n_span}\t{n_ie}\t{n_spl}\t{n_oth}\t{med}\t{iqr}\t"
                  f"{';'.join(str(p) for p in ie_positions)}\n")
        n_written += 1
    n_genes_done += 1
    if n_genes_done % 500 == 0:
        print(f"   ... {n_genes_done}/{len(selected)} genes done, {n_written} intron rows so far", flush=True)

out.close()
for h in handles:
    h.close()
print(f"done: wrote {n_written} intron rows (from {len(selected)} genes) to "
      f"results/shape_longread_labels_{CELL}.tsv", flush=True)
