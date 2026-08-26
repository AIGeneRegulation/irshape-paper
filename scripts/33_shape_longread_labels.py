#!/usr/bin/env python3
"""SHAPE Part 1 (SLURM, pysam) -- long-read ground-truth labels, SG-NEx A549 dRNA.

Per read overlapping an intron, classify:
  SPLICED       : CIGAR N-gap exactly matches the intron's [donor,acceptor) -> intron removed.
  SPANNING      : read aligns across BOTH flanks with >=OVERHANG bp overhang and covers
                  >= RET_FRAC of the intron body (no matching splice) -> true mature retention.
  INTERNAL_END  : read enters the intron from the transcript-5' flank (>=OVERHANG bp past the
                  donor boundary) but its transcript-3'-most aligned edge lies strictly inside
                  the intron (does not reach the acceptor boundary) -> IPA / alt-3' end.
  OTHER         : overlaps the intron but fits none of the above cleanly (ambiguous CIGAR,
                  ends near but not clearly past a boundary, does not enter from the 5' flank).

Directionality note: SG-NEx dRNA reads align in transcript sense (no RT/second-strand), and
nanopore sequences 3'->5' through the pore, so a read's *aligned* 3'-most edge is where the
poly-A/cleavage site was reached and is the reliable end; the opposite (5') end is where
enzyme drop-off/degradation truncation happens and is the noisy end. INTERNAL_END is defined
on the reliable (3') edge for exactly this reason -- see results/shape_characterization_summary.md
Part 5 for how much this still gets confounded by generic 5'-truncation reads that happen to
enter an intron.

Gene floor MIN_GENE_READS is just to skip zero/near-zero genes before the expensive per-read
per-intron pass; the real "is this intron classifiable" threshold is MIN_INFORMATIVE, applied
downstream in Part 2, and is reported there against how many introns clear it.

Output: results/shape_longread_labels_A549.tsv
"""
import os, sys, glob, statistics
import pysam
sys.path.insert(0, os.path.dirname(__file__))
import irlib

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
BAMDIR = os.environ.get("IR_LONGREAD_ROOT", ".") + "/data/raw/sgnex"
OVERHANG = 8          # bp overhang required past a boundary to count as "spans"/"enters" it
RET_FRAC = 0.7
SPL_FRAC = 0.3
MIN_GENE_READS = 5    # pre-filter floor only, not the confidence threshold
MAX_POS_LIST = 50     # cap stored internal-end positions per intron (field-size guard)
os.makedirs(RES, exist_ok=True)

bams = sorted(glob.glob(f"{BAMDIR}/SGNex_A549_directRNA_*.bam"))
print(f"A549 dRNA BAMs: {len(bams)}", flush=True)
for b in bams:
    print("  ", os.path.basename(b), flush=True)

# ---- stage 1: per-gene long-read read count (fast indexed count) ----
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

# ---- stage 2: per-read classification per intron ----
print("stage2: classifying reads per intron ...", flush=True)
introns_by_gene = irlib.transcript_introns(want_genes=set(selected))

def cigar_ngaps(read):
    """List of (gap_start, gap_end) 0-based half-open genomic intervals for CIGAR N ops."""
    gaps = []
    pos = read.reference_start
    for op, ln in read.cigartuples:
        if op == 0 or op == 7 or op == 8:   # M, =, X consume ref
            pos += ln
        elif op == 2:                        # D consumes ref, not a splice
            pos += ln
        elif op == 3:                        # N: refskip == splice
            gaps.append((pos, pos + ln))
            pos += ln
        # I, S, H, P do not consume reference
    return gaps

out = open(f"{RES}/shape_longread_labels_A549.tsv", "w")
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
        lo = istart - 1     # 0-based first intronic base
        hi = iend            # 0-based exclusive end (first base after intron)
        L = hi - lo
        n_span = n_ie = n_spl = n_oth = 0
        ie_positions = []
        for (rs, re, blocks, ngaps) in reads:
            if re <= lo or rs >= hi:
                continue   # doesn't overlap this intron at all
            # 1) SPLICED: exact N-gap match to this intron
            if (lo, hi) in ngaps:
                n_spl += 1
                continue
            # 2) SPANNING: crosses both flanks with overhang, no matching splice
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
                elif frac <= SPL_FRAC:
                    n_oth += 1   # spans both flanks but ~absent intronic coverage w/o an N record
                else:
                    n_oth += 1
                continue
            # 3) INTERNAL_END: enters from the transcript-5' flank, 3'-most edge inside intron
            if strand == "+":
                enters_5p = rs <= lo - OVERHANG
                edge3p = re            # 0-based exclusive; last aligned base = re-1
                inside = lo < edge3p < hi
                pos1based = edge3p     # 1-based coordinate of last aligned base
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
      f"results/shape_longread_labels_A549.tsv", flush=True)
