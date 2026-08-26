#!/usr/bin/env python3
"""PART B step 5 (SLURM CPU) — long-read PIR from local SG-NEx A549 dRNA BAMs.

PIR(intron) = reads fully retaining the intron / (retaining + reads spliced across it).
  retained: a single contiguous aligned block spans the whole intron (+overhang into
            both flanking exons), i.e. no N over the intron.
  spliced : read has an N (refskip) gap exactly matching the intron donor->acceptor.

Intron set = all MANE introns of genes with adequate long-read coverage in A549
(>= MIN_READS reads, capped to TOP_GENES by read count), plus CLK1 (control).
Outputs results/partB_longread_pir.tsv  (this file also defines the intron set
consumed by the short-read step).
"""
import os, sys, glob
import pysam
sys.path.insert(0, os.path.dirname(__file__))
import irlib

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
BAMDIR = os.environ.get("IR_LONGREAD_ROOT", ".") + "/data/raw/sgnex"
OVERHANG = 8
RET_FRAC = 0.7      # >= this fraction of intron aligned -> retained
SPL_FRAC = 0.3      # <= this fraction -> spliced (intron skipped)
MIN_READS = 25
TOP_GENES = 600
os.makedirs(RES, exist_ok=True)

bams = sorted(glob.glob(f"{BAMDIR}/SGNex_A549_directRNA_*.bam"))
print(f"A549 dRNA BAMs: {len(bams)}", flush=True)
for b in bams:
    print("  ", os.path.basename(b), flush=True)

# GENCODE 'chrN' -> Ensembl BAM contig naming ('N', 'MT')
def to_bam_chrom(chrom):
    if chrom == "chrM":
        return "MT"
    return chrom[3:] if chrom.startswith("chr") else chrom

# ---- stage 1: per-gene long-read read count (fast indexed count) ----
print("stage1: counting reads per gene ...", flush=True)
spans = irlib.gene_spans()
handles = [pysam.AlignmentFile(b, "rb") for b in bams]
# restrict to standard chromosomes present in BAM
bam_chroms = set(handles[0].references)
counts = {}
for gi, (gene, (chrom, gs, ge, strand, gid)) in enumerate(spans.items()):
    bchrom = to_bam_chrom(chrom)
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
    if gi % 3000 == 0:
        print(f"   ... {gi} genes scanned", flush=True)

selected = [g for g, c in counts.items() if c >= MIN_READS]
selected.sort(key=lambda g: counts[g], reverse=True)
selected = selected[:TOP_GENES]
if "CLK1" not in selected and "CLK1" in counts:
    selected.append("CLK1")
print(f"stage1: genes with >= {MIN_READS} reads: {sum(1 for c in counts.values() if c>=MIN_READS)}; "
      f"selected (cap {TOP_GENES}): {len(selected)}", flush=True)

# ---- stage 2: PIR per intron for selected genes ----
print("stage2: computing PIR ...", flush=True)
introns_by_gene = irlib.transcript_introns(want_genes=set(selected))
out = open(f"{RES}/partB_longread_pir.tsv", "w")
out.write("gene\tintron\tchrom\tstart\tend\tstrand\tintron_idx\tlongread_gene_reads\t"
          "retained\tspliced\tPIR\n")
n_written = 0
for gene in selected:
    ints = introns_by_gene.get(gene, [])
    if not ints:
        continue
    chrom = ints[0][0]
    bchrom = to_bam_chrom(chrom)
    gs = min(i[1] for i in ints); ge = max(i[2] for i in ints)
    # gather reads once for the gene (store span + aligned blocks)
    reads = []
    for h in handles:
        if bchrom not in bam_chroms:
            continue
        for r in h.fetch(bchrom, max(0, gs - 1), ge):
            if r.is_unmapped or r.is_secondary or r.is_supplementary:
                continue
            reads.append((r.reference_start, r.reference_end, r.get_blocks()))
    for (c, istart, iend, strand, idx) in ints:
        # Coverage-fraction classification (robust to noisy dRNA micro-gaps from
        # get_blocks; a strict contiguous-block test fails on nanopore reads).
        # A read must SPAN intron+flanks; then classify by fraction of intronic
        # bases it aligns over: >=0.7 retained, <=0.3 spliced (skipped).
        don = istart - 1            # 0-based first intronic base
        acc = iend                  # 0-based exclusive end of intron
        L = acc - don
        retained = spliced = 0
        for (rs, re, blocks) in reads:
            if not (rs <= don - OVERHANG and re >= acc + OVERHANG):
                continue            # read must span the whole intron + flanks
            cov = 0
            for (bs, be) in blocks:
                lo = bs if bs > don else don
                hi = be if be < acc else acc
                if hi > lo:
                    cov += hi - lo
            frac = cov / L if L > 0 else 0.0
            if frac >= RET_FRAC:
                retained += 1
            elif frac <= SPL_FRAC:
                spliced += 1
        tot = retained + spliced
        if tot == 0:
            continue
        pir = retained / tot
        iid = f"{gene}:i{idx}:{istart}-{iend}"
        out.write(f"{gene}\t{iid}\t{c}\t{istart}\t{iend}\t{strand}\t{idx}\t"
                  f"{counts.get(gene,0)}\t{retained}\t{spliced}\t{pir:.4f}\n")
        n_written += 1
out.close()
for h in handles:
    h.close()
print(f"done: wrote {n_written} introns to results/partB_longread_pir.tsv", flush=True)
