#!/usr/bin/env python3
"""IR benchmark PART 3: derive per-intron junction counts (splice_left/right/
exact) directly from ONE SG-NEx short-read BAM's spliced CIGARs -- the
BamAdapter stub's documented intended approach (irshape/adapters/bam_adapter.py):
spliced 'N' CIGAR ops define observed junctions directly, no external
junction source. One pass per BAM (SLURM only, real compute).

Read filter (matches the stub's documented default): not unmapped, not
secondary, not supplementary, mapping_quality >= 1. Each aligned read
record with an N op is counted once per junction it crosses (matches
STAR SJ.out.tab / recount3 junction-count convention: per read, not
per fragment).

donor/acceptor/exact matching follows parse_recount3_junction_flatfiles'
convention exactly: donor = (chrom, intron_start), acceptor = (chrom,
intron_end), both raw genomic coords (no strand handling -- start is
always the lower coordinate, matching intron_universe.tsv's convention).

Usage: 109_bam_junction_counts.py <bam_path>
Writes data/processed/sgnex_bam_junctions/<bam_name>.tsv
  (intron_id, splice_left, splice_right, splice_exact -- RAW counts, this
  BAM only, not yet pooled across replicates -- see 110_pool_bam_junctions.py)
"""
import gzip
import os
import sys

import pysam

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
UNIVERSE = f"{ROOT}/tools/irshape/irshape-ref-GRCh38-gencodeV44/intron_universe/intron_universe.tsv.gz"
OUTDIR = f"{ROOT}/data/processed/sgnex_bam_junctions"
MIN_MAPQ = 1

BAM_CIGAR_N = 3  # pysam cigartuples op code for 'N' (intron/skipped region)


def load_universe():
    introns = {}
    with gzip.open(UNIVERSE, "rt") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        ci = {n: i for i, n in enumerate(header)}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            iid = f[ci["intron_id"]]
            introns[iid] = (f[ci["chrom"]], int(f[ci["start"]]), int(f[ci["end"]]))
    return introns


def build_lookups(introns):
    exact, donor, acceptor = {}, {}, {}
    for iid, (chrom, start, end) in introns.items():
        exact.setdefault((chrom, start, end), []).append(iid)
        donor.setdefault((chrom, start), []).append(iid)
        acceptor.setdefault((chrom, end), []).append(iid)
    return exact, donor, acceptor


def iter_read_junctions(read):
    """Yield (chrom, start1, end1) 1-based inclusive intron spans implied by
    this read's CIGAR 'N' ops, walking the reference alongside the CIGAR."""
    if read.cigartuples is None:
        return
    pos0 = read.reference_start  # 0-based
    for op, length in read.cigartuples:
        if op in (0, 2, 3, 7, 8):  # M, D, N, =, X all consume reference
            if op == BAM_CIGAR_N:
                start1 = pos0 + 1
                end1 = pos0 + length
                yield start1, end1
            pos0 += length
        # I (1), S (4), H (5), P (6) do not consume reference


def main():
    bam_path = sys.argv[1]
    bam_name = os.path.basename(bam_path)[:-4]
    os.makedirs(OUTDIR, exist_ok=True)

    introns = load_universe()
    exact_lookup, donor_lookup, acceptor_lookup = build_lookups(introns)
    print(f"intron universe: {len(introns)} introns", flush=True)

    exact_ct, left_ct, right_ct = {}, {}, {}
    n_reads, n_spliced, n_kept = 0, 0, 0
    with pysam.AlignmentFile(bam_path, "rb") as bf:
        chrom_names = set(bf.references)
        for read in bf.fetch(until_eof=True):
            n_reads += 1
            if read.is_unmapped or read.is_secondary or read.is_supplementary:
                continue
            if read.mapping_quality < MIN_MAPQ:
                continue
            n_kept += 1
            chrom = read.reference_name
            if chrom not in chrom_names:
                continue
            had_n = False
            for start1, end1 in iter_read_junctions(read):
                had_n = True
                for iid in exact_lookup.get((chrom, start1, end1), ()):
                    exact_ct[iid] = exact_ct.get(iid, 0) + 1
                for iid in donor_lookup.get((chrom, start1), ()):
                    left_ct[iid] = left_ct.get(iid, 0) + 1
                for iid in acceptor_lookup.get((chrom, end1), ()):
                    right_ct[iid] = right_ct.get(iid, 0) + 1
            if had_n:
                n_spliced += 1
            if n_reads % 5_000_000 == 0:
                print(f"  {n_reads} reads scanned ({n_kept} kept, {n_spliced} spliced)", flush=True)

    print(f"total reads={n_reads} kept={n_kept} spliced={n_spliced}", flush=True)

    out_path = f"{OUTDIR}/{bam_name}.tsv"
    with open(out_path, "w") as out:
        out.write("intron_id\tsplice_left\tsplice_right\tsplice_exact\n")
        for iid in introns:
            sl = left_ct.get(iid, 0)
            sr = right_ct.get(iid, 0)
            se = exact_ct.get(iid, 0)
            if sl or sr or se:
                out.write(f"{iid}\t{sl}\t{sr}\t{se}\n")
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
