#!/usr/bin/env python3
"""IR benchmark PART 4: build the genome-wide --junctions TSV for A549's
EXISTING recount3 whole-cell pool (SRR5048137/38/43/44, rails 988027/45/220/
238 -- same 4 rails used throughout this project's A549 recount3 work, e.g.
scripts/partB_10_compute.py), from the already-fetched local flat files
data/raw/a549_fraction/srp013565_junctions.{ID,RR,MM}.gz (never the snaptron
REST API). Mean-pooled across all 4 rails, matching CoverageAdapter's
documented pooling convention -- this is the counterpart of
110_pool_bam_junctions.py for the recount3 (not BAM-derived) coverage path,
so Part 4's two irshape runs differ ONLY in coverage/junction source, not
in pooling convention.

Writes data/raw/a549_fraction/junctions_wholecell_pooled.tsv
  (intron_id, splice_left, splice_right, splice_exact)
"""
import gzip
import os
import sys

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
sys.path.insert(0, f"{ROOT}/tools/irshape")
from irshape.adapters.recount3_adapter import parse_recount3_junction_flatfiles  # noqa: E402

RAWDIR = f"{ROOT}/data/raw/a549_fraction"
UNIVERSE = f"{ROOT}/tools/irshape/irshape-ref-GRCh38-gencodeV44/intron_universe/intron_universe.tsv.gz"
RAILS = ["988027", "988045", "988220", "988238"]


def progress(msg):
    print(msg, flush=True)


def main():
    introns = {}
    with gzip.open(UNIVERSE, "rt") as fh:
        ci = {n: i for i, n in enumerate(fh.readline().rstrip("\n").split("\t"))}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            introns[f[ci["intron_id"]]] = (f[ci["chrom"]], int(f[ci["start"]]), int(f[ci["end"]]))
    print(f"genome-wide intron universe: {len(introns)}", flush=True)

    pooled = parse_recount3_junction_flatfiles(
        id_gz=f"{RAWDIR}/srp013565_junctions.ID.gz",
        rr_gz=f"{RAWDIR}/srp013565_junctions.RR.gz",
        mm_gz=f"{RAWDIR}/srp013565_junctions.MM.gz",
        introns=introns, rails=RAILS, progress=progress,
    )

    out_path = f"{RAWDIR}/junctions_wholecell_pooled.tsv"
    with open(out_path, "w") as out:
        out.write("intron_id\tsplice_left\tsplice_right\tsplice_exact\n")
        n = 0
        for iid, jc in pooled.items():
            if jc.splice_left or jc.splice_right or jc.splice_exact:
                out.write(f"{iid}\t{jc.splice_left:.4f}\t{jc.splice_right:.4f}\t{jc.splice_exact:.4f}\n")
                n += 1
    print(f"wrote {n} nonzero introns -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
