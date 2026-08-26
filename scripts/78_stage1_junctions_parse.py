#!/usr/bin/env python3
"""Stage 1 -- PART 1d: per-sample junction parsing (SLURM CPU, LOCAL FLAT
FILES ONLY, NO NETWORK).

For ONE tissue (passed as argv[1]), scans that tissue's already-fetched
recount3 junction flat files (data/raw/stage1_gtex_junctions/{TISSUE}_
junctions.{ID,RR,MM}.gz) ONCE for all 8 of our target rails in that tissue
(return_per_rail=True), then writes one per-sample junction TSV per rail
(pool_junction_counts with a single-rail subset = that sample's own counts,
not pooled with anyone else) in irshape's recount3 --junctions input format
(intron_id, splice_left, splice_right, splice_exact).

Writes: data/processed/stage1_gtex/junctions_<sample_id>.tsv (one per sample
in this tissue)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../tools/irshape"))
from irshape.adapters.recount3_adapter import parse_recount3_junction_flatfiles, pool_junction_counts  # noqa: E402

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RAWDIR = f"{ROOT}/data/raw/stage1_gtex_junctions"
OUTDIR = f"{ROOT}/data/processed/stage1_gtex"
GRPTSV = f"{ROOT}/data/external/stage1/sample_groups.tsv"
UNIVERSE = f"{ROOT}/tools/irshape/irshape-ref-GRCh38-gencodeV44/intron_universe/intron_universe.tsv.gz"
os.makedirs(OUTDIR, exist_ok=True)

TISSUE = sys.argv[1]


def progress(msg):
    print(msg, flush=True)


def main():
    samples = []
    with open(GRPTSV) as fh:
        ci = {n: i for i, n in enumerate(fh.readline().rstrip("\n").split("\t"))}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if f[ci["tissue"]] == TISSUE:
                samples.append((f[ci["sample_id"]], f[ci["rail_id"]]))
    print(f"tissue={TISSUE}: {len(samples)} samples: {samples}", flush=True)

    import gzip
    introns = {}
    with gzip.open(UNIVERSE, "rt") as fh:
        ci = {n: i for i, n in enumerate(fh.readline().rstrip("\n").split("\t"))}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            introns[f[ci["intron_id"]]] = (f[ci["chrom"]], int(f[ci["start"]]), int(f[ci["end"]]))
    print(f"genome-wide intron universe: {len(introns)}", flush=True)

    rails = [r for _, r in samples]
    per_rail = parse_recount3_junction_flatfiles(
        id_gz=f"{RAWDIR}/{TISSUE}_junctions.ID.gz",
        rr_gz=f"{RAWDIR}/{TISSUE}_junctions.RR.gz",
        mm_gz=f"{RAWDIR}/{TISSUE}_junctions.MM.gz",
        introns=introns, rails=rails, progress=progress, return_per_rail=True,
    )

    for sample_id, rail in samples:
        out_path = f"{OUTDIR}/junctions_{sample_id}.tsv"
        with open(out_path, "w") as o:
            o.write("intron_id\tsplice_left\tsplice_right\tsplice_exact\n")
            for iid in introns:
                jc = pool_junction_counts(per_rail, iid, [rail])
                o.write(f"{iid}\t{jc.splice_left}\t{jc.splice_right}\t{jc.splice_exact}\n")
        print(f"wrote {len(introns)} rows -> {out_path} (rail={rail})", flush=True)


if __name__ == "__main__":
    sys.exit(main())
