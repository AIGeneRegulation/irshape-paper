#!/usr/bin/env python3
"""Brain/blood subregion re-run -- PART 1c: per-sample junction parsing
(SLURM CPU, LOCAL FLAT FILES ONLY, NO NETWORK). Mirrors
scripts/87_factor_ir_junctions_parse.py; GROUP (CORTEX/BLOOD) replaces
TISSUE, and the recount3 flat files are selected by each sample's
recount3_study column (CORTEX samples still live in the BRAIN flat files --
SMTSD subregion is a sample-attribute filter, not a different recount3
bucket).

For ONE group (argv[1]), reuses the SAME already-fetched Stage 1 recount3
junction flat files (data/raw/stage1_gtex_junctions/{STUDY}_junctions.
{ID,RR,MM}.gz) and parses our target rails in that group's recount3 study,
writing one per-sample junction TSV per rail.

Writes: data/processed/subregion_rerun/junctions_<sample_id>.tsv
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../tools/irshape"))
from irshape.adapters.recount3_adapter import parse_recount3_junction_flatfiles, pool_junction_counts  # noqa: E402

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RAWDIR = f"{ROOT}/data/raw/stage1_gtex_junctions"  # reused, already fetched
OUTDIR = f"{ROOT}/data/processed/subregion_rerun"
GRPTSV = f"{ROOT}/data/external/subregion_rerun/sample_groups.tsv"
UNIVERSE = f"{ROOT}/tools/irshape/irshape-ref-GRCh38-gencodeV44/intron_universe/intron_universe.tsv.gz"
os.makedirs(OUTDIR, exist_ok=True)

GROUP = sys.argv[1]


def progress(msg):
    print(msg, flush=True)


def main():
    samples = []
    study = None
    with open(GRPTSV) as fh:
        ci = {n: i for i, n in enumerate(fh.readline().rstrip("\n").split("\t"))}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if f[ci["group"]] == GROUP:
                samples.append((f[ci["sample_id"]], f[ci["rail_id"]]))
                study = f[ci["recount3_study"]]
    print(f"group={GROUP} (recount3_study={study}): {len(samples)} samples", flush=True)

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
        id_gz=f"{RAWDIR}/{study}_junctions.ID.gz",
        rr_gz=f"{RAWDIR}/{study}_junctions.RR.gz",
        mm_gz=f"{RAWDIR}/{study}_junctions.MM.gz",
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
