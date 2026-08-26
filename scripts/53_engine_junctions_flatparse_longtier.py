#!/usr/bin/env python3
"""Engine Block 2, step 2 (SLURM CPU, LOCAL FLAT FILES ONLY, NO NETWORK) --
parse recount3's own SRP013565 junction flat files (ID/RR/MM) for the
GENOME-WIDE length_tier=="long" intron set's splice_left/right/exact, per
A549 fraction rail. Never the snaptron REST API in a loop (CLAUDE.md).

Same approach as scripts/49_engine_junctions_flatparse.py (Block 1), scaled
to the ~116k-intron long tier instead of the 438-gene validation panel --
needed here because Block 2's IRratio_corrected is IRratio_classic (Block 1's
formula) adjusted by the IPA call, so the classic engine has to be re-run
over this larger intron set too.

Writes data/processed/engine_block2_junctions_longtier.tsv.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import irlib  # noqa: E402
from irshape import reference as ref_mod  # noqa: E402
from irshape.adapters.recount3_adapter import parse_recount3_junction_flatfiles  # noqa: E402

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
PROC = f"{ROOT}/data/processed"
RAWDIR = f"{ROOT}/data/raw/a549_fraction"
FASTA = os.environ.get("IR_LONGREAD_ROOT", ".") + "/data/annotations/GRCh38.primary_assembly.genome.fa"
MAPPABILITY_BW = f"{ROOT}/data/external/mappability/k100.Umap.MultiTrackMappability.bw"
MIN_LENGTH = 1000

RAILS = irlib.A549["cytosol"]["rail"] + irlib.A549["nucleus"]["rail"]
print(f"rails (full superset): {RAILS}", flush=True)

bundle = ref_mod.build_reference(
    gtf=irlib.GTF, genome_build="GRCh38", annotation_version="gencode_v44",
    cache_dir=f"{PROC}/irshape_ref", want_genes=None, min_length=MIN_LENGTH,
    fasta_path=FASTA, mappability_bigwig=MAPPABILITY_BW, mappability_readlen=100,
)
introns = {iid: (ref.chrom, ref.start, ref.end) for iid, ref in bundle.introns.items()}
print(f"long-tier intron set: {len(introns)}", flush=True)


def progress(msg):
    print(msg, flush=True)


t0 = time.time()
per_rail = parse_recount3_junction_flatfiles(
    id_gz=f"{RAWDIR}/srp013565_junctions.ID.gz",
    rr_gz=f"{RAWDIR}/srp013565_junctions.RR.gz",
    mm_gz=f"{RAWDIR}/srp013565_junctions.MM.gz",
    introns=introns, rails=RAILS, progress=progress, return_per_rail=True,
)
print(f"parse done in {time.time() - t0:.1f}s", flush=True)

out_path = f"{PROC}/engine_block2_junctions_longtier.tsv"
with open(out_path, "w") as o:
    cols = ["intron_id"] + [f"splice_{role}_{r}" for role in ("left", "right", "exact") for r in RAILS]
    o.write("\t".join(cols) + "\n")
    for iid in introns:
        vals = [str(per_rail[iid][role].get(r, 0)) for role in ("left", "right", "exact") for r in RAILS]
        o.write(iid + "\t" + "\t".join(vals) + "\n")
print(f"wrote {len(introns)} rows -> {out_path}", flush=True)
