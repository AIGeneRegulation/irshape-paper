#!/usr/bin/env python3
"""Engine Block 1, step 2 (SLURM CPU, LOCAL FLAT FILES ONLY, NO NETWORK) --
parse recount3's own SRP013565 junction flat files (ID/RR/MM) for the
validation intron set's splice_left/right/exact, per A549 fraction rail.
Never the snaptron REST API in a loop (CLAUDE.md "Network: file-fetch vs
API-loop").

Writes data/processed/engine_block1_junctions_A549.tsv: intron_id +
splice_{left,right,exact}_<rail> for all 4 A549 fraction rails, so step 3/4
scripts can derive whole-cell/cytosol/nucleus pool means without re-scanning
the ~2GB MM.gz per pool.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import irlib  # noqa: E402
from irshape import reference as ref_mod  # noqa: E402
from irshape.adapters.recount3_adapter import parse_recount3_junction_flatfiles  # noqa: E402

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
PROC = f"{ROOT}/data/processed"
RAWDIR = f"{ROOT}/data/raw/a549_fraction"

RAILS = irlib.A549["cytosol"]["rail"] + irlib.A549["nucleus"]["rail"]
print(f"rails (full superset, for later pool derivation): {RAILS}", flush=True)


def load_validation_genes():
    genes = set()
    with open(f"{RES}/partB_longread_pir.tsv") as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        gi = hdr.index("gene")
        for line in fh:
            genes.add(line.rstrip("\n").split("\t")[gi])
    return genes


genes = load_validation_genes()
bundle = ref_mod.build_reference(
    gtf=irlib.GTF, genome_build="GRCh38", annotation_version="gencode_v44",
    cache_dir=f"{PROC}/irshape_ref", want_genes=genes,
)
introns = {iid: (ref.chrom, ref.start, ref.end) for iid, ref in bundle.introns.items()}
print(f"intron set: {len(introns)}", flush=True)


def progress(msg):
    print(msg, flush=True)


per_rail = parse_recount3_junction_flatfiles(
    id_gz=f"{RAWDIR}/srp013565_junctions.ID.gz",
    rr_gz=f"{RAWDIR}/srp013565_junctions.RR.gz",
    mm_gz=f"{RAWDIR}/srp013565_junctions.MM.gz",
    introns=introns, rails=RAILS, progress=progress, return_per_rail=True,
)

out_path = f"{PROC}/engine_block1_junctions_A549.tsv"
with open(out_path, "w") as o:
    cols = ["intron_id"] + [f"splice_{role}_{r}" for role in ("left", "right", "exact") for r in RAILS]
    o.write("\t".join(cols) + "\n")
    for iid in introns:
        vals = [str(per_rail[iid][role].get(r, 0)) for role in ("left", "right", "exact") for r in RAILS]
        o.write(iid + "\t" + "\t".join(vals) + "\n")
print(f"wrote {len(introns)} rows -> {out_path}", flush=True)
