#!/usr/bin/env python3
"""Engine Block 1, step 1 (SLURM CPU, LOCAL GTF ONLY, NO NETWORK) -- build and
cache the irshape ReferenceBundle (tools/irshape) for the A549 short-read-vs-
long-read validation gene set (results/partB_longread_pir.tsv's genes).

This uses the irshape package -- the engine itself -- rather than
scripts/irlib.py's mask functions directly. irlib.py stays in place as the
historical Phase-1a implementation the engine is validated against (see
results/engine_block1_validation.md).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import irlib  # noqa: E402  (only for the project's fixed GTF path constant)
from irshape import reference as ref_mod  # noqa: E402

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
PROC = f"{ROOT}/data/processed/irshape_ref"
os.makedirs(PROC, exist_ok=True)


def load_validation_genes():
    genes = set()
    with open(f"{RES}/partB_longread_pir.tsv") as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        gi = hdr.index("gene")
        for line in fh:
            genes.add(line.rstrip("\n").split("\t")[gi])
    return genes


genes = load_validation_genes()
print(f"validation gene set: {len(genes)} genes", flush=True)

bundle = ref_mod.build_reference(
    gtf=irlib.GTF, genome_build="GRCh38", annotation_version="gencode_v44",
    cache_dir=PROC, want_genes=genes, force=True,
)
print(f"reference bundle: {len(bundle.introns)} introns across {len(genes)} genes", flush=True)
path = ref_mod.cache_path(PROC, "GRCh38", "gencode_v44", bundle.scope_key)
print(f"cached -> {path}", flush=True)

n_tags = {}
for ref in bundle.introns.values():
    n_tags[ref.tag] = n_tags.get(ref.tag, 0) + 1
print(f"tag distribution: {n_tags}", flush=True)
