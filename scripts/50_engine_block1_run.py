#!/usr/bin/env python3
"""Engine Block 1, step 3 (SLURM CPU, LOCAL BIGWIGS ONLY, NO NETWORK) -- run
the irshape classic engine (tools/irshape) over the A549 WHOLE-CELL pool (all
4 SRP013565 fraction bigwigs pooled), the canonical Block-1 baseline table.

Writes results/engine_block1_baseline_A549.tsv: schema-conformant (see
tools/irshape/SCHEMA.md), 2 rows per intron (mask_policy in {classic,
best_perf}), SHAPE/GC/IPA/CORRECTED/ANNOTATION columns null (not computed
until later blocks).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import irlib  # noqa: E402
from irshape import classic as classic_mod  # noqa: E402
from irshape import reference as ref_mod  # noqa: E402
from irshape.adapters.recount3_adapter import Recount3Adapter, pool_junction_counts  # noqa: E402

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
PROC = f"{ROOT}/data/processed"
RAWDIR = f"{ROOT}/data/raw/a549_fraction"

RAILS = irlib.A549["cytosol"]["rail"] + irlib.A549["nucleus"]["rail"]
SRRS = irlib.A549["cytosol"]["srr"] + irlib.A549["nucleus"]["srr"]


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
print(f"reference: {len(bundle.introns)} introns", flush=True)

per_rail = {}
with open(f"{PROC}/engine_block1_junctions_A549.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        iid = f[0]
        per_rail[iid] = {role: {r: int(f[ci[f"splice_{role}_{r}"]]) for r in RAILS}
                          for role in ("left", "right", "exact")}

junctions = {iid: pool_junction_counts(per_rail, iid, RAILS) for iid in bundle.introns}

bigwigs = [f"{RAWDIR}/{srr}.bw" for srr in SRRS]
print(f"whole-cell pool bigwigs: {bigwigs}", flush=True)
adapter = Recount3Adapter(bigwigs, junctions)


def progress(msg):
    print(msg, flush=True)


table = classic_mod.compute_table(bundle, adapter, progress=progress)
adapter.close()

out_path = f"{RES}/engine_block1_baseline_A549.tsv"
table.to_csv(out_path, sep="\t", index=False)
print(f"wrote {len(table)} rows ({len(table) // 2} introns x 2 mask policies) -> {out_path}", flush=True)

n_by_policy_warn = table.groupby("mask_policy")[
    ["warn_LowCover", "warn_LowSplicing", "warn_MinorIsoform", "warn_NonUniformCover"]
].sum()
print(n_by_policy_warn, flush=True)
