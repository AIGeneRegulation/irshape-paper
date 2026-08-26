#!/usr/bin/env python3
"""Engine Block 3, step 3 (SLURM CPU, LOCAL BIGWIGS/FASTA/MAPPABILITY, NO
NETWORK) -- run the Block-1 classic engine PLUS the Block-3 two-point/context
layer over the genome-wide length_tier=="awkward_mid" intron set, A549
whole-cell pool (matching Block 1/2's canonical/default pool).

Writes results/engine_block3_twopoint.tsv: schema-conformant, 2 rows/intron
(mask_policy in {classic,best_perf}). Populates CLASSIC + MASK_PROVENANCE
(Block 1, unmodified) and SHAPE (two_point_ratio/shape_fittable/shape_method
only -- no cliff/gradient, this method has no bin-walk) + GC_MAPPABILITY +
CORRECTED (best_perf rows only, null on classic rows by construction), both
mask-policy rows. IPA and ANNOTATION columns (ipa_*, minor_intron_U12,
polyA_site_present, alt3ss_present) are left null for this tier -- see
SCHEMA.md's Block 3 addendum for why no IPA call is derived here.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd  # noqa: E402
import irlib  # noqa: E402
from irshape import block3 as block3_mod  # noqa: E402
from irshape import classic as classic_mod  # noqa: E402
from irshape import reference as ref_mod  # noqa: E402
from irshape import schema as schema_mod  # noqa: E402
from irshape.adapters.recount3_adapter import Recount3Adapter, pool_junction_counts  # noqa: E402

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
PROC = f"{ROOT}/data/processed"
RAWDIR = f"{ROOT}/data/raw/a549_fraction"
FASTA = os.environ.get("IR_LONGREAD_ROOT", ".") + "/data/annotations/GRCh38.primary_assembly.genome.fa"
MAPPABILITY_BW = f"{ROOT}/data/external/mappability/k100.Umap.MultiTrackMappability.bw"
MIN_LENGTH = 100
MAX_LENGTH = 1000

RAILS = irlib.A549["cytosol"]["rail"] + irlib.A549["nucleus"]["rail"]
SRRS = irlib.A549["cytosol"]["srr"] + irlib.A549["nucleus"]["srr"]


def progress(msg):
    print(msg, flush=True)


bundle = ref_mod.build_reference(
    gtf=irlib.GTF, genome_build="GRCh38", annotation_version="gencode_v44",
    cache_dir=f"{PROC}/irshape_ref", want_genes=None, min_length=MIN_LENGTH, max_length=MAX_LENGTH,
    fasta_path=FASTA, mappability_bigwig=MAPPABILITY_BW, mappability_readlen=100,
)
print(f"reference: {len(bundle.introns)} awkward_mid-tier introns", flush=True)

per_rail = {}
with open(f"{PROC}/engine_block3_junctions_awkwardmid.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        iid = f[0]
        per_rail[iid] = {role: {r: int(f[ci[f"splice_{role}_{r}"]]) for r in RAILS}
                          for role in ("left", "right", "exact")}
junctions = {iid: pool_junction_counts(per_rail, iid, RAILS) for iid in bundle.introns}

bigwigs = [f"{RAWDIR}/{srr}.bw" for srr in SRRS]
adapter = Recount3Adapter(bigwigs, junctions)

t0 = time.time()
classic_table = classic_mod.compute_table(bundle, adapter, progress=progress)
print(f"classic engine done in {time.time() - t0:.1f}s: {len(classic_table)} rows", flush=True)

t0 = time.time()
block3_rows = []
n = 0
for iid, ref in bundle.introns.items():
    om, sm, small = bundle.other_mask[iid], bundle.same_mask[iid], bundle.small_mask[iid]
    gc_arr = bundle.gc_base.get(iid)
    map_arr = bundle.mappability_base.get(iid)
    for policy in ("classic", "best_perf"):
        row = block3_mod.compute_twopoint_row(ref, om, sm, small, gc_arr, map_arr, adapter, policy)
        block3_rows.append(row)
    n += 1
    if n % 10000 == 0:
        print(f"  two-point/context: {n}/{len(bundle.introns)} introns ({time.time() - t0:.1f}s)", flush=True)
adapter.close()
print(f"two-point/context layer done in {time.time() - t0:.1f}s: {len(block3_rows)} rows", flush=True)

b3 = pd.DataFrame(block3_rows).set_index(["intron_id", "mask_policy"])
table = classic_table.set_index(["intron_id", "mask_policy"])

BLOCK3_COLS = ["two_point_ratio", "shape_fittable", "shape_method",
               "gc_content", "mappability_score", "gc_transition_near_shape_feature",
               "shape_bias_flag", "retention_confidence"]
for col in BLOCK3_COLS:
    table[col] = b3[col]

table["IRratio_corrected"] = [
    block3_mod.apply_irratio_corrected(irc, pol)
    for irc, pol in zip(table["IRratio_classic"], table.index.get_level_values("mask_policy"))
]
table["method"] = "classic_ratio+two_point"
table = table.reset_index()

for name, dtype in schema_mod.COLUMN_DTYPES.items():
    table[name] = table[name].astype(dtype)
table = table[schema_mod.COLUMN_NAMES]

out_path = f"{RES}/engine_block3_twopoint.tsv"
table.to_csv(out_path, sep="\t", index=False)
print(f"wrote {len(table)} rows ({len(table) // 2} introns x 2 mask policies) -> {out_path}", flush=True)

problems = schema_mod.validate(table)
print("contract violations:", problems if problems else "NONE", flush=True)

n_fittable = table[table["mask_policy"] == "best_perf"]["shape_fittable"].sum()
n_total = (table["mask_policy"] == "best_perf").sum()
print(f"shape_fittable (best_perf): {n_fittable}/{n_total} "
      f"({100 * n_fittable / n_total:.1f}%)", flush=True)
n_bias = table[table["mask_policy"] == "best_perf"]["shape_bias_flag"].sum()
print(f"shape_bias_flag (best_perf): {n_bias}", flush=True)
