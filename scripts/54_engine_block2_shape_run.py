#!/usr/bin/env python3
"""Engine Block 2, step 3 (SLURM CPU, LOCAL BIGWIGS/FASTA/MAPPABILITY, NO
NETWORK) -- run the Block-1 classic engine PLUS the Block-2 shape/context/
IPA/corrected layer over the genome-wide length_tier=="long" intron set,
A549 whole-cell pool (matching Block 1's canonical/default pool).

Writes results/engine_block2_longtier.tsv: schema-conformant, 2 rows/intron
(mask_policy in {classic,best_perf}). Populates CLASSIC + MASK_PROVENANCE
(Block 1, unmodified) and SHAPE + GC_MAPPABILITY + IPA + ANNOTATION (Block 2,
both mask-policy rows) + CORRECTED (best_perf rows only, null on classic rows
by construction). Block 3+ columns (two_point_ratio, IRratio_shrunk,
gradient_score) remain null.
"""
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd  # noqa: E402
import irlib  # noqa: E402
from irshape import annotation as annotation_mod  # noqa: E402
from irshape import block2 as block2_mod  # noqa: E402
from irshape import classic as classic_mod  # noqa: E402
from irshape import gtf as gtf_mod  # noqa: E402
from irshape import reference as ref_mod  # noqa: E402
from irshape import schema as schema_mod  # noqa: E402
from irshape.adapters.recount3_adapter import Recount3Adapter, pool_junction_counts  # noqa: E402

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
PROC = f"{ROOT}/data/processed"
RAWDIR = f"{ROOT}/data/raw/a549_fraction"
FASTA = os.environ.get("IR_LONGREAD_ROOT", ".") + "/data/annotations/GRCh38.primary_assembly.genome.fa"
MAPPABILITY_BW = f"{ROOT}/data/external/mappability/k100.Umap.MultiTrackMappability.bw"
POLYA_BED = f"{ROOT}/data/external/polyasite/atlas.clusters.2.0.GRCh38.96.bed.gz"
MIN_LENGTH = 1000

RAILS = irlib.A549["cytosol"]["rail"] + irlib.A549["nucleus"]["rail"]
SRRS = irlib.A549["cytosol"]["srr"] + irlib.A549["nucleus"]["srr"]


def progress(msg):
    print(msg, flush=True)


bundle = ref_mod.build_reference(
    gtf=irlib.GTF, genome_build="GRCh38", annotation_version="gencode_v44",
    cache_dir=f"{PROC}/irshape_ref", want_genes=None, min_length=MIN_LENGTH,
    fasta_path=FASTA, mappability_bigwig=MAPPABILITY_BW, mappability_readlen=100,
)
print(f"reference: {len(bundle.introns)} long-tier introns", flush=True)

per_rail = {}
with open(f"{PROC}/engine_block2_junctions_longtier.tsv") as fh:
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

print("building exon index for GENCODE alt-3' sweep...", flush=True)
exidx = gtf_mod.exon_index(irlib.GTF)
polya_by_chrom = annotation_mod.load_polya_sites(POLYA_BED)
print("PolyASite sites loaded", flush=True)

by_chrom = defaultdict(list)
strand_of = {}
for iid, ref in bundle.introns.items():
    by_chrom[ref.chrom].append((iid, ref.start, ref.end, ref.gene_id))
    strand_of[iid] = ref.strand
for c in by_chrom:
    by_chrom[c].sort(key=lambda t: t[1])

polya_hits = annotation_mod.sweep_polya(by_chrom, polya_by_chrom, strand_of)
alt3_hits = annotation_mod.sweep_alt3(by_chrom, exidx)
print(f"introns with PolyASite site inside: {len(polya_hits)}", flush=True)
print(f"introns with GENCODE alt-3' site inside: {len(alt3_hits)}", flush=True)

print("scoring U12 motif candidates...", flush=True)
u12_flags = block2_mod.compute_u12_candidates(bundle.introns, FASTA)
print(f"U12 candidates flagged: {sum(u12_flags.values())}/{len(u12_flags)}", flush=True)

t0 = time.time()
block2_rows = []
n = 0
for iid, ref in bundle.introns.items():
    om, sm, small = bundle.other_mask[iid], bundle.same_mask[iid], bundle.small_mask[iid]
    gc_arr = bundle.gc_base.get(iid)
    map_arr = bundle.mappability_base.get(iid)
    for policy in ("classic", "best_perf"):
        row = block2_mod.compute_shape_row(ref, om, sm, small, gc_arr, map_arr, adapter, policy,
                                            polya_hits, alt3_hits)
        row["minor_intron_U12"] = u12_flags.get(iid, False)
        block2_rows.append(row)
    n += 1
    if n % 10000 == 0:
        print(f"  shape/context/ipa: {n}/{len(bundle.introns)} introns ({time.time() - t0:.1f}s)", flush=True)
adapter.close()
print(f"shape/context/ipa layer done in {time.time() - t0:.1f}s: {len(block2_rows)} rows", flush=True)

b2 = pd.DataFrame(block2_rows).set_index(["intron_id", "mask_policy"])
table = classic_table.set_index(["intron_id", "mask_policy"])

BLOCK2_COLS = ["uniformity", "cliff_score", "cliff_position", "shape_fittable", "shape_method",
               "gc_content", "mappability_score", "gc_transition_near_shape_feature", "shape_bias_flag",
               "ipa_cliff_score", "ipa_position", "ipa_flag", "ipa_annotation_support", "ipa_confidence",
               "retention_confidence", "polyA_site_present", "alt3ss_present", "minor_intron_U12"]
for col in BLOCK2_COLS:
    table[col] = b2[col]

table["IRratio_corrected"] = [
    block2_mod.apply_irratio_corrected(
        irc, pol, bool(ipaf) if ipaf == ipaf else False, float(ipac) if ipac == ipac else 0.0
    )
    for irc, pol, ipaf, ipac in zip(table["IRratio_classic"], table.index.get_level_values("mask_policy"),
                                     table["ipa_flag"], table["ipa_confidence"])
]
table["method"] = "classic_ratio+full_shape"
table = table.reset_index()

for name, dtype in schema_mod.COLUMN_DTYPES.items():
    table[name] = table[name].astype(dtype)
table = table[schema_mod.COLUMN_NAMES]

out_path = f"{RES}/engine_block2_longtier.tsv"
table.to_csv(out_path, sep="\t", index=False)
print(f"wrote {len(table)} rows ({len(table) // 2} introns x 2 mask policies) -> {out_path}", flush=True)

problems = schema_mod.validate(table)
print("contract violations:", problems if problems else "NONE", flush=True)

n_fittable = table[table["mask_policy"] == "best_perf"]["shape_fittable"].sum()
n_total = (table["mask_policy"] == "best_perf").sum()
print(f"shape_fittable (best_perf): {n_fittable}/{n_total} "
      f"({100 * n_fittable / n_total:.1f}%)", flush=True)
n_ipa = table[table["mask_policy"] == "best_perf"]["ipa_flag"].sum()
n_bias = table[table["mask_policy"] == "best_perf"]["shape_bias_flag"].sum()
print(f"ipa_flag (best_perf): {n_ipa}, shape_bias_flag (best_perf): {n_bias}", flush=True)
