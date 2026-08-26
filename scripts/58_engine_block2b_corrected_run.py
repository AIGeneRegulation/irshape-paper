#!/usr/bin/env python3
"""Engine Block 2b (SLURM CPU, LOCAL BIGWIGS/FASTA/MAPPABILITY, NO NETWORK)
-- correctness fix, re-running the classic + shape/context/IPA layer with
the FIXED tools/irshape package (no engine change beyond removing the IPA
over-correction, see irshape/block2.py and SCHEMA.md's Block 2b addendum).

Reuses, unchanged from Block 2 (no re-fetch, same cache):
  - the cached long-tier ReferenceBundle (data/processed/irshape_ref/)
  - data/processed/engine_block2_junctions_longtier.tsv (junction counts are
    unaffected by the IPA fix)
None of the raw inputs (bigwig coverage, GTF, GC/mappability tracks,
PolyASite atlas, junction flat-file parse) changed -- only the DERIVED
columns (`IRratio_corrected`, `ipa_flag`/`ipa_confidence` retirement,
`ipa_candidate`) changed, so this is a genuine re-run of the fixed
computation, not a hand-patch of the old output.

Writes results/engine_block2b_corrected.tsv: schema-conformant, 2 rows/intron.
`ipa_flag`/`ipa_confidence` are always null (retired). `IRratio_corrected` on
best_perf rows now equals that row's own `IRratio_classic` exactly (no IPA
down-weight). `ipa_candidate` (new) is populated per SCHEMA.md's Block 2b
addendum.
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

BLOCK2B_COLS = ["uniformity", "cliff_score", "cliff_position", "shape_fittable", "shape_method",
                "gc_content", "mappability_score", "gc_transition_near_shape_feature", "shape_bias_flag",
                "ipa_cliff_score", "ipa_position", "ipa_annotation_support", "ipa_candidate",
                "retention_confidence", "polyA_site_present", "alt3ss_present", "minor_intron_U12"]
for col in BLOCK2B_COLS:
    table[col] = b2[col]
# ipa_flag / ipa_confidence: RETIRED (Block 2b) -- deliberately left null
# (schema.empty_table()'s default), never assigned here.

table["IRratio_corrected"] = [
    block2_mod.apply_irratio_corrected(irc, pol)
    for irc, pol in zip(table["IRratio_classic"], table.index.get_level_values("mask_policy"))
]
table["method"] = "classic_ratio+full_shape"
table = table.reset_index()

for name, dtype in schema_mod.COLUMN_DTYPES.items():
    table[name] = table[name].astype(dtype)
table = table[schema_mod.COLUMN_NAMES]

out_path = f"{RES}/engine_block2b_corrected.tsv"
table.to_csv(out_path, sep="\t", index=False)
print(f"wrote {len(table)} rows ({len(table) // 2} introns x 2 mask policies) -> {out_path}", flush=True)

problems = schema_mod.validate(table)
print("contract violations:", problems if problems else "NONE", flush=True)

bp = table[table["mask_policy"] == "best_perf"]
n_fittable = bp["shape_fittable"].sum()
n_total = len(bp)
print(f"shape_fittable (best_perf): {n_fittable}/{n_total} ({100 * n_fittable / n_total:.1f}%)", flush=True)
print(f"ipa_flag all-null: {bp['ipa_flag'].isna().all()}; "
      f"ipa_confidence all-null: {bp['ipa_confidence'].isna().all()}", flush=True)
n_candidate = bp["ipa_candidate"].sum()
print(f"ipa_candidate (best_perf): {n_candidate}", flush=True)

mismatch = bp[(bp["IRratio_classic"].notna()) & (bp["IRratio_corrected"].notna())
              & (bp["IRratio_classic"] != bp["IRratio_corrected"])]
print(f"best_perf rows where IRratio_corrected != IRratio_classic (both non-null): {len(mismatch)} "
      f"(expected 0)", flush=True)
