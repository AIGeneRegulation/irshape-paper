#!/usr/bin/env python3
"""Engine Block 2, step 1 (SLURM CPU, LOCAL FILES ONLY, NO NETWORK) -- build
and cache the GENOME-WIDE, length_tier=="long"-only irshape ReferenceBundle,
with GC content + mappability baked in as first-class per-base reference
tracks (Block 2 Part 1).

Scope: min_length=1000 (matches Block 1's routing.py: length_tier=="long" for
length>=1000bp; 116,504 introns per results/engine_block1_validation.md).
Protein-coding, genome-wide (want_genes=None) -- NOT restricted to Block 1's
438-gene validation panel, since Part 6's validation needs the full pooled
long-read RETENTION/IPA population (which is genome-wide).

Mappability: UCSC's mirror of the Hoffman-lab Umap k100 multi-read
mappability track for GRCh38, fetched one-shot on the login node after a HEAD
check (see tools/irshape/irshape/reference.py module docstring for the URL
and the k100-vs-101bp-readlen justification) ->
data/external/mappability/k100.Umap.MultiTrackMappability.bw
GC: from the local GRCh38 primary-assembly FASTA already used by the
ir-longread-project (same one irlib.GTF's annotation matches).
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import irlib  # noqa: E402
from irshape import reference as ref_mod  # noqa: E402

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
PROC = f"{ROOT}/data/processed/irshape_ref"
FASTA = os.environ.get("IR_LONGREAD_ROOT", ".") + "/data/annotations/GRCh38.primary_assembly.genome.fa"
MAPPABILITY_BW = f"{ROOT}/data/external/mappability/k100.Umap.MultiTrackMappability.bw"
MAPPABILITY_SOURCE = ("https://hgdownload.soe.ucsc.edu/gbdb/hg38/hoffmanMappability/"
                      "k100.Umap.MultiTrackMappability.bw (UCSC mirror of Hoffman-lab Umap k100)")
MIN_LENGTH = 1000

os.makedirs(PROC, exist_ok=True)
assert os.path.exists(FASTA), f"missing FASTA: {FASTA}"
assert os.path.exists(MAPPABILITY_BW), f"missing mappability bigwig: {MAPPABILITY_BW}"

t0 = time.time()
bundle = ref_mod.build_reference(
    gtf=irlib.GTF, genome_build="GRCh38", annotation_version="gencode_v44",
    cache_dir=PROC, want_genes=None, min_length=MIN_LENGTH, force=True,
    fasta_path=FASTA, mappability_bigwig=MAPPABILITY_BW, mappability_readlen=100,
    mappability_source=MAPPABILITY_SOURCE,
)
print(f"reference bundle: {len(bundle.introns)} long-tier introns "
      f"({time.time() - t0:.1f}s)", flush=True)
path = ref_mod.cache_path(PROC, "GRCh38", "gencode_v44", bundle.scope_key)
print(f"cached -> {path}", flush=True)
print(f"has GC: {bool(bundle.gc_base)}, has mappability: {bool(bundle.mappability_base)}, "
      f"mappability_readlen={bundle.mappability_readlen}", flush=True)

n_tags = {}
for ref in bundle.introns.values():
    n_tags[ref.tag] = n_tags.get(ref.tag, 0) + 1
print(f"tag distribution: {n_tags}", flush=True)

# sanity: GC/mappability arrays' length matches intron length
sample_iid = next(iter(bundle.introns))
ref = bundle.introns[sample_iid]
print(f"sample intron {sample_iid}: length={ref.length}, "
      f"gc_base len={len(bundle.gc_base.get(sample_iid, []))}, "
      f"mappability_base len={len(bundle.mappability_base.get(sample_iid, []))}", flush=True)
