#!/usr/bin/env python3
"""Engine Block 3, step 1 (SLURM CPU, LOCAL FILES ONLY, NO NETWORK) -- build
and cache the GENOME-WIDE, length_tier=="awkward_mid"-only irshape
ReferenceBundle, with GC content + mappability baked in as first-class
per-base reference tracks (same tracks Block 2 used for the long tier).

Scope: min_length=100, max_length=1000 (routing.py: length_tier=="awkward_mid"
for 100<=length<1000; 64,315 introns per results/intron_universe.tsv /
results/engine_block1_validation.md's routing table). `max_length` is a new
Engine-Block-3 parameter on irshape.reference.build_reference (backward
compatible, default None) -- without it, a min_length=100-only bundle would
also pull in all 116,504 long-tier introns and build mask/GC/mappability
arrays for them a second time (they're already cached under Block 2's
`minlen1000` scope key). Protein-coding, genome-wide (want_genes=None) --
matches Block 2's scope choice for the same reason (Part 3 validation needs
the full pooled long-read RETENTION/IPA population, which is genome-wide).

Mappability/FASTA sources: identical local assets Block 2 already fetched
(no new fetch needed here).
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
MIN_LENGTH = 100
MAX_LENGTH = 1000

os.makedirs(PROC, exist_ok=True)
assert os.path.exists(FASTA), f"missing FASTA: {FASTA}"
assert os.path.exists(MAPPABILITY_BW), f"missing mappability bigwig: {MAPPABILITY_BW}"

t0 = time.time()
bundle = ref_mod.build_reference(
    gtf=irlib.GTF, genome_build="GRCh38", annotation_version="gencode_v44",
    cache_dir=PROC, want_genes=None, min_length=MIN_LENGTH, max_length=MAX_LENGTH, force=True,
    fasta_path=FASTA, mappability_bigwig=MAPPABILITY_BW, mappability_readlen=100,
    mappability_source=MAPPABILITY_SOURCE,
)
print(f"reference bundle: {len(bundle.introns)} awkward_mid-tier introns "
      f"({time.time() - t0:.1f}s)", flush=True)
path = ref_mod.cache_path(PROC, "GRCh38", "gencode_v44", bundle.scope_key)
print(f"cached -> {path}", flush=True)
print(f"has GC: {bool(bundle.gc_base)}, has mappability: {bool(bundle.mappability_base)}, "
      f"mappability_readlen={bundle.mappability_readlen}", flush=True)

bad_tier = [iid for iid, ref in bundle.introns.items() if ref.length_tier != "awkward_mid"]
print(f"introns outside awkward_mid tier (expect 0): {len(bad_tier)}", flush=True)

n_tags = {}
for ref in bundle.introns.values():
    n_tags[ref.tag] = n_tags.get(ref.tag, 0) + 1
print(f"tag distribution: {n_tags}", flush=True)

sample_iid = next(iter(bundle.introns))
ref = bundle.introns[sample_iid]
print(f"sample intron {sample_iid}: length={ref.length}, "
      f"gc_base len={len(bundle.gc_base.get(sample_iid, []))}, "
      f"mappability_base len={len(bundle.mappability_base.get(sample_iid, []))}", flush=True)
