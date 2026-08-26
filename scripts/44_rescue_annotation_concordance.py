#!/usr/bin/env python3
"""RESCUE Part 4 (SLURM, local files only after one login-node flat-file fetch) --
annotation-based IPA-site flagging, which needs NO coverage fit at all (works for any
length, any mask density) if it localizes the IPA site well enough to trust on its own.

Two annotation sources, one fetched, one already local:
  - PolyASite 2.0 human atlas (data/external/polyasite/atlas.clusters.2.0.GRCh38.96.bed.gz)
    -- one-shot flat-file wget on the login node (verified 200 OK / ~14MB before fetching,
    per CLAUDE.md's file-fetch-vs-API-loop rule), 569,005 poly(A) site clusters genome-wide,
    representative position parsed from column 4 ("chrom:pos:strand").
  - GENCODE alt-3'/alt-end sites: NOT fetched -- derived from the SAME local
    gencode.v44.annotation.gtf already used everywhere else (irlib.exon_index()), as
    same-gene exon boundaries from NON-MANE transcripts that fall strictly inside the
    MANE-transcript intron. This is exactly what the corrected mask already KEEPS
    (same-gene alt-isoform exons are not subtracted) -- here we extract the boundary
    positions themselves rather than just keeping the coverage.

Output: results/rescue_annotation_concordance.tsv (per-intron, universe-wide reach table)
Plus a printed concordance analysis for the long-read IPA-confirmed set, directly
comparable to Part 2's short-read-cliff concordance (~52% within 500bp, A549-only).
"""
import os, sys, gzip, statistics
from collections import defaultdict
sys.path.insert(0, os.path.dirname(__file__))
import irlib

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
POLYA_BED = f"{ROOT}/data/external/polyasite/atlas.clusters.2.0.GRCh38.96.bed.gz"

# ---- 1. load PolyASite sites, per-chrom sorted (pos, strand) ----
polya_by_chrom = defaultdict(list)
n_polya = 0
with gzip.open(POLYA_BED, "rt") as fh:
    for line in fh:
        f = line.rstrip("\n").split("\t")
        c = f[0]
        if not (c.isdigit() or c in ("X", "Y")):
            continue
        chrom = "chr" + c
        pos = int(f[3].split(":")[1])
        strand = f[5]
        polya_by_chrom[chrom].append((pos, strand))
        n_polya += 1
for c in polya_by_chrom:
    polya_by_chrom[c].sort()
print(f"PolyASite sites loaded (standard chroms): {n_polya}", flush=True)

# ---- 2. universe + gene_id (own_gid, for alt-3' same-gene lookup) ----
universe = []   # (iid, gene, gene_id, chrom, start, end, strand)
with open(f"{RES}/intron_universe.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        universe.append((f[ci["intron_id"]], f[ci["gene"]], f[ci["gene_id"]], f[ci["chrom"]],
                          int(f[ci["start"]]), int(f[ci["end"]]), f[ci["strand"]]))
print(f"universe: {len(universe)} introns", flush=True)

# ---- 3. exon index (genome-wide, all transcripts) for GENCODE alt-3' boundaries ----
print("building exon index...", flush=True)
exidx = irlib.exon_index()

by_chrom = defaultdict(list)
for (iid, gene, gid, chrom, istart, iend, strand) in universe:
    by_chrom[chrom].append((iid, istart, iend, gid))

def sweep_sites(items_sorted, sites_sorted, strand_of, want_strand_match=True):
    """items_sorted: [(iid,istart,iend,gid)] sorted by istart.
    sites_sorted: [(pos,strand)] sorted by pos.
    Returns {iid: [pos,...]} of site positions strictly inside (istart,iend)."""
    n = len(sites_sorted)
    lo = 0
    out = {}
    for (iid, istart, iend, gid) in items_sorted:
        while lo < n and sites_sorted[lo][0] < istart:
            lo += 1
        hits = []
        j = lo
        while j < n and sites_sorted[j][0] <= iend:
            pos, sstrand = sites_sorted[j]
            if not want_strand_match or sstrand == strand_of[iid]:
                hits.append(pos)
            j += 1
        if hits:
            out[iid] = hits
    return out

def sweep_altexons(items_sorted, exons_sorted):
    """Two-pointer sweep (same shape as irlib.mask_introns_sorted) -- for each intron,
    collect OTHER-transcript-of-the-SAME-gene exon boundary positions (start or end)
    that fall STRICTLY inside (istart, iend), excluding the intron's own boundaries."""
    n = len(exons_sorted)
    lo = 0
    out = {}
    for (iid, istart, iend, own_gid) in items_sorted:
        while lo < n and exons_sorted[lo][1] < istart:
            lo += 1
        hits = []
        j = lo
        while j < n and exons_sorted[j][0] <= iend:
            s, e, gid = exons_sorted[j]
            if gid == own_gid:
                if istart < s < iend:
                    hits.append(s)
                if istart < e < iend:
                    hits.append(e)
            j += 1
        if hits:
            out[iid] = sorted(set(hits))
    return out

strand_of = {iid: strand for (iid, gene, gid, chrom, istart, iend, strand) in universe}
polya_hits, alt3_hits = {}, {}
for chrom, items in by_chrom.items():
    items.sort(key=lambda t: t[1])
    polya_hits.update(sweep_sites(items, polya_by_chrom.get(chrom, []), strand_of))
    alt3_hits.update(sweep_altexons(items, exidx.get(chrom, [])))
print(f"introns with >=1 same-strand PolyASite site inside: {len(polya_hits)}", flush=True)
print(f"introns with >=1 GENCODE alt-3' (other-transcript exon boundary) inside: {len(alt3_hits)}",
      flush=True)

# ---- 4. universe-wide reach table ----
pooled_cls = {}
with open(f"{RES}/shape_longread_labels_pooled.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        pooled_cls[f[ci["intron_id"]]] = f[ci["pooled_cls"]]

out = open(f"{RES}/rescue_annotation_concordance.tsv", "w")
out.write("intron_id\tgene\tchrom\tstart\tend\tstrand\tlength\tpooled_cls\t"
          "n_polya_sites\tn_alt3_sites\thas_any_annotation\n")
n_any = 0
by_cls_any = defaultdict(int); by_cls_tot = defaultdict(int)
for (iid, gene, gid, chrom, istart, iend, strand) in universe:
    L = iend - istart + 1
    npo = len(polya_hits.get(iid, []))
    nal = len(alt3_hits.get(iid, []))
    has_any = (npo > 0 or nal > 0)
    raw_cls = pooled_cls.get(iid, "OTHER")
    cls = "background" if raw_cls in ("OTHER", "CONFLICT") else raw_cls
    out.write(f"{iid}\t{gene}\t{chrom}\t{istart}\t{iend}\t{strand}\t{L}\t{cls}\t{npo}\t{nal}\t{has_any}\n")
    if has_any:
        n_any += 1
        by_cls_any[cls] += 1
    by_cls_tot[cls] += 1
out.close()
print(f"\nuniverse-wide annotation reach: {n_any}/{len(universe)} ({100*n_any/len(universe):.1f}%) "
      f"introns carry >=1 annotated internal poly(A)/alt-3' site (PolyASite OR GENCODE alt-3')",
      flush=True)
for cls in ["RETENTION", "IPA", "background"]:
    a, t = by_cls_any.get(cls, 0), by_cls_tot.get(cls, 0)
    print(f"  {cls:12s} {a:6d}/{t:7d} ({100*a/t if t else 0:.1f}%) have an annotated internal site",
          flush=True)

# ---- 5. concordance vs long-read internal-end position, A549 IPA-confident set
#         (SAME set Part 2 of the original characterization used: MIN_INFORMATIVE=15,
#         DOMINANCE_FRAC=0.7, A549-only -- so this is directly comparable to the
#         already-reported ~52.4% cliff-position-within-500bp figure) ----
MIN_INFORMATIVE, DOMINANCE_FRAC = 15, 0.7
ipa_a549 = []
with open(f"{RES}/shape_longread_labels_A549.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        ns, nie, nsp = int(f[ci["n_spanning"]]), int(f[ci["n_internal_end"]]), int(f[ci["n_spliced"]])
        tot = ns + nie + nsp
        if tot < MIN_INFORMATIVE or nie / tot < DOMINANCE_FRAC:
            continue
        med = f[ci["internal_end_median_pos"]]
        if med == "":
            continue
        ipa_a549.append(dict(intron_id=f[ci["intron_id"]], median_pos=int(float(med))))
print(f"\nA549 IPA-confident introns with a defined internal-end median position: {len(ipa_a549)}",
      flush=True)

def min_dist(pos, hitlist):
    if not hitlist:
        return None
    return min(abs(pos - h) for h in hitlist)

dist_polya, dist_alt3, dist_union = [], [], []
for r in ipa_a549:
    iid, pos = r["intron_id"], r["median_pos"]
    hp = polya_hits.get(iid, [])
    ha = alt3_hits.get(iid, [])
    hu = hp + ha
    dp = min_dist(pos, hp); da = min_dist(pos, ha); du = min_dist(pos, hu)
    if dp is not None: dist_polya.append(dp)
    if da is not None: dist_alt3.append(da)
    if du is not None: dist_union.append(du)

print("\n=== concordance: annotated site vs long-read internal-end position (A549 IPA-confident) ===")
for label, dists in [("PolyASite only", dist_polya), ("GENCODE alt-3' only", dist_alt3),
                       ("union (either)", dist_union)]:
    n = len(dists)
    if n == 0:
        print(f"  {label:22s} n_with_any_site=0")
        continue
    w100 = sum(1 for d in dists if d <= 100)
    w500 = sum(1 for d in dists if d <= 500)
    w1000 = sum(1 for d in dists if d <= 1000)
    print(f"  {label:22s} n_with_any_site={n:5d}/{len(ipa_a549)} ({100*n/len(ipa_a549):.1f}% coverage)  "
          f"median_dist={statistics.median(dists):.0f}bp  "
          f"within100bp={100*w100/n:.1f}%  within500bp={100*w500/n:.1f}%  within1000bp={100*w1000/n:.1f}%")
print("  (compare to the short-read-cliff-position match already established: 52.4% within 500bp, "
      "n=1851, results/shape_longread_profiles_A549.tsv)")

print("\ndone: wrote results/rescue_annotation_concordance.tsv", flush=True)
