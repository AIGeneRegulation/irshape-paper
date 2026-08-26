#!/usr/bin/env python3
"""MASK Part 3 (SLURM, megadepth + local A549 bigwigs) -- the cost of unmasking
SAME_GENE_OVERLAP positions: does it recover real signal, or does it let alt-isoform-exon
reads masquerade as intronic retention coverage and FALSELY inflate the IRratio?

Ground truth for "is this inflation real": A549-SPECIFIC long-read PIR_LR = n_spanning /
(n_spanning + n_spliced) from results/shape_longread_labels_A549.tsv -- deliberately the
SAME-SAMPLE long-read evidence, not the pooled cross-line call. IR is cell-type-specific
(per this task's framing); a locus can be pooled-RETENTION-confident from HEYA8/Hct116
while A549 itself shows little retention -- that is a real biological difference, not a
measurement error, so comparing an A549 SHORT-READ measurement against A549's OWN
long-read truth is the only fair test of whether unmasking distorts the MEASUREMENT
itself (as opposed to just surfacing genuine cross-line variability).

For each of the 311 MASK_HEAVY-unfittable pooled-RETENTION introns, compute a plain
(non-binned -- IRratio doesn't need bins) whole-intron IRratio under:
  baseline free positions (P1)  vs  baseline + SAME_GENE_OVERLAP free positions (P2)
using the corrected-mask machinery (irlib.mask_categories_sorted) and the reused local
A549 bigwigs + pre-parsed junction depth flat file (no new fetch).

Output: results/mask_unmask_cost.tsv
"""
import os, sys, statistics
from collections import defaultdict
sys.path.insert(0, os.path.dirname(__file__))
import irlib

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
RAWDIR = f"{ROOT}/data/raw/a549_fraction"
PROC = f"{ROOT}/data/processed"

ALL_SRR = irlib.A549["nucleus"]["srr"] + irlib.A549["cytosol"]["srr"]
INFLATION_THRESH = 0.10     # abs delta IRratio to call "meaningfully changed"
PIR_SUPPORT_THRESH = 0.30   # A549 long-read PIR at/above this = real support

# ---- 1. target: the 311 MASK_HEAVY-unfittable pooled-RETENTION introns ----
target_genes = {}
with open(f"{RES}/shape_shortread_metrics_pooled_sweep.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        if f[ci["setting"]] != "LENIENT" or f[ci["pooled_cls"]] != "RETENTION":
            continue
        if f[ci["insufficient_bins"]] == "True" and int(f[ci["n_bins"]]) > 0:
            target_genes[f[ci["intron_id"]]] = f[ci["gene"]]
print(f"target: {len(target_genes)} MASK_HEAVY-unfittable pooled-RETENTION introns", flush=True)

coords = {}
with open(f"{RES}/shape_longread_labels_pooled.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        if f[ci["intron_id"]] in target_genes:
            coords[f[ci["intron_id"]]] = (f[ci["chrom"]], int(f[ci["start"]]), int(f[ci["end"]]),
                                            f[ci["strand"]])

spans = irlib.gene_spans(want_genes=set(target_genes.values()))
gene_id_of = {iid: spans.get(g, (None,)*5)[4] for iid, g in target_genes.items()}
coords = {iid: v for iid, v in coords.items() if gene_id_of.get(iid) is not None}
print(f"gene_id resolved: {len(coords)}/{len(target_genes)}", flush=True)

# ---- 2. A549-specific long-read PIR ----
pir_a549 = {}
with open(f"{RES}/shape_longread_labels_A549.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        iid = f[ci["intron_id"]]
        if iid not in coords:
            continue
        ns, nsp = int(f[ci["n_spanning"]]), int(f[ci["n_spliced"]])
        if ns + nsp > 0:
            pir_a549[iid] = dict(pir=ns / (ns + nsp), n=ns + nsp)
print(f"A549-specific long-read PIR available for: {len(pir_a549)}/{len(coords)} target introns "
      f"(the rest have zero A549 spanning+spliced dRNA evidence -- likely predominantly "
      f"HEYA8/Hct116-confirmed loci with little A549 dRNA depth at this locus)", flush=True)

# ---- 3. mask categories -> P1 (baseline) and P2 (+SAME_GENE_OVERLAP) free intervals ----
print("building exon index...", flush=True)
exidx = irlib.exon_index()
smallrna_spans = irlib.gene_type_spans(want_types={"snoRNA", "miRNA"})
smallrna_gene_ids = {gid for lst in smallrna_spans.values() for (s, e, gid) in lst}

by_chrom = defaultdict(list)
for iid, (chrom, istart, iend, strand) in coords.items():
    by_chrom[chrom].append((iid, istart, iend, gene_id_of[iid]))
cat_of = {}
for chrom, items in by_chrom.items():
    items.sort(key=lambda t: t[1])
    cat_of.update(irlib.mask_categories_sorted(items, exidx.get(chrom, []), smallrna_gene_ids))

def rle_true(mask_bool, offset):
    import numpy as np
    idx = np.flatnonzero(mask_bool)
    if len(idx) == 0:
        return []
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.concatenate(([idx[0]], idx[breaks + 1]))
    ends = np.concatenate((idx[breaks], [idx[-1]]))
    return [(offset + int(s), offset + int(e)) for s, e in zip(starts, ends)]

bed_rows = []
for iid, (chrom, istart, iend, strand) in coords.items():
    cat = cat_of[iid]
    for policy, mask_bool in [("P1_BASELINE", cat == 0), ("P2_PLUS_SAME_GENE", (cat == 0) | (cat == 2))]:
        for (s, e) in rle_true(mask_bool, istart):
            bed_rows.append((chrom, s - 1, e, f"{policy}|{iid}"))
bed_rows.sort(key=lambda x: (x[0], x[1]))
bed_path = f"{PROC}/mask_unmask_cost.bed"
with open(bed_path, "w") as fh:
    for chrom, bs, be, name in bed_rows:
        fh.write(f"{chrom}\t{bs}\t{be}\t{name}\n")
print(f"whole-intron 2-policy BED: {len(bed_rows)} intervals", flush=True)

# ---- 4. megadepth + aggregate to one coverage number per (policy,iid) ----
cov_per_srr = []
for srr in ALL_SRR:
    cm = irlib.megadepth_mean(f"{RAWDIR}/{srr}.bw", bed_path, timeout=900)
    cov_per_srr.append(cm)
    print(f"  megadepth {srr}: {len(cm)} intervals", flush=True)
os.remove(bed_path)

interval_mean = {}
for key in set().union(*[d.keys() for d in cov_per_srr]):
    vals = [d[key] for d in cov_per_srr if key in d and d[key] == d[key]]
    interval_mean[key] = statistics.mean(vals) if vals else float("nan")

parts = defaultdict(list)
for chrom, bs, be, name in bed_rows:
    policy, iid = name.split("|", 1)
    parts[(policy, iid)].append(((chrom, bs, be), be - bs))
cov = {}
for key, plist in parts.items():
    num = den = 0.0
    for (ivl, ln) in plist:
        c = interval_mean.get(ivl)
        if c is not None and c == c:
            num += c * ln; den += ln
    cov[key] = (num / den) if den else float("nan")

# ---- 5. junction depth (reuse pre-parsed flat file) ----
jnc = {}
with open(f"{RAWDIR}/junctions_genomewide.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    rail_cols = [i for i, h in enumerate(hdr) if h.startswith("jnc_")]
    for line in fh:
        f = line.rstrip("\n").split("\t")
        if f[0] in coords:
            jnc[f[0]] = statistics.mean(int(f[i]) for i in rail_cols)

# ---- 6. IRratio per policy + inflation classification ----
# IMPORTANT correction found while running this: the baseline (P1) whole-intron IRratio is
# UNCOMPUTABLE for the vast majority of these 311 (median baseline free fraction = 0.0%,
# only 6/311 have ANY baseline free bp at all -- these introns are not "somewhat masked",
# they are ALMOST ENTIRELY masked at baseline). So a "delta = IR_P2 - IR_P1" framing is
# undefined for ~98% of them; there is no "before" measurement to subtract from. The
# meaningful cost question is instead: for introns where P2 (+SAME_GENE_OVERLAP) makes a
# measurement possible AT ALL, does that P2 measurement agree with A549's own long-read
# truth, or does it read falsely high?
out = open(f"{RES}/mask_unmask_cost.tsv", "w")
out.write("intron_id\tgene\tIRratio_P1_baseline\tIRratio_P2_plus_same_gene\t"
          "pir_lr_A549\tpir_lr_A549_n\tverdict\n")
counts = defaultdict(int)
ir2_by_verdict = defaultdict(list)
for iid in coords:
    gene = target_genes[iid]
    c1 = cov.get(("P1_BASELINE", iid), float("nan"))
    c2 = cov.get(("P2_PLUS_SAME_GENE", iid), float("nan"))
    j = jnc.get(iid, 0.0)
    ir1 = c1 / (c1 + j) if (c1 == c1 and (c1 + j) > 0) else float("nan")
    ir2 = c2 / (c2 + j) if (c2 == c2 and (c2 + j) > 0) else float("nan")
    pir_info = pir_a549.get(iid)
    if ir2 != ir2:
        verdict = "P2_ALSO_UNCOMPUTABLE"   # same-gene unmask still not enough to measure at all
    elif pir_info is None:
        verdict = "UNVERIFIABLE_NO_A549_LR"
    elif ir2 >= 0.5 and pir_info["pir"] < PIR_SUPPORT_THRESH:
        verdict = "FALSE_INFLATION"        # P2 claims retention; A549's own long read disagrees
    elif ir2 >= 0.3 and pir_info["pir"] >= PIR_SUPPORT_THRESH:
        verdict = "GENUINE_RECOVERY"       # both agree there is real retention signal
    elif ir2 < 0.3 and pir_info["pir"] < PIR_SUPPORT_THRESH:
        verdict = "CONCORDANT_LOW"         # both agree this locus isn't much retained in A549
    else:
        verdict = "AMBIGUOUS"
    counts[verdict] += 1
    if ir2 == ir2:
        ir2_by_verdict[verdict].append(ir2)
    pir_s = f"{pir_info['pir']:.3f}" if pir_info else ""
    pir_n = pir_info["n"] if pir_info else ""
    out.write(f"{iid}\t{gene}\t{ir1 if ir1==ir1 else ''}\t{ir2 if ir2==ir2 else ''}\t"
              f"{pir_s}\t{pir_n}\t{verdict}\n")
out.close()

print(f"\n=== unmasking cost verdict (n={len(coords)} target introns) ===")
for v in ["GENUINE_RECOVERY", "FALSE_INFLATION", "CONCORDANT_LOW", "AMBIGUOUS",
          "UNVERIFIABLE_NO_A549_LR", "P2_ALSO_UNCOMPUTABLE"]:
    n = counts.get(v, 0)
    med = f"{statistics.median(ir2_by_verdict[v]):.3f}" if ir2_by_verdict.get(v) else "NA"
    print(f"  {v:26s} {n:4d} ({100*n/len(coords):.1f}%)   median_IRratio_P2={med}")
print(f"\nnet (of the {counts.get('GENUINE_RECOVERY',0)+counts.get('FALSE_INFLATION',0)} introns "
      f"where a P2 measurement AND A549 long-read truth both exist and disagree/agree clearly): "
      f"GENUINE_RECOVERY={counts.get('GENUINE_RECOVERY',0)} vs FALSE_INFLATION={counts.get('FALSE_INFLATION',0)}",
      flush=True)
print("\ndone: wrote results/mask_unmask_cost.tsv", flush=True)
