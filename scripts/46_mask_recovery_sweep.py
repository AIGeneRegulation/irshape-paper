#!/usr/bin/env python3
"""MASK Part 2 (SLURM, megadepth + local A549 bigwigs) -- recoverability of shape-
unfittable RETENTION introns under progressively less aggressive mask policies, and
whether the recovered introns' uniformity metric still separates retention from IPA
(does relaxing the mask recover signal, or just add noise?).

Policies (small sweep, none committed as final):
  P1 BASELINE   : current corrected mask (cat==0 free) -- other-gene exon overlap masked,
                  regardless of same-gene/snoRNA-miRNA status. This is what's in irlib.py
                  today.
  P2 +SAME_GENE : ALSO free positions in category SAME_GENE_OVERLAP (masked bases that
                  also overlap a same-gene alt-isoform exon at a nested/overlapping locus)
  P3 +SNORNA    : ALSO free positions in category SNORNA_MIRNA_HOST (on top of P2)
  P4 "most permissive: other-gene exons + low-mappability" -- NOT separately computable:
                  we have no local low-mappability/repeat track (out of scope per this
                  task's reuse-only list), and with that term absent, "most permissive"
                  reduces to exactly P3's masked set (only pure OTHER_GENE stays masked).
                  Reported as identical to P3, not silently skipped.

Binning matches the LENIENT operating point from shape_evidence_final.md: NBIN=
clip(L//15,4,30), MIN_RAW_LEN=20, MIN_BIN_FRAC=0.25, MIN_VALID_BINS=3.

Target = the 311 MASK_HEAVY-unfittable pooled-RETENTION introns (script 45's target,
recomputed here) + ALL 2,304 pooled-IPA introns (recomputed under every policy too, for a
fair apples-to-apples AUC -- reusing only the baseline IPA numbers would compare
newly-relaxed RETENTION against baseline-masked IPA, which is not a fair comparison).

Output: results/mask_recovery_sweep.tsv
"""
import os, sys, bisect, statistics
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import irlib

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
RAWDIR = f"{ROOT}/data/raw/a549_fraction"
PROC = f"{ROOT}/data/processed"

ALL_SRR = irlib.A549["nucleus"]["srr"] + irlib.A549["cytosol"]["srr"]
NBIN_DIV, NBIN_LO, NBIN_HI = 15, 4, 30
MIN_RAW_LEN, MIN_BIN_FRAC, MIN_VALID_BINS = 20, 0.25, 3
POLICIES = ["P1_BASELINE", "P2_PLUS_SAME_GENE", "P3_PLUS_SNORNA"]

def policy_mask(cat, policy):
    if policy == "P1_BASELINE":
        return cat == 0
    elif policy == "P2_PLUS_SAME_GENE":
        return (cat == 0) | (cat == 2)
    else:
        return (cat == 0) | (cat == 2) | (cat == 3)

# ---- 1. target introns: 311 MASK_HEAVY RETENTION + 2304 IPA (pooled) ----
mask_heavy_ret = set()
with open(f"{RES}/shape_shortread_metrics_pooled_sweep.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        if f[ci["setting"]] != "LENIENT" or f[ci["pooled_cls"]] != "RETENTION":
            continue
        if f[ci["insufficient_bins"]] == "True" and int(f[ci["n_bins"]]) > 0:
            mask_heavy_ret.add(f[ci["intron_id"]])
print(f"MASK_HEAVY-unfittable pooled-RETENTION target: {len(mask_heavy_ret)}", flush=True)

panel = {}
with open(f"{RES}/shape_longread_labels_pooled.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        iid, cls = f[ci["intron_id"]], f[ci["pooled_cls"]]
        if iid in mask_heavy_ret:
            role = "RETENTION_TARGET"
        elif cls == "IPA":
            role = "IPA"
        else:
            continue
        panel[iid] = dict(gene=f[ci["gene"]], chrom=f[ci["chrom"]], start=int(f[ci["start"]]),
                           end=int(f[ci["end"]]), strand=f[ci["strand"]], role=role)
print(f"panel: {sum(1 for v in panel.values() if v['role']=='RETENTION_TARGET')} RETENTION_TARGET, "
      f"{sum(1 for v in panel.values() if v['role']=='IPA')} IPA", flush=True)

# ---- 2. gene_id, exon index, smallRNA gene_ids, per-base categories ----
spans = irlib.gene_spans(want_genes={v["gene"] for v in panel.values()})
for iid, r in panel.items():
    r["gene_id"] = spans.get(r["gene"], (None,)*5)[4]
panel = {iid: r for iid, r in panel.items() if r["gene_id"] is not None}

print("building exon index...", flush=True)
exidx = irlib.exon_index()
smallrna_spans = irlib.gene_type_spans(want_types={"snoRNA", "miRNA"})
smallrna_gene_ids = {gid for lst in smallrna_spans.values() for (s, e, gid) in lst}

by_chrom = defaultdict(list)
for iid, r in panel.items():
    by_chrom[r["chrom"]].append((iid, r["start"], r["end"], r["gene_id"]))
cat_of = {}
for chrom, items in by_chrom.items():
    items.sort(key=lambda t: t[1])
    cat_of.update(irlib.mask_categories_sorted(items, exidx.get(chrom, []), smallrna_gene_ids))
print(f"categorized {len(cat_of)} introns", flush=True)

# ---- 3. build bins x policies -> BED (RLE of the policy-specific free mask per bin) ----
def rle_true(mask_bool, offset):
    idx = np.flatnonzero(mask_bool)
    if len(idx) == 0:
        return []
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.concatenate(([idx[0]], idx[breaks + 1]))
    ends = np.concatenate((idx[breaks], [idx[-1]]))
    return [(offset + int(s), offset + int(e)) for s, e in zip(starts, ends)]

bed_rows = []
bin_raw_len = {}     # (policy,iid,bin) -> raw len
bin_kept_len = {}    # (policy,iid,bin) -> kept len
nbin_of = {}
for iid, r in panel.items():
    istart, iend, chrom = r["start"], r["end"], r["chrom"]
    L = iend - istart + 1
    cat = cat_of.get(iid)
    if cat is None or L < MIN_RAW_LEN:
        nbin_of[iid] = 0
        continue
    nbin = max(NBIN_LO, min(NBIN_HI, L // NBIN_DIV))
    nbin_of[iid] = nbin
    for policy in POLICIES:
        free_bool = policy_mask(cat, policy)
        for b in range(nbin):
            bs_g = istart + (b * L) // nbin
            be_g = istart + ((b + 1) * L) // nbin - 1
            if b == nbin - 1:
                be_g = iend
            raw_len = be_g - bs_g + 1
            sl = free_bool[bs_g - istart: be_g - istart + 1]
            kept_len = int(sl.sum())
            bin_raw_len[(policy, iid, b)] = raw_len
            bin_kept_len[(policy, iid, b)] = kept_len
            if kept_len > 0:
                for (s, e) in rle_true(sl, bs_g):
                    bed_rows.append((chrom, s - 1, e, f"{policy}|{iid}#{b}"))

bed_rows.sort(key=lambda x: (x[0], x[1]))
bed_path = f"{PROC}/mask_recovery_bins.bed"
with open(bed_path, "w") as fh:
    for chrom, bs, be, name in bed_rows:
        fh.write(f"{chrom}\t{bs}\t{be}\t{name}\n")
print(f"combined BED (3 policies): {len(bed_rows)} intervals", flush=True)

# ---- 4. megadepth over 4 local A549 bigwigs (one pass per bigwig, all 3 policies at once) ----
cov_per_srr = []
for srr in ALL_SRR:
    cm = irlib.megadepth_mean(f"{RAWDIR}/{srr}.bw", bed_path, timeout=1800)
    cov_per_srr.append(cm)
    print(f"  megadepth {srr}: {len(cm)} intervals", flush=True)
os.remove(bed_path)

interval_mean = {}
for key in set().union(*[d.keys() for d in cov_per_srr]):
    vals = [d[key] for d in cov_per_srr if key in d and d[key] == d[key]]
    interval_mean[key] = statistics.mean(vals) if vals else float("nan")

bin_parts = {}
for chrom, bs, be, name in bed_rows:
    tag, rest = name.split("|", 1)
    iid, b = rest.rsplit("#", 1)
    bin_parts.setdefault((tag, iid, int(b)), []).append(((chrom, bs, be), be - bs))
bin_cov = {}
for key, parts in bin_parts.items():
    num = den = 0.0
    for (ivl, ln) in parts:
        c = interval_mean.get(ivl)
        if c is not None and c == c:
            num += c * ln; den += ln
    bin_cov[key] = (num / den) if den else float("nan")

# ---- 5. per-intron x per-policy shape metrics ----
def linreg_slope(xs, ys):
    n = len(xs)
    mx = sum(xs) / n; my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0

out = open(f"{RES}/mask_recovery_sweep.tsv", "w")
out.write("policy\tintron_id\tgene\trole\tn_bins\tn_valid_bins\tmean_cov\tgradient_score\t"
          "cliff_score\tuniformity\tfittable\n")
results_by_policy = {p: [] for p in POLICIES}
for policy in POLICIES:
    for iid, r in panel.items():
        istart, iend, strand = r["start"], r["end"], r["strand"]
        L = iend - istart + 1
        nbin = nbin_of.get(iid, 0)
        if nbin == 0:
            out.write(f"{policy}\t{iid}\t{r['gene']}\t{r['role']}\t0\t0\t\t\t\t\tFalse\n")
            continue
        profile = []
        for b in range(nbin):
            raw_len = bin_raw_len.get((policy, iid, b), 0)
            kept_len = bin_kept_len.get((policy, iid, b), 0)
            cov = bin_cov.get((policy, iid, b), float("nan"))
            frac = (kept_len / raw_len) if raw_len > 0 else 0.0
            valid = (raw_len > 0) and (cov == cov) and (frac >= MIN_BIN_FRAC)
            bs_g = istart + (b * L) // nbin
            be_g = istart + ((b + 1) * L) // nbin - 1
            if b == nbin - 1:
                be_g = iend
            profile.append((valid, cov))
        if strand == "-":
            profile = profile[::-1]
        valid_idx = [i for i, (v, c) in enumerate(profile) if v]
        n_valid = len(valid_idx)
        if n_valid < MIN_VALID_BINS:
            out.write(f"{policy}\t{iid}\t{r['gene']}\t{r['role']}\t{nbin}\t{n_valid}\t\t\t\t\tFalse\n")
            continue
        xs = list(range(n_valid))
        ys = [profile[i][1] for i in valid_idx]
        mean_cov = statistics.mean(ys)
        slope = linreg_slope(xs, ys)
        gradient_score = slope / mean_cov if mean_cov > 0 else 0.0
        sd = statistics.pstdev(ys)
        uniformity = max(0.0, 1.0 - sd / mean_cov) if mean_cov > 0 else 0.0
        cliff_score = 0.0
        for k in range(n_valid - 1):
            before, after = ys[k], ys[k + 1]
            drop = (before - after) / max(before, 1.0)
            if drop > cliff_score:
                cliff_score = drop
        out.write(f"{policy}\t{iid}\t{r['gene']}\t{r['role']}\t{nbin}\t{n_valid}\t{mean_cov:.3f}\t"
                  f"{gradient_score:.5f}\t{cliff_score:.4f}\t{uniformity:.4f}\tTrue\n")
        results_by_policy[policy].append(dict(role=r["role"], uniformity=uniformity,
                                                 cliff_score=cliff_score))
out.close()
print("wrote results/mask_recovery_sweep.tsv", flush=True)

# ---- 6. AUC per policy: uniformity, RETENTION_TARGET (newly fittable) vs IPA (fittable) ----
def auc_manual(pos, neg):
    if not pos or not neg:
        return None
    npos, nneg = len(pos), len(neg)
    pos_sorted = sorted(pos)
    count = 0.0
    for ng in neg:
        lo = bisect.bisect_left(pos_sorted, ng)
        hi = bisect.bisect_right(pos_sorted, ng)
        count += (npos - hi) + 0.5 * (hi - lo)
    return count / (npos * nneg)

print("\n=== recoverability + separability, per policy ===")
n_ret_target = sum(1 for r in panel.values() if r["role"] == "RETENTION_TARGET")
for policy in POLICIES:
    rows = results_by_policy[policy]
    ret = [r["uniformity"] for r in rows if r["role"] == "RETENTION_TARGET"]
    ipa = [r["uniformity"] for r in rows if r["role"] == "IPA"]
    auc = auc_manual(ret, ipa)
    print(f"  {policy:20s} RETENTION_TARGET newly-fittable: {len(ret):4d}/{n_ret_target} "
          f"({100*len(ret)/n_ret_target:.1f}%)   IPA fittable: {len(ipa):5d}/2304   "
          f"AUC(uniformity, retention-vs-ipa)={'NA' if auc is None else f'{auc:.4f}'}")
print("\n(P4 'most permissive' == P3 here -- no local low-mappability/repeat track to add "
      "a 4th distinct policy; stated explicitly, not silently skipped)")
print("done.", flush=True)
