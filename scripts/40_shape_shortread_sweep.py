#!/usr/bin/env python3
"""SHAPE reanalysis Part B (SLURM, megadepth + local A549 bigwigs) -- rescue the
retention short-read validation sample size by (1) using the POOLED cross-line long-read
labels instead of A549-only, and (2) sweeping the fittability bar instead of fixing one
cutoff. Short-read coverage itself stays on A549 (the only cell line with local recount3
bigwigs/junctions -- HEYA8 has no snaptron srav3h hits per the Part-1 secondary check, and
even though Hct116 IS in srav3h, using it would require fetching new bigwigs/junction flat
files we don't have locally; that's an avoidable new fetch given the pooled-label fallback
the task explicitly sanctions, so it's skipped and stated here rather than silently done).

Panel = pooled RETENTION + pooled IPA (results/shape_longread_labels_pooled.tsv,
excluding CONFLICT) -- i.e. ANY intron confidently RETENTION/IPA in >=1 of A549/HEYA8/
Hct116, all of which have real genomic coordinates so A549 short-read coverage can always
be attempted there regardless of which line supplied the long-read call. This is strictly
a superset of the original 335/1851 A549-only panel.

Fittability sweep (bins x per-bin corrected-mask coverage x validity requirement), from
the original Part-3 setting down to a deliberately lax floor:
  STRICT     (original): NBIN=clip(L//30,10,40) MIN_RAW_LEN=50 MIN_BIN_FRAC=0.50 MIN_VALID_BINS=5
  MEDIUM                : NBIN=clip(L//20, 6,40) MIN_RAW_LEN=30 MIN_BIN_FRAC=0.35 MIN_VALID_BINS=4
  LENIENT                : NBIN=clip(L//15, 4,30) MIN_RAW_LEN=20 MIN_BIN_FRAC=0.25 MIN_VALID_BINS=3
  MIN_VIABLE             : NBIN=clip(L//10, 3,20) MIN_RAW_LEN=15 MIN_BIN_FRAC=0.15 MIN_VALID_BINS=3
All four settings' bins are computed from ONE megadepth pass per bigwig (bins for all
settings go into a single annotation BED, tagged by setting) -- not 4x the network/compute.

Outputs:
  results/shape_shortread_metrics_pooled_sweep.tsv  (per-intron x per-setting metrics)
  results/shape_auc_pooled_sweep.tsv                (n usable + AUC per setting)
"""
import os, sys, statistics
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
import irlib

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
RAWDIR = f"{ROOT}/data/raw/a549_fraction"
PROC = f"{ROOT}/data/processed"

ALL_SRR = irlib.A549["nucleus"]["srr"] + irlib.A549["cytosol"]["srr"]

SETTINGS = {
    "STRICT":     dict(nbin_div=30, nbin_lo=10, nbin_hi=40, min_raw_len=50, min_bin_frac=0.50, min_valid_bins=5),
    "MEDIUM":     dict(nbin_div=20, nbin_lo=6,  nbin_hi=40, min_raw_len=30, min_bin_frac=0.35, min_valid_bins=4),
    "LENIENT":    dict(nbin_div=15, nbin_lo=4,  nbin_hi=30, min_raw_len=20, min_bin_frac=0.25, min_valid_bins=3),
    "MIN_VIABLE": dict(nbin_div=10, nbin_lo=3,  nbin_hi=20, min_raw_len=15, min_bin_frac=0.15, min_valid_bins=3),
}

# ---- 1. load pooled labels, build panel (RETENTION + IPA, excluding CONFLICT) ----
panel = []
with open(f"{RES}/shape_longread_labels_pooled.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        cls = f[ci["pooled_cls"]]
        if cls not in ("RETENTION", "IPA"):
            continue
        panel.append(dict(intron_id=f[ci["intron_id"]], gene=f[ci["gene"]], chrom=f[ci["chrom"]],
                           start=int(f[ci["start"]]), end=int(f[ci["end"]]), strand=f[ci["strand"]],
                           pooled_cls=cls, cross_line_consistent=(f[ci["cross_line_consistent"]] == "True")))
print(f"panel: {len(panel)} introns (RETENTION={sum(1 for r in panel if r['pooled_cls']=='RETENTION')}, "
      f"IPA={sum(1 for r in panel if r['pooled_cls']=='IPA')})", flush=True)

panel_genes = {r["gene"] for r in panel}
panel_iids = {r["intron_id"] for r in panel}

# ---- 2. gene_id + corrected mask (same approach as script 35) ----
spans = irlib.gene_spans(want_genes=panel_genes)
for r in panel:
    r["gene_id"] = spans.get(r["gene"], (None, None, None, None, None))[4]
panel = [r for r in panel if r["gene_id"] is not None]

print("building exon index...", flush=True)
exidx = irlib.exon_index()
by_chrom = {}
for r in panel:
    by_chrom.setdefault(r["chrom"], []).append((r["intron_id"], r["start"], r["end"], r["gene_id"]))
free_of = {}
for chrom, items in by_chrom.items():
    items.sort(key=lambda t: t[1])
    masked = irlib.mask_introns_sorted(items, exidx.get(chrom, []))
    free_of.update(masked)
print(f"masked {len(free_of)} panel introns", flush=True)

def intersect(a_s, a_e, intervals):
    kept = []
    tot = 0
    for (s, e) in intervals:
        if e < a_s:
            continue
        if s > a_e:
            break
        cs, ce = max(s, a_s), min(e, a_e)
        if ce >= cs:
            kept.append((cs, ce))
            tot += ce - cs + 1
    return tot, kept

def nbin_for(L, div, lo, hi):
    return max(lo, min(hi, L // div))

# ---- 3. build ONE combined BED across all 4 settings ----
bed_rows = []
bin_raw_len = {}     # (setting,iid,bin) -> raw bin length
bin_kept_len = {}    # (setting,iid,bin) -> unmasked bp within the bin
nbin_of = {}          # (setting,iid) -> nbin used (0 if below min_raw_len)
for setting, p in SETTINGS.items():
    for r in panel:
        iid, chrom, istart, iend = r["intron_id"], r["chrom"], r["start"], r["end"]
        L = iend - istart + 1
        if L < p["min_raw_len"]:
            nbin_of[(setting, iid)] = 0
            continue
        nbin = nbin_for(L, p["nbin_div"], p["nbin_lo"], p["nbin_hi"])
        nbin_of[(setting, iid)] = nbin
        free = free_of.get(iid, [(istart, iend)])
        for b in range(nbin):
            bs_g = istart + (b * L) // nbin
            be_g = istart + ((b + 1) * L) // nbin - 1
            if b == nbin - 1:
                be_g = iend
            raw_len = be_g - bs_g + 1
            bin_raw_len[(setting, iid, b)] = raw_len
            kept_len, kept = intersect(bs_g, be_g, free)
            bin_kept_len[(setting, iid, b)] = kept_len
            for (s, e) in kept:
                bed_rows.append((chrom, s - 1, e, f"{setting}|{iid}#{b}"))

bed_rows.sort(key=lambda x: (x[0], x[1]))
bin_bed = f"{PROC}/shape_sweep_bins.bed"
with open(bin_bed, "w") as fh:
    for chrom, bs, be, name in bed_rows:
        fh.write(f"{chrom}\t{bs}\t{be}\t{name}\n")
print(f"combined sweep BED: {len(bed_rows)} intervals", flush=True)

# ---- 4. megadepth over the 4 local A549 bigwigs (one pass per bigwig, reused across settings) ----
bin_cov_per_srr = []
for srr in ALL_SRR:
    bw = f"{RAWDIR}/{srr}.bw"
    bin_cov_per_srr.append(irlib.megadepth_mean(bw, bin_bed, timeout=1800))
    print(f"  megadepth {srr}: {len(bin_cov_per_srr[-1])} intervals", flush=True)

interval_mean = {}
for key in set().union(*[d.keys() for d in bin_cov_per_srr]):
    vals = [d[key] for d in bin_cov_per_srr if key in d and d[key] == d[key]]
    interval_mean[key] = statistics.mean(vals) if vals else float("nan")

bin_cov = {}
bin_parts = {}
for chrom, bs, be, name in bed_rows:
    tag, rest = name.split("|", 1)
    iid, b = rest.rsplit("#", 1)
    b = int(b)
    bin_parts.setdefault((tag, iid, b), []).append(((chrom, bs, be), be - bs))
for key, parts in bin_parts.items():
    num = den = 0.0
    for (ivl, ln) in parts:
        c = interval_mean.get(ivl)
        if c is not None and c == c:
            num += c * ln; den += ln
    bin_cov[key] = (num / den) if den else float("nan")
os.remove(bin_bed)

# ---- 5. per-intron x per-setting shape metrics ----
def linreg_slope(xs, ys):
    n = len(xs)
    mx = sum(xs) / n; my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0

metrics_out = open(f"{RES}/shape_shortread_metrics_pooled_sweep.tsv", "w")
metrics_out.write("setting\tintron_id\tgene\tpooled_cls\tcross_line_consistent\t"
                   "n_bins\tn_valid_bins\tmean_cov\tgradient_score\tcliff_score\tuniformity\t"
                   "insufficient_bins\n")

results_by_setting = {s: [] for s in SETTINGS}
for setting, p in SETTINGS.items():
    for r in panel:
        iid, istart, iend, strand = r["intron_id"], r["start"], r["end"], r["strand"]
        nbin = nbin_of.get((setting, iid), 0)
        L = iend - istart + 1
        row_common = f"{setting}\t{iid}\t{r['gene']}\t{r['pooled_cls']}\t{r['cross_line_consistent']}\t"
        if nbin == 0:
            metrics_out.write(row_common + f"0\t0\t\t\t\t\tTrue\n")
            continue
        profile = []
        for b in range(nbin):
            raw_len = bin_raw_len.get((setting, iid, b), 0)
            kept_len = bin_kept_len.get((setting, iid, b), 0)
            cov = bin_cov.get((setting, iid, b), float("nan"))
            frac_unmasked = (kept_len / raw_len) if raw_len > 0 else 0.0
            valid = (raw_len > 0) and (cov == cov) and (frac_unmasked >= p["min_bin_frac"])
            bs_g = istart + (b * L) // nbin
            be_g = istart + ((b + 1) * L) // nbin - 1
            if b == nbin - 1:
                be_g = iend
            profile.append((valid, cov, raw_len, (bs_g + be_g) // 2))
        if strand == "-":
            profile = profile[::-1]
        valid_idx = [i for i, (v, c, rl, m) in enumerate(profile) if v]
        n_valid = len(valid_idx)
        if L < p["min_raw_len"] or n_valid < p["min_valid_bins"]:
            metrics_out.write(row_common + f"{nbin}\t{n_valid}\t\t\t\t\tTrue\n")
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
        metrics_out.write(row_common + f"{nbin}\t{n_valid}\t{mean_cov:.3f}\t{gradient_score:.5f}\t"
                           f"{cliff_score:.4f}\t{uniformity:.4f}\tFalse\n")
        results_by_setting[setting].append(dict(pooled_cls=r["pooled_cls"], uniformity=uniformity,
                                                   cliff_score=cliff_score, gradient_score=gradient_score))
metrics_out.close()
print("wrote results/shape_shortread_metrics_pooled_sweep.tsv", flush=True)

# ---- 6. AUC per setting, vs both IPA directly AND the existing (fixed, STRICT-fitted)
#         background pool from Part 3/4 -- reused as-is: the point of the sweep is to
#         rescue the RETENTION/IPA numerator, not to further dilute an already-adequate
#         8000-intron background sample with 4x more megadepth passes.
def auc_of(pos, neg, metric):
    y = [1]*len(pos) + [0]*len(neg)
    s = [r[metric] for r in pos] + [r[metric] for r in neg]
    if len(set(y)) < 2 or len(s) < 4:
        return None
    return roc_auc_score(y, s)

background = []
with open(f"{RES}/shape_shortread_metrics_A549.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        if f[ci["lr_cls"]] not in ("SPLICED_DOM", "NO_LR_EVIDENCE"):
            continue
        if f[ci["insufficient_bins"]] == "True":
            continue
        background.append(dict(uniformity=float(f[ci["uniformity"]]), cliff_score=float(f[ci["cliff_score"]]),
                                gradient_score=float(f[ci["gradient_score"]])))
print(f"\nfixed background pool (STRICT-fitted, from Part 3/4): {len(background)} introns", flush=True)

auc_out = open(f"{RES}/shape_auc_pooled_sweep.tsv", "w")
auc_out.write("setting\tn_retention\tn_ipa\tn_background\t"
              "auc_retention_vs_background_uniformity\tauc_ipa_vs_background_cliff\t"
              "auc_retention_vs_ipa_uniformity\tauc_retention_vs_ipa_cliff\n")
print("\n=== fittability sweep: n usable and AUC per setting ===")
for setting in SETTINGS:
    rows = results_by_setting[setting]
    ret = [r for r in rows if r["pooled_cls"] == "RETENTION"]
    ipa = [r for r in rows if r["pooled_cls"] == "IPA"]
    auc_ret_bg = auc_of(ret, background, "uniformity")
    auc_ipa_bg = auc_of(ipa, background, "cliff_score")
    auc_riu = auc_of(ret, ipa, "uniformity")
    auc_ric = auc_of(ret, ipa, "cliff_score")
    auc_out.write(f"{setting}\t{len(ret)}\t{len(ipa)}\t{len(background)}\t"
                  f"{'' if auc_ret_bg is None else f'{auc_ret_bg:.4f}'}\t"
                  f"{'' if auc_ipa_bg is None else f'{auc_ipa_bg:.4f}'}\t"
                  f"{'' if auc_riu is None else f'{auc_riu:.4f}'}\t"
                  f"{'' if auc_ric is None else f'{auc_ric:.4f}'}\n")
    print(f"  {setting:10s} n_retention={len(ret):5d}  n_ipa={len(ipa):5d}  "
          f"AUC(unif, retention-vs-background)={'NA' if auc_ret_bg is None else f'{auc_ret_bg:.4f}'}  "
          f"AUC(cliff, ipa-vs-background)={'NA' if auc_ipa_bg is None else f'{auc_ipa_bg:.4f}'}  "
          f"AUC(unif, retention-vs-ipa)={'NA' if auc_riu is None else f'{auc_riu:.4f}'}")
auc_out.close()
print("done: wrote results/shape_auc_pooled_sweep.tsv", flush=True)
