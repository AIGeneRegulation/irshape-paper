#!/usr/bin/env python3
"""RESCUE Part 3 (SLURM, megadepth + local A549 bigwigs) -- degenerate 2-point (donor-end
vs acceptor-end) short-read signal for the "awkward middle": introns longer than a read
(>=101bp) but too short/mask-heavy for the multi-bin shape curve to fit reliably.

Operative range, from Part 1's real numbers (not assumed): 101-1000bp. Below 150bp there
is essentially no IPA to separate from retention (Part 1: IPA-rate of RETENTION+IPA =
0.6% under 150bp) so a shape-vs-not distinction barely matters there anyway; 150-1000bp is
where RETENTION (128+108=236) and IPA (37+107=144) coexist in workable numbers and where
Part 1c showed most RETENTION shape failures are MASK_HEAVY, not simply SHORT -- exactly
the regime a 2-point signal (needs only ~15bp unmasked at EACH end, not several full bins)
should help most.

Method: small window (WINDOW=30bp target, requires >=MIN_UNMASKED=15bp actually unmasked)
just inside the DONOR (transcript-5') boundary and just inside the ACCEPTOR (transcript-
3') boundary, strand-aware. donor_share = donor_cov / (donor_cov + acceptor_cov).
  true retention  -> both ends covered comparably -> donor_share ~ 0.5
  IPA/alt-3'-end   -> donor covered, acceptor drops -> donor_share > 0.5
This necessarily also matches nascent read-through (also drops 5'->3') -- stated
explicitly, not hidden: this is a retention-vs-NOT-retention signal at these lengths, not
an IPA-vs-nascent discriminator.

Reuses (no new fetches): data/processed/universe_masked.bed (genome-wide corrected-mask
free intervals, script 16) intersected with the 2 small windows; local A549 bigwigs.

Output: results/rescue_twopoint.tsv
"""
import os, sys, bisect, statistics
sys.path.insert(0, os.path.dirname(__file__))
import irlib

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
RAWDIR = f"{ROOT}/data/raw/a549_fraction"
PROC = f"{ROOT}/data/processed"

LO, HI = 101, 1000
WINDOW = 30
MIN_UNMASKED = 15

ALL_SRR = irlib.A549["nucleus"]["srr"] + irlib.A549["cytosol"]["srr"]

# ---- 1. panel: awkward-middle pooled RETENTION/IPA ----
panel = {}
with open(f"{RES}/shape_longread_labels_pooled.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        cls = f[ci["pooled_cls"]]
        if cls not in ("RETENTION", "IPA"):
            continue
        istart, iend = int(f[ci["start"]]), int(f[ci["end"]])
        L = iend - istart + 1
        if not (LO <= L < HI):
            continue
        panel[f[ci["intron_id"]]] = dict(gene=f[ci["gene"]], chrom=f[ci["chrom"]],
                                          start=istart, end=iend, strand=f[ci["strand"]],
                                          length=L, cls=cls)
print(f"awkward-middle ({LO}-{HI}bp) panel: {len(panel)} introns "
      f"(RETENTION={sum(1 for v in panel.values() if v['cls']=='RETENTION')}, "
      f"IPA={sum(1 for v in panel.values() if v['cls']=='IPA')})", flush=True)

# ---- 2. donor/acceptor windows (strand-aware, genomic 1-based inclusive) ----
windows = {}   # iid -> {"D": (ws,we), "A": (ws,we)}
for iid, r in panel.items():
    istart, iend, strand = r["start"], r["end"], r["strand"]
    if strand == "+":
        d = (istart, min(istart + WINDOW - 1, iend))
        a = (max(iend - WINDOW + 1, istart), iend)
    else:
        d = (max(iend - WINDOW + 1, istart), iend)
        a = (istart, min(istart + WINDOW - 1, iend))
    windows[iid] = {"D": d, "A": a}

# ---- 3. load genome-wide free (unmasked) intervals, filtered to panel ----
free_of = {}
with open(f"{PROC}/universe_masked.bed") as fh:
    for line in fh:
        f = line.rstrip("\n").split("\t")
        iid = f[3].split("|", 1)[1]
        if iid in panel:
            free_of.setdefault(iid, []).append((int(f[1]) + 1, int(f[2])))   # -> 1-based incl
for iid in free_of:
    free_of[iid].sort()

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

# ---- 4. build BED of kept sub-ranges per window, run megadepth once per bigwig ----
bed_rows = []
kept_len = {}   # (iid, end) -> unmasked bp within that window
for iid, r in panel.items():
    free = free_of.get(iid, [(r["start"], r["end"])])
    for end, (ws, we) in windows[iid].items():
        tot, kept = intersect(ws, we, free)
        kept_len[(iid, end)] = tot
        for (s, e) in kept:
            bed_rows.append((r["chrom"], s - 1, e, f"{iid}#{end}"))

bed_rows.sort(key=lambda x: (x[0], x[1]))
bed_path = f"{PROC}/rescue_twopoint.bed"
with open(bed_path, "w") as fh:
    for chrom, bs, be, name in bed_rows:
        fh.write(f"{chrom}\t{bs}\t{be}\t{name}\n")
print(f"donor/acceptor window BED: {len(bed_rows)} intervals", flush=True)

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

win_parts = {}
for chrom, bs, be, name in bed_rows:
    iid, end = name.rsplit("#", 1)
    win_parts.setdefault((iid, end), []).append(((chrom, bs, be), be - bs))
win_cov = {}
for key, parts in win_parts.items():
    num = den = 0.0
    for (ivl, ln) in parts:
        c = interval_mean.get(ivl)
        if c is not None and c == c:
            num += c * ln; den += ln
    win_cov[key] = (num / den) if den else float("nan")

# ---- 5. donor_share per intron + computability ----
out = open(f"{RES}/rescue_twopoint.tsv", "w")
out.write("intron_id\tgene\tlength\tcls\tdonor_kept_bp\tacceptor_kept_bp\tcomputable\t"
          "donor_cov\tacceptor_cov\tdonor_share\n")
recs = []
n_computable = 0
for iid, r in panel.items():
    kd, ka = kept_len.get((iid, "D"), 0), kept_len.get((iid, "A"), 0)
    computable = (kd >= MIN_UNMASKED) and (ka >= MIN_UNMASKED)
    dcov = win_cov.get((iid, "D"), float("nan"))
    acov = win_cov.get((iid, "A"), float("nan"))
    if not computable or dcov != dcov or acov != acov:
        out.write(f"{iid}\t{r['gene']}\t{r['length']}\t{r['cls']}\t{kd}\t{ka}\tFalse\t\t\t\n")
        continue
    share = dcov / (dcov + acov) if (dcov + acov) > 0 else float("nan")
    out.write(f"{iid}\t{r['gene']}\t{r['length']}\t{r['cls']}\t{kd}\t{ka}\tTrue\t"
              f"{dcov:.3f}\t{acov:.3f}\t{share:.4f}\n")
    if share == share:
        n_computable += 1
        recs.append(dict(cls=r["cls"], donor_share=share))
out.close()
print(f"wrote {len(panel)} rows -> results/rescue_twopoint.tsv; computable={n_computable}/{len(panel)} "
      f"({100*n_computable/len(panel):.1f}%)", flush=True)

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

ret = [r["donor_share"] for r in recs if r["cls"] == "RETENTION"]
ipa = [r["donor_share"] for r in recs if r["cls"] == "IPA"]
print(f"\n=== two-point rescue: donor_share, awkward-middle ({LO}-{HI}bp) ===")
print(f"  n computable: RETENTION={len(ret)}  IPA={len(ipa)}")
if ret:
    print(f"  RETENTION donor_share: median={statistics.median(ret):.3f} mean={statistics.mean(ret):.3f}")
if ipa:
    print(f"  IPA donor_share:       median={statistics.median(ipa):.3f} mean={statistics.mean(ipa):.3f}")
auc = auc_manual(ipa, ret)   # AUC of donor_share for IPA vs RETENTION (expect >0.5 if hypothesis holds)
print(f"  AUC(donor_share, IPA vs RETENTION) = {'NA' if auc is None else f'{auc:.4f}'}")
print("done.", flush=True)
