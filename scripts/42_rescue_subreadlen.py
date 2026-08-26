#!/usr/bin/env python3
"""RESCUE Part 2 (SLURM, megadepth + local A549 bigwigs) -- sub-read-length introns need
no shape at all: below the real A549 read length (101bp/mate), a read cannot lie entirely
inside the intron, so intronic base coverage there can only come from reads that also
touch flanking exon (i.e. "spanning" in the classic sense) -- the standard genome-wide
IRratio (masked intronic coverage / (that + junction depth)) already IS a direct spanning-
vs-gapped read ratio for this length regime, no per-base curve needed.

Reuses, with NO new fetches:
  - data/processed/universe_masked.bed        genome-wide corrected-mask BED (script 16)
  - data/raw/a549_fraction/*.bw                local A549 bigwigs
  - data/raw/a549_fraction/junctions_genomewide.tsv   pre-parsed snaptron srav3h junction
                                                depth for the 4 A549 rails (script 24)
  - results/shape_longread_labels_pooled.tsv   pooled long-read classes; cls_A549 column
                                                used here specifically (same-sample
                                                concordance test: A549 short read vs A549
                                                long read, not pooled-across-lines, since
                                                this is a same-context check)

Panel: pooled-label introns with length < 101bp (sub-read-length) and cls_A549 in
{RETENTION, IPA, SPLICED_DOM} (IPA kept only to confirm Part 1's near-zero rate here, not
for the concordance test itself, which is RETENTION vs SPLICED_DOM).

Output: results/rescue_subreadlen.tsv
"""
import os, sys, statistics
sys.path.insert(0, os.path.dirname(__file__))
import irlib

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
RAWDIR = f"{ROOT}/data/raw/a549_fraction"
PROC = f"{ROOT}/data/processed"
READ_LEN = 101

ALL_SRR = irlib.A549["nucleus"]["srr"] + irlib.A549["cytosol"]["srr"]
ALL_RAIL = irlib.A549["nucleus"]["rail"] + irlib.A549["cytosol"]["rail"]

# ---- 1. panel: sub-read-length introns with a usable A549-specific long-read class ----
panel = {}
with open(f"{RES}/shape_longread_labels_pooled.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        L = int(f[ci["end"]]) - int(f[ci["start"]]) + 1
        if L >= READ_LEN:
            continue
        cls_a549 = f[ci["cls_A549"]]
        if cls_a549 not in ("RETENTION", "IPA", "SPLICED_DOM"):
            continue
        iid = f[ci["intron_id"]]
        panel[iid] = dict(gene=f[ci["gene"]], length=L, cls_A549=cls_a549,
                           pooled_cls=f[ci["pooled_cls"]])
print(f"sub-read-length (<{READ_LEN}bp) panel: {len(panel)} introns "
      f"(RETENTION={sum(1 for v in panel.values() if v['cls_A549']=='RETENTION')}, "
      f"IPA={sum(1 for v in panel.values() if v['cls_A549']=='IPA')}, "
      f"SPLICED_DOM={sum(1 for v in panel.values() if v['cls_A549']=='SPLICED_DOM')})", flush=True)

# ---- 2. filter the genome-wide masked BED down to this panel ----
sub_bed = f"{PROC}/rescue_subreadlen.bed"
sub_of = {}
with open(f"{PROC}/universe_masked.bed") as fin, open(sub_bed, "w") as fout:
    for line in fin:
        f = line.rstrip("\n").split("\t")
        iid = f[3].split("|", 1)[1]
        if iid in panel:
            fout.write(line)
            sub_of.setdefault(iid, []).append((f[0], int(f[1]), int(f[2]), int(f[2]) - int(f[1])))
print(f"filtered masked BED: {sum(len(v) for v in sub_of.values())} intervals "
      f"across {len(sub_of)} panel introns", flush=True)

# ---- 3. megadepth over the 4 local A549 bigwigs ----
cov_per_srr = []
for srr in ALL_SRR:
    cm = irlib.megadepth_mean(f"{RAWDIR}/{srr}.bw", sub_bed, timeout=900)
    cov_per_srr.append(irlib.aggregate_cov(sub_of, cm))
    print(f"  megadepth {srr}: {len(cm)} intervals", flush=True)
os.remove(sub_bed)

cov = {}
for iid in sub_of:
    vals = [d[iid] for d in cov_per_srr if iid in d and d[iid] == d[iid]]
    cov[iid] = statistics.mean(vals) if vals else float("nan")

# ---- 4. junction depth (reuse pre-parsed flat file) ----
jnc = {}
with open(f"{RAWDIR}/junctions_genomewide.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    rail_cols = [i for i, h in enumerate(hdr) if h.startswith("jnc_")]
    for line in fh:
        f = line.rstrip("\n").split("\t")
        if f[0] in panel:
            jnc[f[0]] = statistics.mean(int(f[i]) for i in rail_cols)

# ---- 5. IRratio + concordance ----
out = open(f"{RES}/rescue_subreadlen.tsv", "w")
out.write("intron_id\tgene\tlength\tcls_A549\tpooled_cls\tsr_cov\tsr_jnc\tIRratio\n")
recs = []
for iid, meta in panel.items():
    c = cov.get(iid, float("nan"))
    j = jnc.get(iid, 0.0)
    if c != c:
        continue
    ir = c / (c + j) if (c + j) > 0 else 0.0
    out.write(f"{iid}\t{meta['gene']}\t{meta['length']}\t{meta['cls_A549']}\t{meta['pooled_cls']}\t"
              f"{c:.3f}\t{j:.2f}\t{ir:.4f}\n")
    recs.append(dict(cls=meta["cls_A549"], IRratio=ir))
out.close()
print(f"wrote {len(recs)} rows -> results/rescue_subreadlen.tsv", flush=True)

def auc_manual(pos, neg):
    if not pos or not neg:
        return None
    npos, nneg = len(pos), len(neg)
    pos_sorted = sorted(pos)
    import bisect
    count = 0.0
    for ng in neg:
        lo = bisect.bisect_left(pos_sorted, ng)
        hi = bisect.bisect_right(pos_sorted, ng)
        count += (npos - hi) + 0.5 * (hi - lo)
    return count / (npos * nneg)

ret = [r["IRratio"] for r in recs if r["cls"] == "RETENTION"]
spl = [r["IRratio"] for r in recs if r["cls"] == "SPLICED_DOM"]
ipa = [r["IRratio"] for r in recs if r["cls"] == "IPA"]
print(f"\n=== concordance: A549 short-read IRratio vs A549 long-read class, sub-read-length introns ===")
print(f"  n RETENTION={len(ret)}  n SPLICED_DOM={len(spl)}  n IPA={len(ipa)} (near-zero as Part 1 predicted)")
if ret:
    print(f"  RETENTION IRratio: median={statistics.median(ret):.3f} mean={statistics.mean(ret):.3f}")
if spl:
    print(f"  SPLICED_DOM IRratio: median={statistics.median(spl):.3f} mean={statistics.mean(spl):.3f}")
auc = auc_manual(ret, spl)
print(f"  AUC(IRratio, RETENTION vs SPLICED_DOM) = {'NA' if auc is None else f'{auc:.4f}'}")
# simple natural-threshold concordance (0.5 = spanning-dominant vs junction-dominant, not tuned)
if ret and spl:
    tp = sum(1 for x in ret if x >= 0.5)
    tn = sum(1 for x in spl if x < 0.5)
    n_tot = len(ret) + len(spl)
    print(f"  concordance @ IRratio>=0.5 threshold: {tp+tn}/{n_tot} = {100*(tp+tn)/n_tot:.1f}% "
          f"(sensitivity(RETENTION)={tp}/{len(ret)}={100*tp/len(ret):.1f}%, "
          f"specificity(SPLICED_DOM)={tn}/{len(spl)}={100*tn/len(spl):.1f}%)")
print("done.", flush=True)
