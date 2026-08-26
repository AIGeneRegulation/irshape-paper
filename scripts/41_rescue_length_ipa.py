#!/usr/bin/env python3
"""RESCUE Part 1 (SLURM, local files only) -- does the shape-unfittable gap self-close?

Crosses intron LENGTH against pooled long-read class (results/shape_longread_labels_pooled.tsv:
pooled_cls in {RETENTION, IPA, OTHER=background}; the 1 CONFLICT row is dropped). Per the
task framing, single-line calls are NOT downweighted here -- pooled_cls is the union across
A549/HEYA8/Hct116, cross-line agreement is reported separately as "conservation," not as a
confidence discount.

Length bins use the REAL A549 SRP013565 read length (101bp paired-end mates, from local
sra.sra.SRP013565.MD.gz read_info -- NOT the task's illustrative ~76bp) as the first cut
point, since that's what actually determines whether a read can lie entirely inside an
intron:
  <101 (sub-read-length) / 101-150 / 150-400 / 400-1000 / >1000

Also splits the shape-unfittable pooled-RETENTION set (from
results/shape_shortread_metrics_pooled_sweep.tsv, LENIENT setting -- the operating point
recommended in shape_evidence_final.md) into SHORT (n_bins==0, i.e. below the fitter's
min_raw_len before any binning is attempted) vs MASK_HEAVY (n_bins>0 but too few bins
survived the corrected mask) -- two different problems with two different possible fixes.

Output: results/rescue_length_ipa.tsv
"""
import os, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(__file__))

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"

BINS = [(0, 101), (101, 150), (150, 400), (400, 1000), (1000, float("inf"))]
BIN_LABELS = ["<101 (sub-read-length)", "101-150", "150-400", "400-1000", ">1000"]

def bin_of(L):
    for (lo, hi), lab in zip(BINS, BIN_LABELS):
        if lo <= L < hi:
            return lab
    return BIN_LABELS[-1]

# ---- load pooled labels ----
rows = []
with open(f"{RES}/shape_longread_labels_pooled.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        cls = f[ci["pooled_cls"]]
        if cls == "CONFLICT":
            continue
        L = int(f[ci["end"]]) - int(f[ci["start"]]) + 1
        rows.append(dict(intron_id=f[ci["intron_id"]], length=L,
                          cls="background" if cls == "OTHER" else cls,
                          n_lines_retention=int(f[ci["n_lines_retention"]]),
                          n_lines_ipa=int(f[ci["n_lines_ipa"]]),
                          cross_line_consistent=(f[ci["cross_line_consistent"]] == "True")))

print(f"loaded {len(rows)} introns (pooled labels, CONFLICT dropped)", flush=True)
by_cls_total = Counter(r["cls"] for r in rows)
print(f"totals: RETENTION={by_cls_total['RETENTION']} IPA={by_cls_total['IPA']} "
      f"background={by_cls_total['background']}", flush=True)

# ---- Part 1a: length x class table ----
table = defaultdict(lambda: Counter())
for r in rows:
    table[bin_of(r["length"])][r["cls"]] += 1

out = open(f"{RES}/rescue_length_ipa.tsv", "w")
out.write("length_bin\tn_retention\tn_ipa\tn_background\tn_total\t"
          "ipa_rate_of_ret_plus_ipa\tipa_rate_of_all\tretention_rate_of_ret_plus_ipa\n")
print("\n=== Part 1a: length bin x class ===")
for lab in BIN_LABELS:
    c = table[lab]
    nret, nipa, nbg = c["RETENTION"], c["IPA"], c["background"]
    ntot = nret + nipa + nbg
    denom_ri = nret + nipa
    ipa_rate_ri = nipa / denom_ri if denom_ri else float("nan")
    ipa_rate_all = nipa / ntot if ntot else float("nan")
    ret_rate_ri = nret / denom_ri if denom_ri else float("nan")
    out.write(f"{lab}\t{nret}\t{nipa}\t{nbg}\t{ntot}\t"
              f"{ipa_rate_ri:.4f}\t{ipa_rate_all:.6f}\t{ret_rate_ri:.4f}\n")
    print(f"  {lab:22s} RETENTION={nret:5d}  IPA={nipa:5d}  background={nbg:7d}  "
          f"IPA-rate(of R+I)={ipa_rate_ri:.3f}  IPA-rate(of all)={ipa_rate_all:.5f}")
out.close()

# ---- Part 1b: is IPA depleted at short lengths? explicit comparison to the SHAPE-BLIND-SPOT bins ----
print("\n=== Part 1b: IPA depletion check in the shape-unfittable-prone short bins ===")
short_labs = ["<101 (sub-read-length)", "101-150"]
n_ipa_short = sum(table[l]["IPA"] for l in short_labs)
n_ret_short = sum(table[l]["RETENTION"] for l in short_labs)
n_ipa_long = sum(table[l]["IPA"] for l in BIN_LABELS if l not in short_labs)
n_ret_long = sum(table[l]["RETENTION"] for l in BIN_LABELS if l not in short_labs)
print(f"  short (<150bp): RETENTION={n_ret_short}  IPA={n_ipa_short}  "
      f"IPA-rate(of R+I)={n_ipa_short/(n_ipa_short+n_ret_short) if (n_ipa_short+n_ret_short) else float('nan'):.3f}")
print(f"  long  (>=150bp): RETENTION={n_ret_long}  IPA={n_ipa_long}  "
      f"IPA-rate(of R+I)={n_ipa_long/(n_ipa_long+n_ret_long) if (n_ipa_long+n_ret_long) else float('nan'):.3f}")

# ---- Part 1c: unfittable pooled-RETENTION/IPA split into SHORT vs MASK_HEAVY ----
print("\n=== Part 1c: shape-unfittable pooled RETENTION/IPA -- SHORT vs MASK_HEAVY ===")
sweep = {}
with open(f"{RES}/shape_shortread_metrics_pooled_sweep.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci2 = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        if f[ci2["setting"]] != "LENIENT":
            continue
        sweep[f[ci2["intron_id"]]] = dict(pooled_cls=f[ci2["pooled_cls"]],
                                            n_bins=int(f[ci2["n_bins"]]),
                                            insufficient=(f[ci2["insufficient_bins"]] == "True"))

reason_out = open(f"{RES}/rescue_length_ipa_unfittable_reasons.tsv", "w")
reason_out.write("cls\treason\tn\n")
for cls in ["RETENTION", "IPA"]:
    n_short = n_mask = n_fit = 0
    for iid, d in sweep.items():
        if d["pooled_cls"] != cls:
            continue
        if not d["insufficient"]:
            n_fit += 1
        elif d["n_bins"] == 0:
            n_short += 1
        else:
            n_mask += 1
    n_tot = n_short + n_mask + n_fit
    for reason, n in [("SHORT", n_short), ("MASK_HEAVY", n_mask), ("FITTABLE", n_fit)]:
        reason_out.write(f"{cls}\t{reason}\t{n}\n")
    print(f"  {cls:10s} total={n_tot:5d}  fittable={n_fit:5d}  "
          f"unfittable-SHORT={n_short:5d} ({100*n_short/n_tot if n_tot else 0:.1f}%)  "
          f"unfittable-MASK_HEAVY={n_mask:5d} ({100*n_mask/n_tot if n_tot else 0:.1f}%)")
reason_out.close()

print("\ndone: wrote results/rescue_length_ipa.tsv, results/rescue_length_ipa_unfittable_reasons.tsv",
      flush=True)
