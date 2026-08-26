#!/usr/bin/env python3
"""SHAPE Part 4 + Part 5 (SLURM, local files only) -- separability of long-read
ground-truth classes by short-read shape metrics, and negative-space accounting.

Reads results/shape_shortread_metrics_A549.tsv (Part 3) and
results/shape_longread_labels_A549.tsv (Part 1). All analysis, no fetching.

Writes:
  results/shape_class_distributions_A549.tsv  -- per-class metric distributions,
                                                  ALL rows vs HIGH_CONF-only
  results/shape_auc_A549.tsv                  -- AUC separability table
  results/shape_nascent_inference_A549.tsv    -- the indirect nascent-candidate split
Prints the Part 5 negative-space numbers to stdout (captured into
results/shape_characterization_summary.md by hand afterwards).
"""
import os, sys, csv, statistics
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"

MIN_INFORMATIVE = 15
DOMINANCE_FRAC = 0.7

# ---- load Part 3 short-read metrics ----
rows = list(csv.DictReader(open(f"{RES}/shape_shortread_metrics_A549.tsv"), delimiter="\t"))
for r in rows:
    r["ok"] = (r["insufficient_bins"] == "False")
    r["hc"] = (r["high_conf"] == "True")
    if r["ok"]:
        r["gradient_score"] = float(r["gradient_score"])
        r["cliff_score"] = float(r["cliff_score"])
        r["uniformity"] = float(r["uniformity"])
        r["mean_cov"] = float(r["mean_cov"])

CLASSES = ["RETENTION", "IPA", "MIXED", "SPLICED_DOM", "NO_LR_EVIDENCE"]

# =====================================================================
# Part 4a -- per-class distributions, ALL vs HIGH_CONF
# =====================================================================
dist_out = open(f"{RES}/shape_class_distributions_A549.tsv", "w")
dist_out.write("lr_cls\tsubset\tn_total\tn_insufficient_bins\tn_ok\tn_high_conf\t"
               "median_uniformity\tmean_uniformity\tmedian_gradient\tmean_gradient\t"
               "median_cliff\tmean_cliff\tmedian_mean_cov\n")

by_cls = {c: [r for r in rows if r["lr_cls"] == c] for c in CLASSES}
by_cls_ok = {c: [r for r in by_cls[c] if r["ok"]] for c in CLASSES}
by_cls_hc = {c: [r for r in by_cls_ok[c] if r["hc"]] for c in CLASSES}

print("=== PART 4a: per-class shape metric distributions ===")
for c in CLASSES:
    for subset_name, subset in [("ALL_OK", by_cls_ok[c]), ("HIGH_CONF", by_cls_hc[c])]:
        n_tot = len(by_cls[c])
        n_insuff = n_tot - len(by_cls_ok[c])
        n_hc = len(by_cls_hc[c])
        if subset:
            mu = statistics.median(r["uniformity"] for r in subset)
            mnu = statistics.mean(r["uniformity"] for r in subset)
            mg = statistics.median(r["gradient_score"] for r in subset)
            mng = statistics.mean(r["gradient_score"] for r in subset)
            mc = statistics.median(r["cliff_score"] for r in subset)
            mnc = statistics.mean(r["cliff_score"] for r in subset)
            mcov = statistics.median(r["mean_cov"] for r in subset)
        else:
            mu=mnu=mg=mng=mc=mnc=mcov=float("nan")
        dist_out.write(f"{c}\t{subset_name}\t{n_tot}\t{n_insuff}\t{len(by_cls_ok[c])}\t{n_hc}\t"
                        f"{mu:.4f}\t{mnu:.4f}\t{mg:.5f}\t{mng:.5f}\t{mc:.4f}\t{mnc:.4f}\t{mcov:.3f}\n")
        print(f"  {c:15s} {subset_name:10s} n={len(subset):5d}/{n_tot:5d}  "
              f"unif(med)={mu:.3f} grad(med)={mg:+.4f} cliff(med)={mc:.3f} cov(med)={mcov:.2f}")
dist_out.close()

# =====================================================================
# Part 4b -- AUC separability
# =====================================================================
def auc_of(pos_rows, neg_rows, metric):
    y = [1]*len(pos_rows) + [0]*len(neg_rows)
    s = [r[metric] for r in pos_rows] + [r[metric] for r in neg_rows]
    if len(set(y)) < 2 or len(s) < 4:
        return None, len(pos_rows), len(neg_rows)
    return roc_auc_score(y, s), len(pos_rows), len(neg_rows)

auc_out = open(f"{RES}/shape_auc_A549.tsv", "w")
auc_out.write("comparison\tmetric\tsubset\tn_pos\tn_neg\tauc\n")
print("\n=== PART 4b: AUC separability ===")

comparisons = [
    ("RETENTION_vs_REST", "uniformity", lambda c: c == "RETENTION"),
    ("RETENTION_vs_REST", "cliff_score", lambda c: c == "RETENTION"),
    ("IPA_vs_REST", "cliff_score", lambda c: c == "IPA"),
    ("IPA_vs_REST", "uniformity", lambda c: c == "IPA"),
    ("IPA_vs_REST", "gradient_score", lambda c: c == "IPA"),
]
for subset_name, by_c in [("ALL_OK", by_cls_ok), ("HIGH_CONF", by_cls_hc)]:
    all_rows = [r for c in CLASSES for r in by_c[c]]
    for name, metric, is_pos in comparisons:
        pos = [r for r in all_rows if is_pos(r["lr_cls"])]
        neg = [r for r in all_rows if not is_pos(r["lr_cls"])]
        auc, npos, nneg = auc_of(pos, neg, metric)
        auc_out.write(f"{name}\t{metric}\t{subset_name}\t{npos}\t{nneg}\t"
                       f"{'' if auc is None else f'{auc:.4f}'}\n")
        print(f"  {name:20s} metric={metric:15s} subset={subset_name:10s} "
              f"n_pos={npos:5d} n_neg={nneg:6d}  AUC={'NA' if auc is None else f'{auc:.4f}'}")
    # direct RETENTION vs IPA
    ret = by_c["RETENTION"]; ipa = by_c["IPA"]
    for metric in ["uniformity", "cliff_score", "gradient_score"]:
        auc, npos, nneg = auc_of(ret, ipa, metric)
        auc_out.write(f"RETENTION_vs_IPA\t{metric}\t{subset_name}\t{npos}\t{nneg}\t"
                       f"{'' if auc is None else f'{auc:.4f}'}\n")
        print(f"  RETENTION_vs_IPA     metric={metric:15s} subset={subset_name:10s} "
              f"n_pos={npos:5d} n_neg={nneg:6d}  AUC={'NA' if auc is None else f'{auc:.4f}'}")
auc_out.close()

# =====================================================================
# Part 4c / Part 5 -- indirect nascent inference
# =====================================================================
print("\n=== PART 4c: indirect nascent-inference split (observational, not a tuned filter) ===")
ret_median_cov = statistics.median(r["mean_cov"] for r in by_cls_ok["RETENTION"])
ipa_median_cliff = statistics.median(r["cliff_score"] for r in by_cls_ok["IPA"])
print(f"  anchor: RETENTION-confident median mean_cov = {ret_median_cov:.3f}  "
      f"(rough 'comparable to a real retention event' bar)")
print(f"  anchor: IPA-confident median cliff_score    = {ipa_median_cliff:.3f}  "
      f"(rough 'looks like an undetected IPA event' bar)")

nasc_out = open(f"{RES}/shape_nascent_inference_A549.tsv", "w")
nasc_out.write("no_lr_retention_pool\tn_ok\tn_elevated_cov\tn_elevated_and_high_conf\t"
               "n_ipa_like\tn_nascent_like_candidate\n")
for pool_name in ["SPLICED_DOM", "NO_LR_EVIDENCE"]:
    pool = by_cls_ok[pool_name]
    elevated = [r for r in pool if r["mean_cov"] >= ret_median_cov]
    elevated_hc = [r for r in elevated if r["hc"]]
    ipa_like = [r for r in elevated if r["cliff_score"] >= ipa_median_cliff]
    nasc_like = [r for r in elevated if r["cliff_score"] < ipa_median_cliff and r["gradient_score"] < 0]
    nasc_out.write(f"{pool_name}\t{len(pool)}\t{len(elevated)}\t{len(elevated_hc)}\t"
                   f"{len(ipa_like)}\t{len(nasc_like)}\n")
    print(f"  {pool_name:15s} n_ok={len(pool):5d}  elevated_cov={len(elevated):4d} "
          f"(high_conf={len(elevated_hc):4d})  ipa_like={len(ipa_like):4d}  "
          f"nascent_like_candidate={len(nasc_like):4d}")
nasc_out.close()

# =====================================================================
# Part 5 -- negative space accounting
# =====================================================================
print("\n=== PART 5: negative space ===")
lr_rows = list(csv.DictReader(open(f"{RES}/shape_longread_labels_A549.tsv"), delimiter="\t"))
n_universe = 189955   # results/intron_universe.tsv row count
n_lr_present = len(lr_rows)
print(f"  full intron universe: {n_universe}")
print(f"  introns with ANY A549 dRNA gene-level presence (>=5 reads/gene): {n_lr_present} "
      f"({100*n_lr_present/n_universe:.1f}%); "
      f"{n_universe-n_lr_present} ({100*(n_universe-n_lr_present)/n_universe:.1f}%) have NO long-read data at all")

tot_inf = [(int(r["n_spanning"])+int(r["n_internal_end"])+int(r["n_spliced"])) for r in lr_rows]
n_clear_min = sum(1 for t in tot_inf if t >= MIN_INFORMATIVE)
print(f"  clear MIN_INFORMATIVE={MIN_INFORMATIVE} (any evidence, mostly trivial splicing): "
      f"{n_clear_min}/{n_lr_present} ({100*n_clear_min/n_lr_present:.1f}%)")
n_ret = sum(1 for r in lr_rows if (int(r["n_spanning"])+int(r["n_internal_end"])+int(r["n_spliced"]))>=MIN_INFORMATIVE and int(r["n_spanning"])/max(1,(int(r["n_spanning"])+int(r["n_internal_end"])+int(r["n_spliced"])))>=DOMINANCE_FRAC)
n_ipa = sum(1 for r in lr_rows if (int(r["n_spanning"])+int(r["n_internal_end"])+int(r["n_spliced"]))>=MIN_INFORMATIVE and int(r["n_internal_end"])/max(1,(int(r["n_spanning"])+int(r["n_internal_end"])+int(r["n_spliced"])))>=DOMINANCE_FRAC)
n_mixed_thresh = sum(1 for t,r in zip(tot_inf, lr_rows) if t>=MIN_INFORMATIVE
                      and int(r["n_spanning"])/max(1,t) < DOMINANCE_FRAC
                      and int(r["n_internal_end"])/max(1,t) < DOMINANCE_FRAC
                      and int(r["n_spliced"])/max(1,t) < DOMINANCE_FRAC)
n_any_both = sum(1 for r in lr_rows if int(r["n_spanning"])>0 and int(r["n_internal_end"])>0)
print(f"  confidently RETENTION-classified: {n_ret} ({100*n_ret/n_lr_present:.3f}% of LR-covered universe)")
print(f"  confidently IPA-classified:       {n_ipa} ({100*n_ipa/n_lr_present:.3f}% of LR-covered universe)")
print(f"  MIXED at threshold (no class dominates, tot>=MIN_INF): {n_mixed_thresh}")
print(f"  any nonzero evidence of BOTH spanning AND internal_end reads (pre-threshold): {n_any_both}")

print(f"\n  SR shape unfittable (insufficient_bins) by class:")
for c in CLASSES:
    n_tot = len(by_cls[c]); n_ins = n_tot - len(by_cls_ok[c])
    print(f"    {c:15s} {n_ins:5d}/{n_tot:5d} ({100*n_ins/n_tot:.1f}%) unfittable")

print(f"\n  SR high_conf (mandatory CLAUDE.md filter: jnc>=20 & flank_cov>=10) among fittable, by class:")
for c in CLASSES:
    ok = by_cls_ok[c]
    hc = by_cls_hc[c]
    print(f"    {c:15s} {len(hc):5d}/{len(ok):5d} ({0 if not ok else 100*len(hc)/len(ok):.1f}%) high_conf")

print("\ndone: wrote shape_class_distributions_A549.tsv, shape_auc_A549.tsv, "
      "shape_nascent_inference_A549.tsv", flush=True)
