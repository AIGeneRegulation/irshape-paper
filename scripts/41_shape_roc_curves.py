#!/usr/bin/env python3
"""READ-ONLY. Emit ROC curve points behind results/shape_auc_pooled_sweep.tsv's
scalar AUCs, using the exact same per-intron scores + labels (script 40's outputs):
  - results/shape_shortread_metrics_pooled_sweep.tsv  (RETENTION/IPA panel, per setting)
  - results/shape_shortread_metrics_A549.tsv           (fixed STRICT-fitted background pool,
    lr_cls in {SPLICED_DOM, NO_LR_EVIDENCE}, insufficient_bins==False -- identical filter to
    script 40's `background` list)
No engine code touched, no new compute submitted -- this only re-derives curve points from
already-materialized per-intron metrics tables (thousands of rows, seconds of work).
Writes results/roc_curve_points.tsv and prints a scalar-AUC cross-check against
results/shape_auc_pooled_sweep.tsv so curve and reported AUC are confirmed to match.
"""
import os
from sklearn.metrics import roc_curve, roc_auc_score

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"

SETTINGS = ["STRICT", "MEDIUM", "LENIENT", "MIN_VIABLE"]

# ---- 1. load panel (RETENTION/IPA), per setting, usable rows only ----
by_setting = {s: {"RETENTION": [], "IPA": []} for s in SETTINGS}
with open(f"{RES}/shape_shortread_metrics_pooled_sweep.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        setting = f[ci["setting"]]
        cls = f[ci["pooled_cls"]]
        if cls not in ("RETENTION", "IPA"):
            continue
        if f[ci["insufficient_bins"]] != "False":
            continue
        by_setting[setting][cls].append(dict(
            intron_id=f[ci["intron_id"]],
            uniformity=float(f[ci["uniformity"]]),
            cliff_score=float(f[ci["cliff_score"]]),
        ))

# ---- 2. fixed background pool (same filter as script 40) ----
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
        background.append(dict(
            uniformity=float(f[ci["uniformity"]]),
            cliff_score=float(f[ci["cliff_score"]]),
        ))
print(f"background pool (fixed, STRICT-fitted, reused across all settings): n={len(background)}")

# ---- 3. load reported scalar AUCs for cross-check ----
reported = {}
with open(f"{RES}/shape_auc_pooled_sweep.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        reported[f[ci["setting"]]] = dict(
            n_retention=int(f[ci["n_retention"]]), n_ipa=int(f[ci["n_ipa"]]), n_background=int(f[ci["n_background"]]),
            auc_ret_bg=float(f[ci["auc_retention_vs_background_uniformity"]]),
            auc_ipa_bg=float(f[ci["auc_ipa_vs_background_cliff"]]),
            auc_ret_ipa=float(f[ci["auc_retention_vs_ipa_uniformity"]]),
        )

def curve(pos, neg, metric):
    y = [1] * len(pos) + [0] * len(neg)
    s = [r[metric] for r in pos] + [r[metric] for r in neg]
    fpr, tpr, thr = roc_curve(y, s)
    auc = roc_auc_score(y, s)
    return fpr, tpr, thr, auc

out = open(f"{RES}/roc_curve_points.tsv", "w")
out.write("setting\tcomparison\tmetric\tn_pos\tn_neg\tpoint_idx\tfpr\ttpr\tthreshold\n")

print("\n=== curve AUC vs shape_auc_pooled_sweep.tsv (cross-check) ===")
for setting in SETTINGS:
    ret = by_setting[setting]["RETENTION"]
    ipa = by_setting[setting]["IPA"]
    rep = reported[setting]
    assert len(ret) == rep["n_retention"], (setting, len(ret), rep["n_retention"])
    assert len(ipa) == rep["n_ipa"], (setting, len(ipa), rep["n_ipa"])
    assert len(background) == rep["n_background"], (setting, len(background), rep["n_background"])

    comparisons = [
        ("retention_vs_ipa", "uniformity", ret, ipa, rep["auc_ret_ipa"]),
        ("retention_vs_background", "uniformity", ret, background, rep["auc_ret_bg"]),
        ("ipa_vs_background", "cliff_score", ipa, background, rep["auc_ipa_bg"]),
    ]
    for comp_name, metric, pos, neg, auc_reported in comparisons:
        fpr, tpr, thr, auc_computed = curve(pos, neg, metric)
        match = "OK" if abs(auc_computed - auc_reported) < 0.0005 else "MISMATCH"
        print(f"  {setting:10s} {comp_name:24s} {metric:12s} n_pos={len(pos):5d} n_neg={len(neg):5d} "
              f"AUC computed={auc_computed:.4f} reported={auc_reported:.4f} [{match}] npoints={len(fpr)}")
        for i, (f_, t_, r_) in enumerate(zip(fpr, tpr, thr)):
            out.write(f"{setting}\t{comp_name}\t{metric}\t{len(pos)}\t{len(neg)}\t{i}\t{f_:.6f}\t{t_:.6f}\t{r_:.6f}\n")
out.close()
print("\nwrote results/roc_curve_points.tsv")
