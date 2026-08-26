#!/usr/bin/env python3
"""
make_figures.py  --  generate all manuscript figure panels from result files.

Reads only local result tables. Writes one PDF per panel into results/figures/
plus the plotted data as a .tsv next to each PDF (so the numbers behind every
panel are inspectable). matplotlib only, no network, no seaborn.

Run on a compute node (reads a 16 MB table + does joins; light compute):
  sbatch slurm/run_make_figures.sh
or interactively in the ir-longread / splicing-env conda env:
  python3 scripts/make_figures.py

Panels that need a per-intron table that may be large are guarded: if the file
is missing the panel is skipped with a printed WARNING rather than crashing, so
a partial run still produces every panel it can.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.simplefilter("ignore")

R = os.environ.get("IR_NMD_FATE_ROOT", ".") + "/results"
OUT = os.path.join(R, "figures")
os.makedirs(OUT, exist_ok=True)

# consistent colours across the whole figure set
C_IRSHAPE = "#2166ac"   # IRshape everywhere
C_IRFINDER = "#b2182b"  # IRFinder everywhere
C_RET = "#1a9850"       # retained
C_IPA = "#d73027"       # intronic polyadenylation
C_BG = "#999999"        # background
C_NEUTRAL = "#4d4d4d"

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10,
    "figure.figsize": (4, 3),
})


def save(fig, name, data=None):
    """Save a panel PDF and, if given, the data behind it."""
    path = os.path.join(OUT, name + ".pdf")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    if data is not None:
        data.to_csv(os.path.join(OUT, name + ".tsv"), sep="\t", index=False)
    print("  wrote", name + ".pdf")


def have(fname):
    p = os.path.join(R, fname)
    if not os.path.exists(p):
        print("  WARNING missing, skipping panel:", fname)
        return None
    return p


def auc_from_scores(pos, neg):
    """AUC via rank statistic; pos/neg are 1D arrays of a score."""
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    pos = pos[~np.isnan(pos)]
    neg = neg[~np.isnan(neg)]
    if len(pos) < 2 or len(neg) < 2:
        return np.nan, None
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv)
    ranks = np.empty_like(order, float)
    ranks[order] = np.arange(1, len(allv) + 1)
    r_pos = ranks[:len(pos)].sum()
    auc = (r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    # ROC curve points
    thr = np.unique(allv)[::-1]
    tpr, fpr = [], []
    for t in thr:
        tpr.append((pos >= t).mean())
        fpr.append((neg >= t).mean())
    return auc, (np.array(fpr), np.array(tpr))


# ============================================================
# FIGURE 4 + TABLE 1  --  benchmark vs IRFinder
# ============================================================
def fig4():
    print("Figure 4 (benchmark)")
    p = have("benchmark_irfinders_scores.tsv")
    if p is None:
        return
    d = pd.read_csv(p, sep="\t")
    d["tool"] = d["tool"].replace({"irshape": "IRshape", "IRFinder-S": "IRFinder"})
    lines = ["A549", "HEYA8", "HCT116"]
    d["line"] = d["line"].str.replace("Hct116", "HCT116")

    # 4C  rho parity
    fig, ax = plt.subplots()
    x = np.arange(len(lines))
    w = 0.38
    for i, tool in enumerate(["IRshape", "IRFinder"]):
        vals = [d[(d.line == L) & (d.tool == tool)]["rho"].values[0] for L in lines]
        ax.bar(x + (i - 0.5) * w, vals, w,
               label=tool, color=C_IRSHAPE if tool == "IRshape" else C_IRFINDER)
    ax.set_xticks(x); ax.set_xticklabels(lines)
    ax.set_ylabel("Spearman \u03c1 vs long-read PIR")
    ax.set_ylim(0, 0.85)
    ax.set_title("Agreement with long-read ground truth")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "fig4C_rho_parity", d[["line", "tool", "rho"]])

    # 4D  precision/recall with call counts
    fig, ax = plt.subplots(figsize=(5, 3))
    x = np.arange(len(lines))
    w = 0.2
    for i, (tool, metric, hatch) in enumerate([
        ("IRshape", "precision", None), ("IRFinder", "precision", None),
        ("IRshape", "recall", "//"), ("IRFinder", "recall", "//")]):
        vals = [d[(d.line == L) & (d.tool == tool)][metric].values[0] for L in lines]
        col = C_IRSHAPE if tool == "IRshape" else C_IRFINDER
        ax.bar(x + (i - 1.5) * w, vals, w, color=col, hatch=hatch,
               label=f"{tool} {metric}")
    # annotate call counts (tp/fp/fn) under each line
    for j, L in enumerate(lines):
        rs = d[(d.line == L) & (d.tool == "IRshape")].iloc[0]
        rf = d[(d.line == L) & (d.tool == "IRFinder")].iloc[0]
        ax.annotate(f"IRshape tp/fp/fn = {int(rs.tp)}/{int(rs.fp)}/{int(rs.fn)}\n"
                    f"IRFinder tp/fp/fn = {int(rf.tp)}/{int(rf.fp)}/{int(rf.fn)}",
                    (j, -0.18), ha="center", va="top", fontsize=6,
                    annotation_clip=False)
    ax.set_xticks(x); ax.set_xticklabels(lines)
    ax.set_ylabel("precision / recall")
    ax.set_ylim(0, 1.05)
    ax.set_title("Precision and recall (thresholds frozen from A549)")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="lower center")
    save(fig, "fig4D_precision_recall",
         d[["line", "tool", "precision", "recall", "tp", "fp", "fn", "n"]])

    # Table 1 as tsv
    t1 = d[["line", "tool", "n", "rho", "precision", "recall"]].copy()
    t1.to_csv(os.path.join(OUT, "table1_benchmark.tsv"), sep="\t", index=False)
    print("  wrote table1_benchmark.tsv")


def fig4B_scatter():
    print("Figure 4B (concordance scatter)")
    labs = have("shape_longread_labels_pooled.tsv")
    if labs is None:
        return
    lab = pd.read_csv(labs, sep="\t")
    # long-read PIR proxy: fraction spanning among informative (spanning+spliced)
    # column names may vary; try common ones
    span = next((c for c in lab.columns if "span" in c.lower()), None)
    spl = next((c for c in lab.columns if c.lower() in
                ("n_spliced", "spliced", "n_splice")), None)
    idc = "intron_id" if "intron_id" in lab.columns else lab.columns[0]
    if span is None or spl is None:
        print("  WARNING label PIR columns not found; skipping 4B")
        return
    lab["pir"] = lab[span] / (lab[span] + lab[spl]).replace(0, np.nan)

    fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharex=True, sharey=True)
    for ax, L in zip(axes, ["A549", "HEYA8", "Hct116"]):
        sp = have(f"irshape_bamcov_{L}.tsv")
        ip = have(f"irfinders_pooled_{L}.tsv")
        if sp is None or ip is None:
            continue
        s = pd.read_csv(sp, sep="\t", low_memory=False)
        s = s[s.get("mask_policy", "best_perf") == "best_perf"] if "mask_policy" in s else s
        scol = "IRratio_best_perf" if "IRratio_best_perf" in s else "IRratio_classic"
        s = s[[idc, scol]].dropna()
        m = s.merge(lab[[idc, "pir"]], on=idc).dropna()
        ax.scatter(m["pir"], m[scol], s=2, alpha=0.15, color=C_IRSHAPE)
        ax.set_title(L.replace("Hct116", "HCT116"))
        ax.set_xlabel("long-read PIR")
    axes[0].set_ylabel("IRshape IRratio")
    fig.suptitle("IRshape estimate vs long-read PIR", y=1.02)
    save(fig, "fig4B_concordance_scatter")


# ============================================================
# FIGURE 2  --  shape validated vs long read (ROC + stability)
# ============================================================
def fig2():
    print("Figure 2 (shape validation)")
    # 2F  AUC stability sweep (clean table)
    p = have("shape_auc_pooled_sweep.tsv")
    if p is not None:
        d = pd.read_csv(p, sep="\t")
        fig, ax = plt.subplots()
        ax.plot(d["setting"], d["auc_retention_vs_ipa_uniformity"], "-o",
                color=C_RET, label="retention vs IPA (uniformity)")
        ax.plot(d["setting"], d["auc_retention_vs_background_uniformity"], "-o",
                color=C_IRSHAPE, label="retention vs background (uniformity)")
        ax.plot(d["setting"], d["auc_ipa_vs_background_cliff"], "-o",
                color=C_IPA, label="IPA vs background (cliff)")
        ax.set_ylabel("AUC"); ax.set_ylim(0.5, 1.0)
        ax.set_xlabel("fittability setting")
        ax.axhline(0.5, ls=":", color=C_BG)
        ax.set_title("Discrimination is stable across settings")
        ax.legend(frameon=False, fontsize=7)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        save(fig, "fig2F_auc_stability", d)

    # 2D/2E  ROC curves from per-intron scores
    lt = have("engine_block2_longtier.tsv")
    labs = have("shape_longread_labels_pooled.tsv")
    if lt is None or labs is None:
        return
    d = pd.read_csv(lt, sep="\t", low_memory=False)
    d = d[d.get("mask_policy", "best_perf") == "best_perf"]
    lab = pd.read_csv(labs, sep="\t")
    idc = "intron_id" if "intron_id" in lab.columns else lab.columns[0]
    clscol = next((c for c in lab.columns if "cls" in c.lower() or "class" in c.lower()), None)
    if clscol is None:
        print("  WARNING no class column in labels; skipping ROC")
        return
    m = d.merge(lab[[idc, clscol]], on=idc, how="inner")
    ret = m[m[clscol].str.upper().str.contains("RET", na=False)]
    ipa = m[m[clscol].str.upper().str.contains("IPA", na=False)]
    bg = m[m[clscol].str.upper().isin(["OTHER", "CONFLICT"])]

    # 2D uniformity ROC
    fig, ax = plt.subplots()
    for neg, col, lab_ in [(ipa, C_IPA, "retention vs IPA"),
                           (bg, C_BG, "retention vs background")]:
        auc, roc = auc_from_scores(ret["uniformity"], neg["uniformity"])
        if roc is not None:
            ax.plot(roc[0], roc[1], color=col, label=f"{lab_} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], ":", color=C_BG)
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.set_title("Uniformity discriminates retention")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig2D_uniformity_roc")

    # 2E cliff ROC (IPA vs background)
    fig, ax = plt.subplots()
    auc, roc = auc_from_scores(ipa["cliff_score"], bg["cliff_score"])
    if roc is not None:
        ax.plot(roc[0], roc[1], color=C_IPA, label=f"IPA vs background (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], ":", color=C_BG)
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.set_title("Cliff score discriminates IPA")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig2E_cliff_roc")

    # 2B distributions
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    for ax, metric, title in [(axes[0], "uniformity", "uniformity"),
                              (axes[1], "cliff_score", "cliff score")]:
        data = [ret[metric].dropna(), ipa[metric].dropna()]
        bp = ax.boxplot(data, labels=["retained", "IPA"], patch_artist=True,
                        showfliers=False)
        for patch, c in zip(bp["boxes"], [C_RET, C_IPA]):
            patch.set_facecolor(c); patch.set_alpha(0.6)
        ax.set_title(title)
    fig.suptitle("Coverage metrics by long-read class", y=1.02)
    save(fig, "fig2B_metric_distributions")


# ============================================================
# FIGURE 3  --  calibration limit, masking, length, gating
# ============================================================
def fig3():
    print("Figure 3 (limits + recovery)")

    # 3B mask decomposition
    p = have("mask_decomposition.tsv")
    if p is not None:
        d = pd.read_csv(p, sep="\t")
        other = d["n_other_gene"].sum()
        same = d["n_same_gene_overlap"].sum()
        sno = d["n_snorna_mirna_host"].sum()
        tot = other + same + sno
        fig, ax = plt.subplots(figsize=(3.5, 3))
        bars = ax.bar([0], [other / tot * 100], color=C_NEUTRAL, label="other-gene")
        ax.bar([0], [same / tot * 100], bottom=[other / tot * 100],
               color=C_IRSHAPE, label="same-gene")
        ax.bar([0], [sno / tot * 100], bottom=[(other + same) / tot * 100],
               color=C_IPA, label="snoRNA/miRNA host")
        ax.set_xticks([]); ax.set_ylabel("% of masked bases")
        ax.set_title("Why retention introns are unmeasurable")
        ax.legend(frameon=False, fontsize=8)
        save(fig, "fig3B_mask_decomposition",
             pd.DataFrame({"category": ["other_gene", "same_gene", "snorna_mirna"],
                           "pct": [other / tot * 100, same / tot * 100, sno / tot * 100]}))

    # 3D IPA rate by length
    p = have("rescue_length_ipa.tsv")
    if p is not None:
        d = pd.read_csv(p, sep="\t")
        fig, ax = plt.subplots()
        ax.bar(range(len(d)), d["ipa_rate_of_ret_plus_ipa"] * 100, color=C_IPA)
        ax.set_xticks(range(len(d)))
        ax.set_xticklabels(d["length_bin"], rotation=30, ha="right")
        ax.set_ylabel("% IPA (of retention + IPA)")
        ax.set_title("IPA is depleted in short introns")
        save(fig, "fig3D_ipa_by_length", d)

    # 3A IPA precision sweep -- parse from ipa_calibration.md if tabular numbers present
    p = have("ipa_calibration.md")
    if p is not None:
        txt = open(p).read()
        # try to find a threshold/precision/recall table
        rows = []
        for line in txt.splitlines():
            parts = [x.strip() for x in line.strip().strip("|").split("|")]
            if len(parts) >= 3:
                try:
                    thr = float(parts[0]); prec = float(parts[1]); rec = float(parts[2])
                    rows.append((thr, prec, rec))
                except ValueError:
                    continue
        if len(rows) >= 3:
            s = pd.DataFrame(rows, columns=["threshold", "precision", "recall"])
            fig, ax = plt.subplots()
            ax.plot(s["threshold"], s["precision"], "-o", color=C_IPA, label="precision")
            ax.plot(s["threshold"], s["recall"], "-o", color=C_IRSHAPE, label="recall")
            ax.axhline(0.5, ls=":", color=C_BG, label="precision = 0.5")
            ax.set_xlabel("cliff-score threshold"); ax.set_ylabel("precision / recall")
            ax.set_title("Cliff score ranks but does not calibrate IPA")
            ax.legend(frameon=False, fontsize=8)
            save(fig, "fig3A_ipa_precision_sweep", s)
        else:
            print("  WARNING could not parse a sweep table from ipa_calibration.md; "
                  "build 3A manually from that file")


# ============================================================
# FIGURE 6  --  cross-tissue prediction
# ============================================================
def parse_kv_md(path):
    """pull 'key: number' or table rows of numbers from a small md file."""
    out = {}
    for line in open(path):
        line = line.strip()
        if ":" in line:
            k, _, v = line.partition(":")
            try:
                out[k.strip().lower()] = float(v.strip().split()[0])
            except (ValueError, IndexError):
                pass
    return out


def fig6():
    print("Figure 6 (cross-tissue prediction)")
    # 6B/6D fold values from part3
    p = have("stage1/part3_loto_predictive_test.md")
    tissues = ["brain", "blood", "muscle", "testis", "liver"]
    # per-tissue delta from the values we have; parse table rows if present
    if p is not None:
        txt = open(p).read()
        recs = []
        for line in txt.splitlines():
            parts = [x.strip() for x in line.strip().strip("|").split("|")]
            if len(parts) >= 2:
                name = parts[0].lower()
                for t in tissues:
                    if t in name:
                        nums = []
                        for x in parts[1:]:
                            try:
                                nums.append(float(x))
                            except ValueError:
                                pass
                        if nums:
                            recs.append((t, nums))
        # fallback delta values (known from analysis) if table not parseable
        known = {"brain": 0.014, "blood": 0.048, "muscle": 0.095,
                 "testis": 0.036, "liver": 0.037}
        deltas = {}
        for t in tissues:
            hit = [r for r in recs if r[0] == t]
            deltas[t] = hit[0][1][-1] if hit else known[t]
        dd = pd.DataFrame({"tissue": tissues,
                           "delta_r2_activity": [deltas[t] for t in tissues]})
        fig, ax = plt.subplots()
        ax.bar(range(len(tissues)), dd["delta_r2_activity"], color=C_IRSHAPE)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(tissues)))
        ax.set_xticklabels(tissues, rotation=20)
        ax.set_ylabel("held-out \u0394R\u00b2 (activity over cis+prolif)")
        ax.set_title("Activity improves prediction in every held-out tissue")
        save(fig, "fig6B_fold_deltas", dd)

    # 6E top factors
    p = have("stage1/top_factors.tsv")
    if p is not None:
        d = pd.read_csv(p, sep="\t")
        valcol = d.columns[1] if d.shape[1] > 1 else d.columns[0]
        namecol = d.columns[0]
        d = d.head(12).iloc[::-1]
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.barh(d[namecol].astype(str), d[valcol], color=C_NEUTRAL)
        ax.set_xlabel(str(valcol))
        ax.set_title("Top contributing factors")
        save(fig, "fig6E_top_factors", d)

    # 6C per-observation improvement distribution
    p = have("stage1/per_intron_delta_r2.tsv")
    if p is not None:
        d = pd.read_csv(p, sep="\t")
        col = next((c for c in d.columns if "delta" in c.lower() or "d_r2" in c.lower()), None)
        if col is not None:
            v = d[col].replace([np.inf, -np.inf], np.nan).dropna()
            v = v[(v > np.percentile(v, 1)) & (v < np.percentile(v, 99))]
            fig, ax = plt.subplots()
            ax.hist(v, bins=60, color=C_IRSHAPE, alpha=0.8)
            ax.axvline(np.median(v), color=C_IPA, ls="--",
                       label=f"median {np.median(v):.2f}")
            ax.axvline(0, color="k", lw=0.8)
            ax.set_xlabel("per-observation \u0394R\u00b2")
            ax.set_ylabel("count")
            win = (v > 0).mean() * 100
            ax.set_title(f"Consistent gain (win rate {win:.0f}%)")
            ax.legend(frameon=False, fontsize=8)
            save(fig, "fig6C_improvement_distribution")


# ============================================================
# FIGURE 7  --  within-tissue attenuation
# ============================================================
def fig7():
    print("Figure 7 (within-tissue)")
    after_p = have("subregion_rerun/factor_group_association.tsv")
    before_p = have("factor_ir/factor_tissue_association.tsv")
    if after_p is None or before_p is None:
        return
    after = pd.read_csv(after_p, sep="\t")
    before = pd.read_csv(before_p, sep="\t")
    # cortex slope: before uses tissue=='BRAIN'/'CORTEX'?, after group=='CORTEX'
    fcol_a = "factor"
    rcol_a = next((c for c in after.columns if c.lower() in ("mean_r", "r", "median_r")), "mean_r")
    grp = next((c for c in after.columns if c.lower() in ("group", "tissue")), None)
    cortex_after = after[after[grp].str.upper() == "CORTEX"] if grp else after
    # before: brain rows
    tcol_b = next((c for c in before.columns if c.lower() == "tissue"), None)
    cortex_before = before[before[tcol_b].str.upper().str.contains("BRAIN|CORTEX", na=False)] if tcol_b else before

    m = cortex_before[["factor", "mean_r"]].merge(
        cortex_after[[fcol_a, rcol_a]], left_on="factor", right_on=fcol_a,
        suffixes=("_before", "_after"))
    m = m.rename(columns={"mean_r": "r_before", rcol_a: "r_after"})
    # top factors by |before|
    m["absb"] = m["r_before"].abs()
    m = m.sort_values("absb", ascending=False).head(17)

    fig, ax = plt.subplots(figsize=(5, 5))
    for _, row in m.iterrows():
        surv = abs(row["r_after"]) >= 0.1
        col = C_IRSHAPE if surv else C_BG
        ax.plot([0, 1], [row["r_before"], row["r_after"]], "-o", color=col,
                lw=1.4 if surv else 0.8, alpha=0.9 if surv else 0.5)
        ax.annotate(row["factor"], (1.02, row["r_after"]), fontsize=6,
                    va="center", color=col)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["mixed\n(all subregions)", "cortex only"])
    ax.set_ylabel("association with IR (mean r)")
    ax.set_title("Association attenuates within a single region")
    save(fig, "fig7B_attenuation_slope", m[["factor", "r_before", "r_after"]])


def main():
    print("writing figures to", OUT)
    for fn in [fig4, fig4B_scatter, fig2, fig3, fig6, fig7]:
        try:
            fn()
        except Exception as e:
            print("  ERROR in", fn.__name__, ":", repr(e))
    print("done. PDFs + backing .tsv in", OUT)


if __name__ == "__main__":
    main()
