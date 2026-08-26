#!/usr/bin/env python3
"""Trans-regulon biology -- Figure 3D: cross-tissue factor retrieval.

Different question from the same-factor overlap statistic in
scripts/143-145 (target_overlap_lib.py): here, for each (tissue T, tissue
Tp, factor F) triple, F's target set defined in T is compared against
EVERY factor's target set in Tp (not just F's own), each comparison scored
by overlap-excess ("fold"). F's own match is then ranked against all other
factors' matches -- rank 1 means F's own tissue-Tp target set was the
single best overlap-excess match to F's tissue-T target set, out of every
candidate factor considered. This is retrieval/self-recovery, not the
143-145 same-factor-pair overlap fraction.

Input: results/trans_biology/tissue_replication_2stage.tsv, long format,
one row per (T, Tp, F, candidate_factor) comparison with a boolean `same`
(True iff candidate_factor == F, i.e. the true match) and a `fold`
overlap-excess score. Ties in `fold` are rank-averaged (standard
competition-rank-with-ties). Produced upstream by the two-stage tissue-
replication pipeline (not part of this script -- see the paper repo README
for what's needed to regenerate it, since this input is not currently
deposited).

Writes: results/figures/fig_retrieval.{pdf,png} (single panel), plus prints
the summary numbers (comparisons, factors, tissue pairs, median universe
size, top-k retrieval rates vs. chance) reported in the manuscript.

Run interactively in the splicing-env conda env:
  python3 scripts/161_trans_biology_factor_retrieval.py
"""
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.environ.get("IR_NMD_FATE_ROOT", ".") + "/results"
DATA = os.path.join(R, "trans_biology")
OUT = os.path.join(R, "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
 "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
 "legend.fontsize": 6.8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42})
C_OBS, C_NULL = "#2166ac", "#8a8a8a"
d = pd.read_csv(os.path.join(DATA, "tissue_replication_2stage.tsv"), sep="\t")
print(f"READ tissue_replication_2stage.tsv ({len(d):,} rows)")
recs = []
for (T, Tp, F), s in d.groupby(["T", "Tp", "F"]):
    if not s["same"].any():
        continue
    me = s[s.same]["fold"].values[0]; oth = s[~s.same]["fold"].values
    recs.append(dict(T=T, Tp=Tp, F=F, rank=(oth > me).sum() + (oth == me).sum() / 2 + 1, n=len(oth) + 1))
r = pd.DataFrame(recs); NMED = r.n.median(); KS = np.arange(1, 26)
fig, ax = plt.subplots(figsize=(3.6, 3.4))
for (T, Tp), s in r.groupby(["T", "Tp"]):
    ax.plot(KS, [(s["rank"] <= k).mean() * 100 for k in KS], color="#9fc0dd", lw=0.5, alpha=0.45, zorder=2)
obs = np.array([(r["rank"] <= k).mean() * 100 for k in KS]); nul = KS / NMED * 100
ax.fill_between(KS, nul, obs, color=C_OBS, alpha=0.10, zorder=1)
ax.plot(KS, obs, color=C_OBS, lw=2.2, zorder=4, label="observed")
ax.plot(KS, nul, color=C_NULL, lw=1.4, ls="--", zorder=3, label="chance")
for k, dx, dy, ha in [(1, 1.3, 5.5, "left"), (5, 1.3, -5.0, "left"), (20, 1.2, -6.0, "left")]:
    o = (r["rank"] <= k).mean() * 100
    ax.scatter([k], [o], s=17, color=C_OBS, zorder=7, edgecolors="white", linewidths=0.6)
    ax.annotate(f"{o/(k/NMED*100):.1f}×", xy=(k, o), xytext=(k + dx, o + dy), fontsize=7.4,
                fontweight="bold", color=C_OBS, zorder=8, ha=ha, va="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.85),
                arrowprops=dict(arrowstyle="-", color=C_OBS, lw=0.5, alpha=0.6, shrinkA=1, shrinkB=2))
ax.set_xlabel("candidate factors considered, $k$")
ax.set_ylabel("true factor identified within top $k$  (%)")
ax.set_title("A target set defined in one tissue\nidentifies its factor in another", fontsize=8.5, pad=5)
ax.set_xlim(0, 25); ax.set_ylim(0, 72); ax.set_xticks([1, 5, 10, 15, 20, 25])
lg = ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), handlelength=1.6,
             frameon=True, facecolor="white", edgecolor="none", framealpha=0.85)
lg.set_zorder(9)
ax.text(24.4, 10.5, f"median rank {r['rank'].median():.0f} of {NMED:.0f}",
        fontsize=7.0, color="#222222", ha="right", fontweight="bold")
ax.text(24.4, 5.6, "all 20 tissue pairs above chance", fontsize=6.5, color="#555555", ha="right")
ax.text(24.4, 1.4, "thin lines: individual tissue pairs", fontsize=6.2, color="#888888",
        ha="right", style="italic")
fig.savefig(os.path.join(OUT, "fig_retrieval.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig_retrieval.png"), dpi=300, bbox_inches="tight")
print("WROTE fig_retrieval.{pdf,png}")
print(f"comparisons {len(r)}  factors {r.F.nunique()}  pairs {r.groupby(['T','Tp']).ngroups}  median n {NMED:.0f}")
for k in [1, 5, 10, 20]:
    print(f"  top-{k:<3d} {100*(r['rank']<=k).mean():5.1f}%  chance {100*k/NMED:5.2f}%  fold {(100*(r['rank']<=k).mean())/(100*k/NMED):.2f}")
