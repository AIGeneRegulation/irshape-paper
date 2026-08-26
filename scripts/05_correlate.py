#!/usr/bin/env python3
"""PART B step 7 (login) — correlate long-read PIR vs short-read IRratio.

Spearman correlation across common introns + scatter plot. Reports CLK1 intron4 rank.
Writes results/partB_proxy_validation.{png,md} and a merged tsv.
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
CLK1_I4 = "200859747-200860124"

def load(path, key, val):
    d = {}
    with open(path) as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        ci = {n: i for i, n in enumerate(hdr)}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            d[f[ci[key]]] = float(f[ci[val]])
    return d

pir = load(f"{RES}/partB_longread_pir.tsv", "intron", "PIR")
irr = load(f"{RES}/partB_shortread_irratio.tsv", "intron", "IRratio")
common = sorted(set(pir) & set(irr))
x = np.array([irr[i] for i in common])   # short-read
y = np.array([pir[i] for i in common])   # long-read
rho, p = spearmanr(x, y)
print(f"common introns: {len(common)}")
print(f"Spearman rho = {rho:.3f}  (p = {p:.2e})")

# merged tsv
with open(f"{RES}/partB_merged.tsv", "w") as o:
    o.write("intron\tshortread_IRratio\tlongread_PIR\n")
    for i in common:
        o.write(f"{i}\t{irr[i]:.4f}\t{pir[i]:.4f}\n")

# CLK1 intron4 ranks
clk1 = [i for i in common if i.startswith("CLK1") and CLK1_I4 in i]
clk1_line = "CLK1 intron4 not in common set"
if clk1:
    i = clk1[0]
    sr_rank = (np.sum(x <= irr[i]) / len(x)) * 100
    lr_rank = (np.sum(y <= pir[i]) / len(y)) * 100
    clk1_line = (f"CLK1 intron4 ({i}): short-read IRratio={irr[i]:.3f} (pct {sr_rank:.1f}), "
                 f"long-read PIR={pir[i]:.3f} (pct {lr_rank:.1f})")
print(clk1_line)

# scatter
plt.figure(figsize=(6, 6))
plt.scatter(x, y, s=6, alpha=0.3, color="#3366aa", edgecolors="none")
if clk1:
    i = clk1[0]
    plt.scatter([irr[i]], [pir[i]], s=90, color="crimson", marker="*",
                label="CLK1 intron4", zorder=5)
    plt.legend()
plt.xlabel("short-read recount3 IRratio (A549)")
plt.ylabel("long-read PIR (SG-NEx A549 dRNA)")
plt.title(f"IR proxy validation\nSpearman rho={rho:.3f} (n={len(common)})")
plt.tight_layout()
plt.savefig(f"{RES}/partB_proxy_validation.png", dpi=130)

with open(f"{RES}/partB_proxy_validation.md", "w") as o:
    o.write("# Part B — IR proxy validation (A549)\n\n")
    o.write(f"- Cell line: **A549** (only SG-NEx dRNA line also short-read queryable; "
            "HEYA8/Hct116 absent from encode1159).\n")
    o.write(f"- Long-read PIR from local SG-NEx A549 dRNA BAMs; short-read IRratio from "
            "recount3 A549 fraction bigWigs (SRP013565) + snaptron srav3h junctions.\n")
    o.write(f"- Common introns: **{len(common)}**.\n")
    o.write(f"- **Spearman rho = {rho:.3f}** (p = {p:.2e}).\n")
    o.write(f"- {clk1_line}.\n")
print("wrote partB_proxy_validation.{png,md} and partB_merged.tsv")
