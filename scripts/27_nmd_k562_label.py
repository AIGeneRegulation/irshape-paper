#!/usr/bin/env python3
"""NMD label upgrade, part 3 (SLURM CPU, LOCAL FILES ONLY, NO NETWORK) --
two-perturbation consistency label, K562, replacing the HeLa-only NMD label
with one that sits in the same line as the fraction (Part C) and Ribo-seq
(Part B) data.

nmd_sensitive_k562 = intron IR rises in BOTH UPF1 KD (vs ENCSR174OYC ctrl)
AND UPF2 KD (vs ENCSR438MDN ctrl), each at Cliff's delta = +1.0 (full
non-parametric separation: both KD replicates individually exceed both
ctrl replicates). This is a CONSISTENCY criterion across two independent
ENCODE shRNA batches (different release dates, different shRNA reagents,
same cell line), not two underpowered p-value tests -- at n=2 vs n=2 no
p-value has usable resolution (min one-sided MWU p = 1/C(4,2) = 1/6), so
agreement in direction AND full rank-separation in BOTH independent
perturbations is the strongest signal actually available, and stands in
for the significance test.

Writes results/label_nmd_k562.tsv:
  intron_id, gene, IR_ctrl_upf1, IR_kd_upf1, delta_upf1, effect_upf1,
  IR_ctrl_upf2, IR_kd_upf2, delta_upf2, effect_upf2,
  rises_in_both, rises_in_upf1_only, rises_in_upf2_only, rises_in_neither,
  nmd_sensitive_k562
"""
import os, sys
from scipy.stats import pearsonr, spearmanr

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"

CLIFF_MIN = 1.0   # full separation: both KD reps > both ctrl reps

def read_tsv(path):
    with open(path) as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            yield dict(zip(hdr, line.rstrip("\n").split("\t")))

upf1 = {r["intron_id"]: r for r in read_tsv(f"{RES}/nmd_upf1_k562.tsv")}
upf2 = {r["intron_id"]: r for r in read_tsv(f"{RES}/nmd_upf2_k562.tsv")}
print(f"UPF1 arm: {len(upf1)} introns, UPF2 arm: {len(upf2)} introns", flush=True)

common = sorted(set(upf1) & set(upf2))
print(f"both-perturbation overlap: {len(common)} introns", flush=True)

rows = []
n_both = n_upf1_only = n_upf2_only = n_neither = n_sens = 0
d1_list, d2_list = [], []
for iid in common:
    r1, r2 = upf1[iid], upf2[iid]
    gene = r1["gene"]
    d1, e1 = float(r1["delta"]), float(r1["effect_size"])
    d2, e2 = float(r2["delta"]), float(r2["effect_size"])
    d1_list.append(d1); d2_list.append(d2)

    up1 = d1 > 0
    up2 = d2 > 0
    if up1 and up2:
        n_both += 1
    elif up1 and not up2:
        n_upf1_only += 1
    elif up2 and not up1:
        n_upf2_only += 1
    else:
        n_neither += 1

    nmd_sensitive = bool(up1 and e1 >= CLIFF_MIN and up2 and e2 >= CLIFF_MIN)
    n_sens += nmd_sensitive

    rows.append([iid, gene, r1["IR_ctrl"], r1["IR_kd"], r1["delta"], r1["effect_size"],
                 r2["IR_ctrl"], r2["IR_kd"], r2["delta"], r2["effect_size"],
                 up1 and up2, up1 and not up2, up2 and not up1, not up1 and not up2,
                 nmd_sensitive])

with open(f"{RES}/label_nmd_k562.tsv", "w") as o:
    o.write("intron_id\tgene\tIR_ctrl_upf1\tIR_kd_upf1\tdelta_upf1\teffect_upf1\t"
            "IR_ctrl_upf2\tIR_kd_upf2\tdelta_upf2\teffect_upf2\t"
            "rises_in_both\trises_in_upf1_only\trises_in_upf2_only\trises_in_neither\t"
            "nmd_sensitive_k562\n")
    for r in rows:
        o.write("\t".join(str(x) for x in r) + "\n")
print(f"wrote {len(rows)} rows -> {RES}/label_nmd_k562.tsv", flush=True)

print(f"\nrises_in_both={n_both} rises_in_upf1_only={n_upf1_only} "
      f"rises_in_upf2_only={n_upf2_only} rises_in_neither={n_neither} "
      f"(total={len(common)})", flush=True)
print(f"nmd_sensitive_k562 (both up, Cliff's delta>={CLIFF_MIN} in BOTH arms): "
      f"{n_sens}/{len(common)}", flush=True)

# -----------------------------------------------------------------------
# RP-gene (ribosomal protein) AS-NMD sanity check
# -----------------------------------------------------------------------
sens_genes = sorted({r[1] for r in rows if r[14]})
rp_sens = sorted(g for g in sens_genes if g.startswith("RPL") or g.startswith("RPS"))
print(f"\nnmd_sensitive_k562 genes: {len(sens_genes)} unique "
      f"({sens_genes[:30]}{'...' if len(sens_genes) > 30 else ''})", flush=True)
print(f"RP-gene (RPL*/RPS*) recurrence in nmd_sensitive_k562: "
      f"{len(rp_sens)}/{len(sens_genes)} genes -- {rp_sens}", flush=True)

# -----------------------------------------------------------------------
# UPF1 vs UPF2 per-intron delta correlation (trustworthiness of the label)
# -----------------------------------------------------------------------
pr, pp = pearsonr(d1_list, d2_list)
sr, sp = spearmanr(d1_list, d2_list)
print(f"\nUPF1 vs UPF2 delta correlation (n={len(common)}): "
      f"Pearson r={pr:.3f} (p={pp:.3g}), Spearman rho={sr:.3f} (p={sp:.3g})", flush=True)
