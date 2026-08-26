#!/usr/bin/env python3
"""Knockdown-reproducibility probe, delta step (SLURM CPU, LOCAL FILES ONLY,
NO NETWORK) -- forms TWO independent single-replicate KD-vs-control
comparisons per factor from the 14 per-replicate irshape engine runs in
results/kd_replicate/ (produced by slurm/159_kd_replicate_engine_run.sh),
mirroring scripts/67_stage0_delta_ir.py's pooled-arm code path exactly
(same mask_policy=="best_perf" restriction, same high-confidence filter:
informative reads = intron_abundance_Ai + max(splice_left,splice_right) >=
20 AND warn_LowCover==False as the flank>=10 proxy -- see scripts/67
docstring for why warn_LowCover==False guarantees flank>=10), applied
independently within each comparison and required in both arms of that
comparison.

comp1 = KD_rep1 vs control_rep1, comp2 = KD_rep2 vs control_rep2.
Controls: SRSF1/PCBP1/TIA1/U2AF2 all share ctrl_splicing_rep1/rep2 (so
those four factors' comp1/comp2 draw on the SAME two control runs -- not
independent of each other); UPF1 uses its own ctrl_upf1_rep1/rep2.

Also runs the sanity check: per factor, Spearman correlation of each
comparison's delta_ir against the existing POOLED delta_ir in
results/stage0_probe/delta_<factor>.tsv (over the intron intersection), and
the fraction of introns where the pooled value falls between comp1 and
comp2 -- flagged, not silently trusted, per instructions.

Writes:
  results/trans_biology/kd_replicate_deltas.tsv
    (factor, intron_id, delta_ir_comp1, residual_comp1, delta_ir_comp2, residual_comp2)
  results/trans_biology/kd_replicate_sanity.tsv
    (factor, comparison, n_common_with_pooled, spearman_r, frac_pooled_between)
Prints row counts per factor and the join fraction to regulon_table.tsv.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
KDREP = f"{RES}/kd_replicate"
STAGE0 = f"{RES}/stage0_probe"
OUT = f"{RES}/trans_biology"
os.makedirs(OUT, exist_ok=True)

INFORM_MIN = 20
FLANK_MIN_PROXY_COL = "warn_LowCover"  # False => flank>=10 guaranteed (scripts/67 docstring)
MASK_POLICY = "best_perf"              # same mask policy as the pooled stage0 analysis

FACTORS = {
    "SRSF1": ("srsf1_kd", "ctrl_splicing"),
    "PCBP1": ("pcbp1_kd", "ctrl_splicing"),
    "TIA1": ("tia1_kd", "ctrl_splicing"),
    "U2AF2": ("u2af2_kd", "ctrl_splicing"),
    "UPF1": ("upf1_kd", "ctrl_upf1"),
}


def load_rep(label):
    df = pd.read_csv(f"{KDREP}/{label}.tsv", sep="\t", low_memory=False)
    df = df[df["mask_policy"] == MASK_POLICY].copy()
    ae = df[["splice_left", "splice_right"]].max(axis=1)
    inform = df["intron_abundance_Ai"].fillna(0) + ae.fillna(0)
    df["_hiconf"] = (inform >= INFORM_MIN) & (df[FLANK_MIN_PROXY_COL] == False)  # noqa: E712
    return df.set_index("intron_id")


print(f"loading 14 per-replicate engine runs (mask_policy=={MASK_POLICY!r})...", flush=True)
reps = {}
for kd_arm, ctrl_arm in FACTORS.values():
    for arm in (kd_arm, ctrl_arm):
        for r in (1, 2):
            label = f"{arm}_rep{r}"
            if label in reps:
                continue
            reps[label] = load_rep(label)
            print(f"  {label}: {len(reps[label])} rows, {reps[label]['_hiconf'].sum()} high-conf", flush=True)

all_rows = []
sanity_rows = []
print("\nforming comparisons...", flush=True)
for factor, (kd_arm, ctrl_arm) in FACTORS.items():
    pooled = pd.read_csv(f"{STAGE0}/delta_{factor}.tsv", sep="\t").set_index("intron_id")["delta"]

    comp_delta = {}
    for c, r in ((1, 1), (2, 2)):
        kd = reps[f"{kd_arm}_rep{r}"]
        ctrl = reps[f"{ctrl_arm}_rep{r}"]
        common = kd.index[kd["_hiconf"]].intersection(ctrl.index[ctrl["_hiconf"]])
        delta = (kd.loc[common, "IRratio_corrected"] - ctrl.loc[common, "IRratio_corrected"]).dropna()
        comp_delta[c] = delta

        # sanity check vs pooled
        joint = pooled.index.intersection(delta.index)
        if len(joint) >= 2:
            rho, _ = spearmanr(delta.loc[joint], pooled.loc[joint])
        else:
            rho = float("nan")
        sanity_rows.append(dict(factor=factor, comparison=f"comp{c}", n_common_with_pooled=len(joint),
                                 spearman_r=rho))
        print(f"[{factor}] comp{c} ({kd_arm}_rep{r} vs {ctrl_arm}_rep{r}): "
              f"n_hiconf_both_arms={len(delta)}, vs-pooled Spearman r={rho:.3f} (n={len(joint)})", flush=True)

    both = comp_delta[1].index.intersection(comp_delta[2].index)
    d1 = comp_delta[1].loc[both]
    d2 = comp_delta[2].loc[both]
    res1 = d1 - d1.mean()
    res2 = d2 - d2.mean()

    joint = pooled.index.intersection(both)
    if len(joint) > 0:
        between = ((pooled.loc[joint] >= np.minimum(d1.loc[joint], d2.loc[joint])) &
                   (pooled.loc[joint] <= np.maximum(d1.loc[joint], d2.loc[joint])))
        frac_between = float(between.mean())
    else:
        frac_between = float("nan")
    for c in (1, 2):
        sanity_rows[-2 if c == 1 else -1]["frac_pooled_between"] = frac_between

    out_df = pd.DataFrame({
        "factor": factor, "intron_id": both,
        "delta_ir_comp1": d1.values, "residual_comp1": res1.values,
        "delta_ir_comp2": d2.values, "residual_comp2": res2.values,
    })
    all_rows.append(out_df)
    print(f"[{factor}] n introns passing filter in BOTH comparisons: {len(out_df)}; "
          f"pooled-between-comp1/comp2 fraction (joint n={len(joint)}): {frac_between:.3f}", flush=True)

final = pd.concat(all_rows, ignore_index=True)
final.to_csv(f"{OUT}/kd_replicate_deltas.tsv", sep="\t", index=False)
print(f"\nwrote {OUT}/kd_replicate_deltas.tsv ({len(final)} rows total)", flush=True)
print(final.groupby("factor").size().to_string(), flush=True)

sanity_df = pd.DataFrame(sanity_rows)
sanity_df.to_csv(f"{OUT}/kd_replicate_sanity.tsv", sep="\t", index=False)
print(f"wrote {OUT}/kd_replicate_sanity.tsv", flush=True)
print(sanity_df.to_string(index=False), flush=True)

# join fraction to regulon_table.tsv
regulon_ids = set(pd.read_csv(f"{OUT}/regulon_table.tsv", sep="\t")["intron_id"])
for factor in FACTORS:
    fset = set(final.loc[final["factor"] == factor, "intron_id"])
    joined = fset & regulon_ids
    frac = len(joined) / len(fset) if fset else float("nan")
    print(f"[join] {factor}: {len(fset)} kd_replicate_deltas introns, "
          f"{len(joined)} present in regulon_table.tsv ({frac:.1%})", flush=True)
