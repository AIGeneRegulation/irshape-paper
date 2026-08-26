#!/usr/bin/env python3
"""Factor-IR attribution -- PART 4 (tissue-specificity classification) + PART
5 (final report). SLURM CPU, LOCAL FILES ONLY, NO NETWORK. Last stage of the
chain -- writes the final deliverable.

PART 4: from the factor x tissue association table (script 92), classify
each factor as BROAD (|mean_r| clears a threshold in >=4/5 tissues, same
sign) or TISSUE-SPECIFIC (clears the threshold in exactly 1 tissue, with a
clear gap to the other 4). Sanity-checks named neural/PTBP1 factors.

PART 5: writes results/factor_ir_attribution.md consolidating the factor x
tissue table, the broad-vs-specific split, and the eCLIP specificity
calibration (script 93), plus the honest limits.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results/factor_ir"
TISSUES = ["BRAIN", "BLOOD", "MUSCLE", "TESTIS", "LIVER"]
STRONG_THRESH = 0.10
KNOWN_NEURAL = ["RBFOX2", "RBFOX1", "NOVA1", "NOVA2", "PTBP1", "PTBP2", "MBNL1", "MBNL2",
                "QKI", "CELF1", "CELF2", "SRRM4"]


def classify(assoc):
    wide = assoc.pivot(index="factor", columns="tissue", values="mean_r").reindex(columns=TISSUES)
    n_present = wide.notna().sum(axis=1)
    wide = wide[n_present == len(TISSUES)]

    abs_wide = wide.abs()
    sign_wide = np.sign(wide)
    max_tissue = abs_wide.idxmax(axis=1)
    max_val = abs_wide.max(axis=1)
    max_sign = wide.apply(lambda r: sign_wide.loc[r.name, max_tissue[r.name]], axis=1)

    n_clear_same_sign = ((sign_wide.eq(max_sign, axis=0)) & (abs_wide >= STRONG_THRESH)).sum(axis=1)
    others_mean_abs = (abs_wide.sum(axis=1) - max_val) / (len(TISSUES) - 1)
    specificity_gap = max_val - others_mean_abs

    broad = wide.index[n_clear_same_sign >= 4]
    specific = wide.index[(n_clear_same_sign == 1) & (specificity_gap > STRONG_THRESH)]

    return wide, max_tissue, max_val, specificity_gap, broad, specific


def main():
    assoc = pd.read_csv(f"{RES}/factor_tissue_association.tsv", sep="\t")
    eclip = pd.read_csv(f"{RES}/eclip_specificity.tsv", sep="\t")

    wide, max_tissue, max_val, spec_gap, broad_factors, specific_factors = classify(assoc)
    print(f"BROAD factors (n={len(broad_factors)}): {list(broad_factors)}")
    print(f"TISSUE-SPECIFIC factors (n={len(specific_factors)}): {list(specific_factors)}")

    broad_ranked = assoc[assoc["factor"].isin(broad_factors)].groupby("factor")["mean_r"].apply(
        lambda x: x.abs().mean()).sort_values(ascending=False)

    specific_by_tissue = {}
    for t in TISSUES:
        facs = [f for f in specific_factors if max_tissue[f] == t]
        facs_ranked = sorted(facs, key=lambda f: -spec_gap[f])
        specific_by_tissue[t] = facs_ranked

    with open(f"{ROOT}/results/factor_ir_attribution.md", "w") as md:
        md.write("# Factor-IR attribution map (within-tissue)\n\n")
        md.write("Which trans splicing factors are most associated with intron retention, and in "
                 "which tissues -- an ATTRIBUTION map (not a confound-closing predictive test). "
                 "All local; scripts 85-94; SLURM jobs chained via --dependency=afterok, submitted "
                 "and NOT monitored per instruction.\n\n")

        md.write("## Design\n\n")
        md.write("- 5 tissues (BRAIN, BLOOD, MUSCLE, TESTIS, LIVER), n=60 samples/tissue "
                 "(300 total) -- a stated compute-bounded subsample, well below the full "
                 "2931/1048/881/410/251-sample cohorts, chosen for real within-tissue power "
                 "(7.5x Stage 1's n=8) while remaining tractable.\n")
        md.write("- SF activity: VIPER, v2 (CO_A) crosswalk regulons, all 208 scorable factors "
                 "(>=20 mapped targets), signature centered on EACH TISSUE'S OWN mean PSI "
                 "(not a global cross-tissue mean) -- the correct design for a within-tissue, "
                 "across-individual test.\n")
        md.write("- IR: irshape genome-wide, per individual, best_perf mask, high-confidence "
                 "filter.\n")
        md.write("- Confound control: proliferation signature (MKI67/PCNA/cell-cycle composite) "
                 "+ RIN ONLY, by design (no transcription-rate proxy -- out of scope per task).\n")
        md.write("- Association method (Part 2): per-intron demean IR within tissue (removes the "
                 "intron's own baseline), regress out proliferation+RIN (pooled OLS), correlate "
                 "residual against each factor's per-sample activity, per intron, per tissue.\n\n")

        md.write("## Part 2 -- factor x tissue association table\n\n")
        md.write(f"Full table: `results/factor_ir/factor_tissue_association.tsv` "
                 f"({len(assoc)} factor x tissue rows, {assoc['factor'].nunique()} factors x "
                 f"{assoc['tissue'].nunique()} tissues).\n\n")
        md.write("Top 20 factor x tissue associations by |mean_r|:\n\n")
        top20 = assoc.reindex(assoc["mean_r"].abs().sort_values(ascending=False).index).head(20)
        md.write(top20.to_markdown(index=False))
        md.write("\n\n")

        md.write("## Part 3 -- target-specificity check (eCLIP calibration)\n\n")
        if len(eclip) > 0:
            md.write(eclip.to_markdown(index=False))
            md.write("\n\n")
            sig = eclip[eclip["mannwhitney_p_target_greater"] < 0.05]
            md.write(f"**{len(sig)}/{len(eclip)} factor x tissue tests show significantly "
                     f"stronger |activity-IR correlation| at the factor's OWN eCLIP-bound "
                     f"introns than matched non-target introns (p<0.05, one-sided Mann-Whitney).** "
                     f"This calibrates how much of the ranked list (Part 2/4) to trust for factors "
                     f"with independent target evidence, and by extension how much confidence to "
                     f"place in factors lacking eCLIP.\n\n")
        else:
            md.write("No factor/tissue combination had enough eligible target+control introns "
                     "for a reliable test (see script 93 log for skip reasons).\n\n")

        md.write("## Part 4 -- broad vs tissue-specific factors\n\n")
        md.write(f"Classification: BROAD = |mean_r| >= {STRONG_THRESH} with consistent sign in "
                 f">=4/5 tissues. TISSUE-SPECIFIC = clears {STRONG_THRESH} in exactly 1 tissue, "
                 f"with a clear gap (>{STRONG_THRESH}) over the mean of the other 4.\n\n")
        md.write(f"### Top broad factors (n={len(broad_factors)} total, ranked by mean |r| "
                 "across tissues)\n\n")
        md.write(broad_ranked.head(20).to_frame("mean_abs_r").to_markdown())
        md.write("\n\n### Top tissue-specific factors per tissue\n\n")
        for t in TISSUES:
            facs = specific_by_tissue[t][:10]
            md.write(f"**{t}** (n={len(specific_by_tissue[t])} specific factors): "
                     f"{', '.join(facs) if facs else '(none clear this bar)'}\n\n")

        md.write("### Sanity check vs known biology\n\n")
        for f in KNOWN_NEURAL:
            if f in wide.index:
                row = wide.loc[f]
                status = "BROAD" if f in broad_factors else ("SPECIFIC:" + max_tissue.get(f, "?")
                          if f in specific_factors else "mixed/below threshold")
                md.write(f"- **{f}**: {row.round(3).to_dict()} -> {status}\n")
        md.write("\n")

        md.write("## Part 5 -- honest limits\n\n")
        md.write("- **Activity is inferred, not measured**: VIPER estimates from an independent "
                 "cell-line regulon panel (ENCORE K562/HepG2 + ENASFS), applied to GTEx PSI.\n")
        md.write("- **~10% crosswalk coverage, skewed toward large/well-characterized regulons**: "
                 "only factors that survived the v2 coordinate crosswalk with >=20 mapped targets "
                 "CAN appear in this map at all -- core spliceosome/general RNA-binding factors "
                 "are structurally over-represented among the 208 scorable factors; this affects "
                 "which factors CAN show up, not just how strongly.\n")
        md.write("- **eCLIP targets are K562/HepG2-derived**, applied to GTEx tissues by genomic "
                 "coordinate only -- whether the same binding occurs in these tissues is unknown, "
                 "not assumed away.\n")
        md.write("- **n=60/tissue is a compute-bounded subsample** (of up to 2931 available for "
                 "brain) -- within-tissue individual variation may be modest at this scale; "
                 "per-intron correlations here should be read as a feasibility-scale map, not a "
                 "final population estimate.\n")
        md.write("- **Proliferation is the only confound controlled**; transcription-rate is not "
                 "-- an accepted, stated scope limit for this specific claim, per instruction.\n")

    print(f"\nWrote {ROOT}/results/factor_ir_attribution.md")


if __name__ == "__main__":
    sys.exit(main())
