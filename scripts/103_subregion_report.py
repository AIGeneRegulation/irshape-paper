#!/usr/bin/env python3
"""Brain/blood subregion re-run -- FINAL REPORT (SLURM CPU, LOCAL FILES
ONLY, NO NETWORK). Last stage of the chain.

Fixes the composition confound identified in results/brain_subregion_check.md:
re-runs the factor-IR attribution (scripts 85-94 / results/factor_ir_attribution.md)
restricted to ONE brain subregion (Brain - Cortex) and Whole-Blood-only, at
n=100/group instead of the original n=60/group pooled across 12 brain
subregions (+ EBV-transformed lymphocytes in "blood"). Part 3 (eCLIP
target-specificity) is DROPPED for this re-run: the eCLIP panel is
K562/HepG2-derived and cannot be validly applied to brain/blood tissue.

Writes: results/subregion_rerun.md
"""
import os
import sys

import pandas as pd

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results/subregion_rerun"
OLD_RES = f"{ROOT}/results/factor_ir"
GROUPS = ["CORTEX", "BLOOD"]

PREV_BRAIN_FACTORS = ["PTBP1", "SRRM3", "SRRM4", "NOVA1", "DDX3X", "NCBP2", "MATR3",
                      "HNRNPU", "FUS", "CELF1", "MBNL1", "MBNL2"]
PREV_BLOOD_FACTORS = ["HNRNPK", "CDC5L", "TAF15", "CPSF6", "QKI"]
STRONG_THRESH = 0.10


def build_comparison(assoc_new, assoc_old):
    rows = []
    for factor in PREV_BRAIN_FACTORS:
        before = assoc_old[(assoc_old["factor"] == factor) & (assoc_old["tissue"] == "BRAIN")]
        after = assoc_new[(assoc_new["factor"] == factor) & (assoc_new["group"] == "CORTEX")]
        rows.append({
            "factor": factor, "prev_group": "BRAIN (mixed, 12 subregions)",
            "new_group": "CORTEX (Brain - Cortex only)",
            "mean_r_before": before["mean_r"].iloc[0] if len(before) else float("nan"),
            "mean_r_after": after["mean_r"].iloc[0] if len(after) else float("nan"),
        })
    for factor in PREV_BLOOD_FACTORS:
        before = assoc_old[(assoc_old["factor"] == factor) & (assoc_old["tissue"] == "BLOOD")]
        after = assoc_new[(assoc_new["factor"] == factor) & (assoc_new["group"] == "BLOOD")]
        rows.append({
            "factor": factor, "prev_group": "BLOOD (mixed, +11 EBV lines)",
            "new_group": "BLOOD (Whole Blood only)",
            "mean_r_before": before["mean_r"].iloc[0] if len(before) else float("nan"),
            "mean_r_after": after["mean_r"].iloc[0] if len(after) else float("nan"),
        })
    comp = pd.DataFrame(rows)
    comp["abs_before"] = comp["mean_r_before"].abs()
    comp["abs_after"] = comp["mean_r_after"].abs()
    comp["delta_abs_r"] = comp["abs_after"] - comp["abs_before"]
    return comp


def main():
    assoc_new = pd.read_csv(f"{RES}/factor_group_association.tsv", sep="\t")
    assoc_old = pd.read_csv(f"{OLD_RES}/factor_tissue_association.tsv", sep="\t")

    comp = build_comparison(assoc_new, assoc_old)

    n_before_clear = (comp["abs_before"] >= STRONG_THRESH).sum()
    n_after_clear = (comp["abs_after"] >= STRONG_THRESH).sum()

    with open(f"{ROOT}/results/subregion_rerun.md", "w") as md:
        md.write("# Brain/blood subregion re-run -- fixing the composition confound\n\n")
        md.write("Re-run of `results/factor_ir_attribution.md` (scripts 85-94) restricted to a "
                 "single brain subregion and Whole-Blood-only, at n=100/group, per the confound "
                 "flagged in `results/brain_subregion_check.md`. All local; scripts 95-103; SLURM "
                 "jobs chained via --dependency=afterok, submitted and NOT monitored per "
                 "instruction.\n\n")

        md.write("## Design changes vs the original run\n\n")
        md.write("- **CORTEX**: ONE brain subregion only -- **Brain - Cortex** (n=100), chosen "
                 "because it had more eligible samples (257) than Brain - Frontal Cortex BA9 "
                 "(209) in the eligible pool (present in the PSI matrix, TPM matrix, and "
                 "recount3 GTEx metadata). The original BRAIN group pooled 12 subregions, "
                 "none exceeding n=10 at the old n=60 draw.\n")
        md.write("- **BLOOD**: **Whole Blood only** (n=100); all 182 eligible-pool "
                 "EBV-transformed-lymphocyte samples excluded by construction (SMTSD filter). "
                 "The original BLOOD group included 11/60 EBV-transformed-lymphocyte samples.\n")
        md.write("- n raised from 60 to 100/group (compute is free; n=60 was flagged as "
                 "underpowered for individual-level variation).\n")
        md.write("- Part 3 (eCLIP target-specificity) **dropped entirely** -- the eCLIP panel is "
                 "K562/HepG2-derived and cannot be validly applied to brain/blood tissue; a null "
                 "there would be uninterpretable. Not re-run.\n")
        md.write("- Everything else identical to the original run: within-group demeaned IR, "
                 "proliferation (MKI67/PCNA/cell-cycle composite) + RIN regressed out, VIPER "
                 "v2-crosswalk activity (all 208 scorable factors), per-factor mean r.\n\n")

        md.write("## Part 2 -- factor x group association table (n=100/group)\n\n")
        md.write(f"Full table: `results/subregion_rerun/factor_group_association.tsv` "
                 f"({len(assoc_new)} factor x group rows, {assoc_new['factor'].nunique()} factors "
                 f"x {assoc_new['group'].nunique()} groups).\n\n")
        md.write("Top 20 factor x group associations by |mean_r|:\n\n")
        top20 = assoc_new.reindex(assoc_new["mean_r"].abs().sort_values(ascending=False).index).head(20)
        md.write(top20.to_markdown(index=False))
        md.write("\n\n")

        md.write("## Side-by-side: previous (mixed) vs now (homogeneous)\n\n")
        md.write("Previously top-ranked BRAIN and BLOOD factors from "
                 "`results/factor_ir_attribution.md`, re-measured within a single subregion / "
                 "cell type. `mean_r_before` = mixed-composition group (old n=60); "
                 "`mean_r_after` = homogeneous group (new n=100).\n\n")
        show_cols = ["factor", "prev_group", "new_group", "mean_r_before", "mean_r_after", "delta_abs_r"]
        md.write(comp[show_cols].round(4).to_markdown(index=False))
        md.write(f"\n\n**{n_before_clear}/{len(comp)}** cleared |r|>=0.1 before (mixed); "
                 f"**{n_after_clear}/{len(comp)}** clear |r|>=0.1 now (homogeneous).\n\n")

        md.write("## Verdict\n\n")
        if n_after_clear >= 0.8 * n_before_clear and n_after_clear > 0:
            verdict = ("Signal largely **survives** within a single subregion/cell type: most "
                       "previously top-ranked factors retain |r|>=0.1 in the homogeneous group.")
        elif n_after_clear > 0:
            verdict = ("Signal **attenuates**: a minority of previously top-ranked factors retain "
                       "|r|>=0.1 once subregion/cell-type composition is held fixed, consistent "
                       "with the original associations being partly driven by between-subregion "
                       "(tissue-identity) variation rather than purely within-region, "
                       "across-individual regulation.")
        else:
            verdict = ("Signal **collapses**: essentially none of the previously top-ranked "
                       "factors retain |r|>=0.1 once subregion/cell-type composition is held "
                       "fixed -- the original brain/blood associations were driven predominantly "
                       "by between-group (tissue-identity) composition, not within-tissue "
                       "individual variation.")
        md.write(verdict + "\n\n")

        md.write("## Limits\n\n")
        md.write("- **Crosswalk skew unchanged**: only the ~208 factors surviving the v2 "
                 "coordinate crosswalk (>=20 mapped targets) can appear at all; core "
                 "spliceosome/general RNA-binding factors remain structurally over-represented.\n")
        md.write("- **Activity is inferred, not measured**: VIPER estimates from an independent "
                 "cell-line regulon panel (ENCORE K562/HepG2 + ENASFS), applied to GTEx PSI.\n")
        md.write("- **Transcription rate is not controlled** -- proliferation + RIN remain the "
                 "only confound control, an accepted scope limit carried over from the original "
                 "run.\n")
        md.write("- **Part 3 (eCLIP target-specificity) dropped as untestable**: the eCLIP panel "
                 "is K562/HepG2-derived and has no valid application to brain/blood tissue "
                 "without tissue-matched binding data; no null or positive result from it should "
                 "be inferred here.\n")

    print(f"\nWrote {ROOT}/results/subregion_rerun.md")


if __name__ == "__main__":
    sys.exit(main())
