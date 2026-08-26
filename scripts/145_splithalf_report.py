#!/usr/bin/env python3
"""Trans-regulon biology -- combine the split-half reproducibility shards
(scripts/143) and the cross-tissue recomputation (scripts/144) into the
final deliverables:

  results/trans_biology/splithalf_reproducibility.tsv
    (factor, tissue, split_id, set_type, n_half1, n_half2, n_overlap,
     pct_overlap, fold_over_chance, universe_size)
  results/trans_biology/splithalf_reproducibility_summary.md

Size strata use each factor x tissue's PUBLISHED 1%-FDR target count
(targets_permutation_summary.tsv, fdr_level=0.01, full 100-donor cohort --
job 41499685) as the size label, so split-half rows and cross-tissue rows
are stratified on the identical, already-published number.

SLURM CPU, LOCAL FILES ONLY, NO NETWORK.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
OUT = f"{ROOT}/results/trans_biology"
TMP = f"{OUT}/tmp_splithalf"
TISSUES = ["CORTEX", "BLOOD", "MUSCLE", "TESTIS", "LIVER"]

STRATA_EDGES = [(-1, 0, "0 (zero targets)"), (0, 500, "1-500"), (500, 5000, "501-5000"),
                (5000, 15000, "5001-15000"), (15000, np.inf, "15001+")]

HIGHLIGHTS = [("TIAL1", "TESTIS"), ("ILF2", "BLOOD"), ("SRRM4", "CORTEX"),
              ("SRRM3", "CORTEX"), ("NOVA1", "CORTEX")]


def stratum_label(n):
    if pd.isna(n):
        return "n/a"
    for lo, hi, label in STRATA_EDGES:
        if lo < n <= hi:
            return label
    return "n/a"


def med_iqr(s):
    s = s.dropna()
    if len(s) == 0:
        return (float("nan"),) * 3
    return s.median(), s.quantile(0.25), s.quantile(0.75)


def main():
    shards = sorted(glob.glob(f"{TMP}/splithalf_*.tsv"))
    if not shards:
        print("ERROR: no split-half shard files found", file=sys.stderr)
        sys.exit(1)
    n_expected = len(TISSUES) * 5  # N_CHUNKS=5 in scripts/143
    if len(shards) != n_expected:
        print(f"WARNING: found {len(shards)} shard files, expected {n_expected} -- "
              f"proceeding with what is present", flush=True)

    sh = pd.concat([pd.read_csv(f, sep="\t") for f in shards], ignore_index=True)
    sh = sh.sort_values(["tissue", "factor", "split_id", "set_type"]).reset_index(drop=True)
    cols = ["factor", "tissue", "split_id", "set_type", "n_half1", "n_half2",
            "n_overlap", "pct_overlap", "fold_over_chance", "universe_size"]
    sh[cols].to_csv(f"{OUT}/splithalf_reproducibility.tsv", sep="\t", index=False)
    print(f"wrote {OUT}/splithalf_reproducibility.tsv ({len(sh)} rows, "
          f"{sh['split_id'].nunique()} splits x {sh['tissue'].nunique()} tissues)")

    n_splits_by_tissue = sh.groupby("tissue")["split_id"].nunique()
    for t in TISSUES:
        got = n_splits_by_tissue.get(t, 0)
        if got < 50:
            print(f"WARNING: {t} has only {got}/50 splits present", flush=True)

    ct = pd.read_csv(f"{OUT}/crosstissue_recompute.tsv", sep="\t")

    pub = pd.read_csv(f"{OUT}/targets_permutation_summary.tsv", sep="\t")
    pub01 = pub[pub["fdr_level"] == 0.01][["factor", "tissue", "n_targets"]].rename(
        columns={"n_targets": "pub_n_targets"})

    sh = sh.merge(pub01, on=["factor", "tissue"], how="left")
    sh["stratum"] = sh["pub_n_targets"].apply(stratum_label)

    ct = ct.merge(pub01.rename(columns={"tissue": "tissue_a"}), on=["factor", "tissue_a"], how="left")
    ct["stratum"] = ct["pub_n_targets"].apply(stratum_label)

    lines = []
    lines.append("# Within-tissue split-half reproducibility ceiling for the cross-tissue "
                  "target-overlap statistic")
    lines.append("")
    lines.append("Question: the headline claim is that a median 95.5% of a factor's targets in "
                  "one tissue are targets in no other tissue. Is that low, or is it just what two "
                  "independent halves of the SAME tissue give you (measurement noise), i.e. what is "
                  "the reproducibility ceiling?")
    lines.append("")
    lines.append("Method: 50 random 50/50 donor splits per tissue (CORTEX/BLOOD/MUSCLE/TESTIS/LIVER, "
                  "100 donors each). In each half, independently: pivot -> per-intron demean of "
                  "IRratio_corrected -> regress out prolif_score+rin (pooled OLS) -> Pearson-correlate "
                  "residual against each factor's activity (scripts/102/111/129/141 method, exact "
                  "code in scripts/target_overlap_lib.py). Per factor: (a) 1%-permutation-FDR target "
                  "set (200 permutations, grid threshold search, scripts/136/141 procedure) and "
                  "(b) top-200-by-|r| target set -- PRIMARY comparison. Overlap between the two halves' "
                  "sets is restricted to introns testable in BOTH halves before ranking/selection "
                  "(same restriction, and same overlap code, used for the cross-tissue recomputation "
                  "below). pct_overlap = 100*n_overlap/n_half1 (half1 arbitrary reference label). "
                  "fold_over_chance = observed_overlap / (|A|*|B|/shared_universe_size).")
    lines.append("")
    lines.append("Cross-tissue number below is RECOMPUTED with the identical overlap function "
                  "(scripts/144), from the existing published factor_intron_r_<TISSUE>.parquet "
                  "(scripts/129) and targets_permutation_fdr01.tsv (scripts/141, job 41499685), "
                  "restricted to introns testable in both tissues, top-200 -- so both numbers below "
                  "come from one implementation.")
    lines.append("")

    # --- primary: top200, per tissue ---
    lines.append("## Primary comparison: top-200-by-|r| target sets")
    lines.append("")
    lines.append("| tissue | median split-half pct_overlap | IQR | median fold_over_chance | n factor-split rows |")
    lines.append("|---|---|---|---|---|")
    top_sh = sh[sh["set_type"] == "top200"]
    for t in TISSUES:
        sub = top_sh[top_sh["tissue"] == t]
        m, q1, q3 = med_iqr(sub["pct_overlap"])
        mf, _, _ = med_iqr(sub["fold_over_chance"])
        lines.append(f"| {t} | {m:.1f}% | [{q1:.1f}, {q3:.1f}] | {mf:.2f}x | {len(sub)} |")
    m_all, q1_all, q3_all = med_iqr(top_sh["pct_overlap"])
    lines.append(f"| **ALL (pooled)** | **{m_all:.1f}%** | [{q1_all:.1f}, {q3_all:.1f}] | "
                 f"{med_iqr(top_sh['fold_over_chance'])[0]:.2f}x | {len(top_sh)} |")
    lines.append("")

    ct_top = ct[ct["set_type"] == "top200"]
    m_ct, q1_ct, q3_ct = med_iqr(ct_top["pct_overlap"])
    lines.append(f"Cross-tissue (recomputed, top-200, all 10 tissue pairs pooled): "
                 f"median pct_overlap = **{m_ct:.1f}%** [{q1_ct:.1f}, {q3_ct:.1f}], "
                 f"median fold_over_chance = {med_iqr(ct_top['fold_over_chance'])[0]:.2f}x, "
                 f"n rows = {len(ct_top)}.")
    lines.append("")
    ratio = m_ct / m_all if m_all else float("nan")
    lines.append(f"**Ratio (cross-tissue median / within-tissue split-half median) = {ratio:.3f}.** "
                 f"A ratio near 1 means the cross-tissue 'specificity' number is indistinguishable "
                 f"from split-half measurement noise; a ratio well below 1 means genuine tissue "
                 f"specificity beyond the reproducibility ceiling.")
    lines.append("")

    # --- stratified by published FDR n_targets ---
    lines.append("## Stratified by factor's published 1%-FDR target-set size (size of the tail matters)")
    lines.append("")
    for set_type, label in [("top200", "top-200"), ("fdr01", "1% FDR")]:
        lines.append(f"### {label} sets")
        lines.append("")
        lines.append("| stratum (published n_targets @ 1% FDR) | median split-half pct_overlap (n rows) | "
                      "median cross-tissue pct_overlap (n rows) |")
        lines.append("|---|---|---|")
        for _, _, label_s in STRATA_EDGES:
            s_sh = sh[(sh["set_type"] == set_type) & (sh["stratum"] == label_s)]["pct_overlap"]
            s_ct = ct[(ct["set_type"] == set_type) & (ct["stratum"] == label_s)]["pct_overlap"]
            m1 = s_sh.median() if len(s_sh.dropna()) else float("nan")
            m2 = s_ct.median() if len(s_ct.dropna()) else float("nan")
            lines.append(f"| {label_s} | {m1:.1f}% (n={len(s_sh)}) | {m2:.1f}% (n={len(s_ct)}) |")
        lines.append("")

    # --- FDR01 overall (secondary) ---
    fdr_sh = sh[sh["set_type"] == "fdr01"]
    fdr_ct = ct[ct["set_type"] == "fdr01"]
    lines.append("## Secondary comparison: 1%-FDR target sets (overall, unstratified)")
    lines.append("")
    m_fsh, q1_fsh, q3_fsh = med_iqr(fdr_sh["pct_overlap"])
    m_fct, q1_fct, q3_fct = med_iqr(fdr_ct["pct_overlap"])
    lines.append(f"- Within-tissue split-half median pct_overlap: {m_fsh:.1f}% [{q1_fsh:.1f}, {q3_fsh:.1f}] "
                 f"(n={len(fdr_sh)})")
    lines.append(f"- Cross-tissue (recomputed) median pct_overlap: {m_fct:.1f}% [{q1_fct:.1f}, {q3_fct:.1f}] "
                 f"(n={len(fdr_ct)})")
    lines.append("")

    # --- highlighted factors ---
    lines.append("## Highlighted factor x tissue pairs")
    lines.append("")
    lines.append("| factor | tissue | split-half top200 pct_overlap (median) | split-half fdr01 "
                 "pct_overlap (median) | cross-tissue top200 pct_overlap (median vs other 4 tissues) |")
    lines.append("|---|---|---|---|---|")
    for factor, tissue in HIGHLIGHTS:
        sh_top = sh[(sh["factor"] == factor) & (sh["tissue"] == tissue) & (sh["set_type"] == "top200")]
        sh_fdr = sh[(sh["factor"] == factor) & (sh["tissue"] == tissue) & (sh["set_type"] == "fdr01")]
        ct_top = ct[(ct["factor"] == factor) & (ct["tissue_a"] == tissue) & (ct["set_type"] == "top200")]
        m_top = sh_top["pct_overlap"].median() if len(sh_top) else float("nan")
        m_fdr = sh_fdr["pct_overlap"].median() if len(sh_fdr) else float("nan")
        m_ctf = ct_top["pct_overlap"].median() if len(ct_top) else float("nan")
        n_note = "" if len(sh_top) else " (factor not present in this tissue's split-half data)"
        lines.append(f"| {factor} | {tissue} | {m_top:.1f}%{n_note} | {m_fdr:.1f}% | {m_ctf:.1f}% |")
    lines.append("")

    lines.append("## Honest read")
    lines.append("")
    if ratio < 0.5:
        lines.append(f"Split-half within-tissue overlap ({m_all:.1f}%) is well above the cross-tissue "
                     f"figure ({m_ct:.1f}%): the same tissue measured twice looks much more alike than "
                     f"two different tissues do. The tissue-specificity claim survives this check.")
    elif ratio < 0.8:
        lines.append(f"Split-half within-tissue overlap ({m_all:.1f}%) is somewhat higher than the "
                     f"cross-tissue figure ({m_ct:.1f}%), but the gap is not large. Some of the apparent "
                     f"'tissue specificity' may reflect measurement noise rather than true biology; "
                     f"treat the specificity claim with more caution than a wide gap would justify.")
    else:
        lines.append(f"Split-half within-tissue overlap ({m_all:.1f}%) is close to (or below) the "
                     f"cross-tissue figure ({m_ct:.1f}%). This means two independent measurements of "
                     f"the SAME tissue do not reproduce a factor's target set any better than two "
                     f"DIFFERENT tissues do -- the tissue-specificity claim as currently stated is not "
                     f"supported; the 'no other tissue' number is largely reproducibility noise.")
    lines.append("")

    with open(f"{OUT}/splithalf_reproducibility_summary.md", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {OUT}/splithalf_reproducibility_summary.md")


if __name__ == "__main__":
    sys.exit(main())
