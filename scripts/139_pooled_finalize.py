#!/usr/bin/env python3
import os
"""Between-tissue panel -- finalize POOLED VIPER activity matrix into long
format, with verification gates (SLURM CPU, LOCAL FILES ONLY, NO NETWORK).

Reads the single pooled VIPER run (results/subregion_rerun/POOLED/
activity_matrix.tsv -- one factor x 500-sample matrix on a common scale) and
reshapes it into the same 4-column long format as
results/trans_biology/activity_matrix_long.tsv, but sourced from the pooled
(cross-tissue-comparable) run instead of five independent per-tissue runs.

Per tissue, factors are restricted to that tissue's already-established
scorable set (results/trans_biology/regulon_table.tsv), matching the scope of
the within-tissue file so the two are comparable factor-for-factor.

Gates (exit nonzero, do NOT write output, if any fails):
  - every tissue's regulon_table factor set is present in the pooled matrix
  - between-tissue variance is non-zero (pooling actually took effect)

Writes (only if gates pass):
  results/trans_biology/activity_matrix_pooled_long.tsv
"""
import sys

import pandas as pd

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
POOLED_MATRIX = f"{RES}/subregion_rerun/POOLED/activity_matrix.tsv"
GRPTSV = f"{ROOT}/data/external/subregion_rerun/sample_groups.tsv"
REGULON_TABLE = f"{RES}/trans_biology/regulon_table.tsv"
OUT = f"{RES}/trans_biology/activity_matrix_pooled_long.tsv"

TISSUES = ["CORTEX", "BLOOD", "MUSCLE", "TESTIS", "LIVER"]


def main():
    wide = pd.read_csv(POOLED_MATRIX, sep="\t")
    wide = wide.set_index("factor")
    print(f"Pooled activity matrix: {wide.shape[0]} factors x {wide.shape[1]} samples")

    groups = pd.read_csv(GRPTSV, sep="\t")[["sample_id", "group"]]
    tissue_of = dict(zip(groups["sample_id"], groups["group"]))

    reg = pd.read_csv(REGULON_TABLE, sep="\t")
    reg_factors_by_tissue = {
        t: set(reg.loc[reg["tissue"] == t, "factor"].unique()) for t in TISSUES
    }

    ok = True
    frames = []
    variance_report = {}

    for t in TISSUES:
        samples_t = [s for s, g in tissue_of.items() if g == t]
        if len(samples_t) != 100:
            print(f"FAIL: {t} has {len(samples_t)} samples in {GRPTSV}, expected 100")
            ok = False
            continue

        missing_samples = [s for s in samples_t if s not in wide.columns]
        if missing_samples:
            print(f"FAIL: {t} missing {len(missing_samples)} sample columns in pooled matrix, "
                  f"e.g. {missing_samples[:3]}")
            ok = False
            continue

        want_factors = reg_factors_by_tissue[t]
        have_factors = want_factors & set(wide.index)
        missing_factors = want_factors - have_factors
        print(f"{t}: regulon_table factors={len(want_factors)}, present in pooled matrix="
              f"{len(have_factors)}, missing={len(missing_factors)}")
        if missing_factors:
            print(f"  missing factors for {t}: {sorted(missing_factors)}")
            ok = False
            continue

        sub = wide.loc[sorted(have_factors), samples_t]
        variance_report[t] = sub.mean(axis=1)

        long = sub.reset_index().melt(id_vars="factor", var_name="sample_id", value_name="activity")
        long["tissue"] = t
        frames.append(long[["sample_id", "tissue", "factor", "activity"]])

    if not ok:
        print("STOPPING: factor/sample gate failed, not writing output.")
        sys.exit(1)

    common_factors = set.intersection(*[set(v.index) for v in variance_report.values()])
    sample_check = sorted(common_factors)[:5] if common_factors else []
    print(f"\nBetween-tissue variance check ({len(sample_check)} sample factors common to all 5 tissues):")
    any_nonzero = False
    for f in sample_check:
        per_tissue_mean = {t: round(float(variance_report[t].get(f, float('nan'))), 4) for t in TISSUES}
        spread = max(per_tissue_mean.values()) - min(per_tissue_mean.values())
        if spread > 1e-6:
            any_nonzero = True
        print(f"  {f}: {per_tissue_mean}  (range={spread:.4f})")

    if not sample_check:
        print("No factor is common to all 5 tissues' regulon_table sets -- "
              "checking variance over factors shared by at least 2 tissues instead.")
        counts = {}
        for t, v in variance_report.items():
            for f in v.index:
                counts.setdefault(f, []).append(t)
        shared = {f: ts for f, ts in counts.items() if len(ts) >= 2}
        for f in list(shared)[:5]:
            per_tissue_mean = {t: round(float(variance_report[t][f]), 4) for t in shared[f]}
            spread = max(per_tissue_mean.values()) - min(per_tissue_mean.values())
            if spread > 1e-6:
                any_nonzero = True
            print(f"  {f} (tissues={shared[f]}): {per_tissue_mean}  (range={spread:.4f})")

    if not any_nonzero:
        print("STOPPING: between-tissue variance is ~0 -- pooling did not take effect.")
        sys.exit(1)

    out = pd.concat(frames, ignore_index=True)
    print(f"\nTOTAL rows: {len(out)}")
    for t in TISSUES:
        n_s = out.loc[out.tissue == t, "sample_id"].nunique()
        n_f = out.loc[out.tissue == t, "factor"].nunique()
        print(f"  {t}: samples={n_s} factors={n_f} rows={(out.tissue == t).sum()}")

    out.to_csv(OUT, sep="\t", index=False)
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
