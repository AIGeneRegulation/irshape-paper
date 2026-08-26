#!/usr/bin/env python3
"""Combine the per-tissue outputs of 141_targets_permutation.py into the
final results/trans_biology/ deliverables and one combined report.
SLURM CPU (trivial, but kept off the login node per project policy since
it reads/concatenates the parquet-derived per-tissue outputs). NO NETWORK.
"""
import sys

import pandas as pd

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
OUT = f"{ROOT}/results/trans_biology"
TMP = f"{OUT}/tmp_permutation"
TISSUES = ["CORTEX", "BLOOD", "MUSCLE", "TESTIS", "LIVER"]


def main():
    reports = []
    for tissue in TISSUES:
        path = f"{TMP}/permutation_report_{tissue}.txt"
        try:
            with open(path) as fh:
                reports.append(fh.read())
        except FileNotFoundError:
            reports.append(f"=== {tissue} ===\n[MISSING] {path} not found -- "
                            f"job for this tissue did not complete / gate may have failed\n")

    targets = pd.concat(
        [pd.read_csv(f"{TMP}/targets_permutation_{t}.tsv", sep="\t") for t in TISSUES
         if _exists(f"{TMP}/targets_permutation_{t}.tsv")],
        ignore_index=True,
    )
    targets.to_csv(f"{OUT}/targets_permutation.tsv", sep="\t", index=False)

    summary = pd.concat(
        [pd.read_csv(f"{TMP}/targets_permutation_summary_{t}.tsv", sep="\t") for t in TISSUES
         if _exists(f"{TMP}/targets_permutation_summary_{t}.tsv")],
        ignore_index=True,
    )
    summary.to_csv(f"{OUT}/targets_permutation_summary.tsv", sep="\t", index=False)

    quantiles = pd.concat(
        [pd.read_csv(f"{TMP}/permutation_null_quantiles_{t}.tsv", sep="\t") for t in TISSUES
         if _exists(f"{TMP}/permutation_null_quantiles_{t}.tsv")],
        ignore_index=True,
    )
    quantiles.to_csv(f"{OUT}/permutation_null_quantiles.tsv", sep="\t", index=False)

    with open(f"{OUT}/permutation_report.txt", "w") as fh:
        fh.write("\n\n".join(reports))

    print(f"targets_permutation.tsv: {len(targets)} rows")
    print(f"targets_permutation_summary.tsv: {len(summary)} rows")
    print(f"permutation_null_quantiles.tsv: {len(quantiles)} rows")
    print("combined report written to results/trans_biology/permutation_report.txt")


def _exists(path):
    import os
    ok = os.path.exists(path)
    if not ok:
        print(f"[WARN] missing {path}, skipping in combine", flush=True)
    return ok


if __name__ == "__main__":
    sys.exit(main())
