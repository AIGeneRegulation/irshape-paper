#!/usr/bin/env python3
import os
"""Contig-naming fix sanity gate: before running the full 9-replicate
IRFinder-S + irshape chain, confirm on ONE A549 replicate (replicate1_run1,
manifest index 0) that both tools now report nonzero values on the
chr-renamed BAM. Exits 1 (blocking downstream SLURM deps via afterok) if
either tool is still all-zero.

Checks:
  - results/irfinders_out/SGNex_A549_Illumina_replicate1_run1/IRFinder-IR-nondir.txt
    column IntronDepth (max value across rows)
  - results/irshape_bamcov_A549.tsv
    columns intron_abundance_Ai and IRratio_classic (max value across rows)
"""
import sys

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
IRFS_PATH = f"{ROOT}/results/irfinders_out/SGNex_A549_Illumina_replicate1_run1/IRFinder-IR-nondir.txt"
IRSHAPE_PATH = f"{ROOT}/results/irshape_bamcov_A549.tsv"


def max_col(path, col_name):
    best = 0.0
    with open(path) as fh:
        header = fh.readline().rstrip("\n").split("\t")
        idx = header.index(col_name)
        for line in fh:
            f = line.rstrip("\n").split("\t")
            v = f[idx]
            if v == "":
                continue
            try:
                v = float(v)
            except ValueError:
                continue
            if v > best:
                best = v
    return best


def main():
    intron_depth_max = max_col(IRFS_PATH, "IntronDepth")
    ai_max = max_col(IRSHAPE_PATH, "intron_abundance_Ai")
    irratio_max = max_col(IRSHAPE_PATH, "IRratio_classic")

    print(f"IRFinder-S max IntronDepth (A549 replicate1_run1): {intron_depth_max}")
    print(f"irshape max intron_abundance_Ai (A549, bamcov):    {ai_max}")
    print(f"irshape max IRratio_classic (A549, bamcov):        {irratio_max}")

    if intron_depth_max <= 0 or ai_max <= 0 or irratio_max <= 0:
        print("GATE FAILED: still zero after contig-naming fix -- not running the rest.",
              file=sys.stderr)
        sys.exit(1)

    print("GATE PASSED: nonzero on both tools -- proceeding with full chain.")


if __name__ == "__main__":
    main()
