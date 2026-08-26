#!/usr/bin/env python3
"""Factor-IR attribution -- PART 3: target-specificity check (SLURM CPU,
LOCAL FILES ONLY, NO NETWORK).

For PCBP1, TIA1, U2AF2, PTBP1 (K562 eCLIP peaks available locally,
ir-longread-project/data/encode_eclip/K562/), within each tissue: does the
factor's activity-vs-IR correlation (script 92's per-intron r) run stronger
for that factor's OWN eCLIP-bound introns than for matched non-target
introns (nearest-neighbor matched on length, GC, intron_abundance_Ai
[expression proxy], and within-tissue baseline IR)? Mann-Whitney U test on
|r|, target vs matched-control, per factor per tissue. This calibrates how
much of the genome-wide ranked list (Part 2/4) to trust.

eCLIP peaks are K562-derived (a cell line), applied here to GTEx tissue
introns by genomic coordinate only -- whether the same binding occurs in
these tissues is unknown; this is a stated limitation, not assumed away.

Writes: results/factor_ir/eclip_specificity.tsv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.neighbors import NearestNeighbors

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results/factor_ir"
ECLIP_DIR = os.environ.get("IR_LONGREAD_ROOT", ".") + "/data/encode_eclip/K562"
TISSUES = ["BRAIN", "BLOOD", "MUSCLE", "TESTIS", "LIVER"]
FLANK_BP = 50

ECLIP_FILES = {
    "PCBP1": f"{ECLIP_DIR}/PCBP1_ENCFF900IOH.bed",
    "TIA1": f"{ECLIP_DIR}/TIA1_ENCFF918KMT.bed",
    "U2AF2": f"{ECLIP_DIR}/U2AF2_ENCFF290DFO.bed",
    "PTBP1": f"{ECLIP_DIR}/PTBP1_ENCFF907HNN.bed",
}


def load_peaks(path):
    peaks = {}
    with open(path) as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            chrom, start, end = f[0], int(f[1]), int(f[2])
            peaks.setdefault(chrom, []).append((start, end))
    for c in peaks:
        peaks[c].sort()
    return peaks


def overlaps(peaks_chrom, start, end):
    if not peaks_chrom:
        return False
    s, e = start - FLANK_BP, end + FLANK_BP
    for ps, pe in peaks_chrom:
        if ps > e:
            break
        if pe >= s:
            return True
    return False


def intron_coords():
    import gzip
    path = f"{ROOT}/tools/irshape/irshape-ref-GRCh38-gencodeV44/intron_universe/intron_universe.tsv.gz"
    out = {}
    with gzip.open(path, "rt") as fh:
        ci = {n: i for i, n in enumerate(fh.readline().rstrip("\n").split("\t"))}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            out[f[ci["intron_id"]]] = (f[ci["chrom"]], int(f[ci["start"]]), int(f[ci["end"]]))
    return out


def main():
    named_df = pd.read_csv(f"{RES}/named_factor_intron_correlations.tsv", sep="\t")
    coords = intron_coords()

    rows = []
    for tissue in TISSUES:
        master = pd.read_parquet(f"{RES}/{tissue}/master_table.parquet")
        base = master.groupby("intron_id").agg(
            length=("length", "first"), gc_content=("gc_content", "first"),
            Ai=("intron_abundance_Ai", "mean"), baseline_IR=("IRratio_corrected", "mean")
        )
        base["log_Ai"] = np.log1p(base["Ai"])

        for factor, bed_path in ECLIP_FILES.items():
            sub = named_df[(named_df["factor"] == factor) & (named_df["tissue"] == tissue)]
            if len(sub) < 20:
                continue
            peaks = load_peaks(bed_path)
            sub = sub.set_index("intron_id").join(base, how="inner")
            sub = sub.dropna(subset=["length", "gc_content", "log_Ai", "baseline_IR"])

            is_target = []
            for iid in sub.index:
                chrom, start, end = coords[iid]
                is_target.append(overlaps(peaks.get(chrom, []), start, end))
            sub["is_target"] = is_target

            targets = sub[sub["is_target"]]
            candidates = sub[~sub["is_target"]]
            if len(targets) < 10 or len(candidates) < 50:
                print(f"[{tissue}/{factor}] too few targets ({len(targets)}) or candidates "
                      f"({len(candidates)}), skipping", flush=True)
                continue

            feat_cols = ["length", "gc_content", "log_Ai", "baseline_IR"]
            mu = candidates[feat_cols].mean()
            sd = candidates[feat_cols].std().replace(0, 1)
            cand_z = (candidates[feat_cols] - mu) / sd
            targ_z = (targets[feat_cols] - mu) / sd
            nn = NearestNeighbors(n_neighbors=1).fit(cand_z.values)
            _, idx = nn.kneighbors(targ_z.values)
            matched = candidates.iloc[idx.flatten()]

            target_absr = targets["r"].abs().values
            matched_absr = matched["r"].abs().values
            stat, p = mannwhitneyu(target_absr, matched_absr, alternative="greater")

            rows.append({
                "factor": factor, "tissue": tissue, "n_targets": len(targets),
                "n_matched_controls": len(matched), "median_absr_target": np.median(target_absr),
                "median_absr_matched": np.median(matched_absr),
                "mean_absr_target": target_absr.mean(), "mean_absr_matched": matched_absr.mean(),
                "mannwhitney_p_target_greater": p,
            })
            print(f"[{tissue}/{factor}] n_target={len(targets)} median|r|_target={np.median(target_absr):.3f} "
                  f"median|r|_matched={np.median(matched_absr):.3f} p={p:.2e}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(f"{RES}/eclip_specificity.tsv", sep="\t", index=False)
    print(f"\nWrote {RES}/eclip_specificity.tsv ({len(out)} rows)")


if __name__ == "__main__":
    sys.exit(main())
