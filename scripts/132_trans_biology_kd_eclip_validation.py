#!/usr/bin/env python3
"""Trans-regulon biology -- ANALYSIS 2: orthogonal validation of
correlation-defined targets (SLURM CPU, LOCAL FILES ONLY, NO NETWORK).
Light compute: set joins + Fisher exact tests on existing tables.

2a. Knockdown (K562): for the 5 KD factors (SRSF1, PCBP1, TIA1, U2AF2,
    UPF1), per tissue, is that factor's correlation-defined target set
    (results/trans_biology/regulon_table.tsv, top-200 |r| introns)
    enriched for introns that were actually KD-responsive in K562
    (results/stage0_probe/delta_<factor>.tsv; KD-responsive := top 5%
    |residual|, matching the definition used in
    results/stage0_perturbation_probe.md)? Fisher exact, restricted to the
    background = (tissue's measurable introns) INTERSECT (delta table's
    high-confidence intron set, i.e. introns qualifying in both kd and ctrl
    arms). Note: intron_id is the same genome-annotation catalog (gencode
    v44 intron_universe) across GTEx (subregion_rerun) and the K562 engine
    runs (stage0_probe), so intron_id sets intersect directly -- no
    coordinate lift-over needed.

2b. eCLIP (K562/HepG2): for factors with a local eCLIP peak set AND a
    computed regulon (SRSF1, PCBP1, TIA1, U2AF2, PTBP1, FUS, HNRNPC), per
    tissue, is the correlation-defined target set enriched for introns
    overlapping that factor's own eCLIP peaks (+/-50bp) vs the tissue's
    measurable background? Fisher exact. eCLIP is K562/HepG2-derived;
    applied to GTEx tissue introns by genomic coordinate only -- a null
    result may reflect cross-cell-type transfer failure, not a
    target-definition failure (stated, not assumed away).

Writes:
  results/trans_biology/validation_kd.tsv     (factor, tissue, OR, p, ...)
  results/trans_biology/validation_eclip.tsv  (factor, tissue, OR, p, ...)
"""
import bisect
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
OUT = f"{RES}/trans_biology"
STAGE0 = f"{RES}/stage0_probe"
ECLIP_DIR = os.environ.get("IR_LONGREAD_ROOT", ".") + "/data/encode_eclip/K562"
TISSUES = ["CORTEX", "BLOOD", "MUSCLE", "TESTIS", "LIVER"]
MOVING_PCTILE = 0.05
FLANK_BP = 50

KD_FACTORS = {
    "SRSF1": "delta_SRSF1.tsv", "PCBP1": "delta_PCBP1.tsv", "TIA1": "delta_TIA1.tsv",
    "U2AF2": "delta_U2AF2.tsv", "UPF1": "delta_UPF1.tsv",
}
ECLIP_FACTORS = {
    "SRSF1": f"{ECLIP_DIR}/SRSF1_ENCFF223KVR.bed", "PCBP1": f"{ECLIP_DIR}/PCBP1_ENCFF900IOH.bed",
    "TIA1": f"{ECLIP_DIR}/TIA1_ENCFF918KMT.bed", "U2AF2": f"{ECLIP_DIR}/U2AF2_ENCFF290DFO.bed",
    "PTBP1": f"{ECLIP_DIR}/PTBP1_ENCFF907HNN.bed", "FUS": f"{ECLIP_DIR}/FUS_ENCFF861KMV.bed",
    "HNRNPC": f"{ECLIP_DIR}/HNRNPC_ENCFF167CDB.bed",
}


def load_bed(path):
    peaks = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 2],
                         names=["chrom", "start", "end"])
    by_chrom = {}
    for chrom, sub in peaks.groupby("chrom"):
        s = sub["start"].to_numpy()
        e = sub["end"].to_numpy()
        order = np.argsort(s)
        by_chrom[chrom] = (s[order], e[order])
    return by_chrom


def overlaps_any(by_chrom, chrom, start, end):
    if chrom not in by_chrom:
        return False
    starts, ends = by_chrom[chrom]
    i = bisect.bisect_right(starts, end)
    j = i - 1
    guard = 0
    while j >= 0 and ends[j] >= start - 500:
        if starts[j] <= end and ends[j] >= start:
            return True
        j -= 1
        guard += 1
        if guard > 2000:
            break
    return False


def fisher_2x2(background, target, responsive):
    bg = background
    t = target & bg
    r = responsive & bg
    a = len(t & r)
    b = len(t) - a
    c = len(r) - a
    d = len(bg) - a - b - c
    if a + b == 0 or c + d == 0 or a + c == 0:
        return dict(a=a, b=b, c=c, d=d, n_bg=len(bg), n_target=len(t), n_responsive=len(r),
                    odds_ratio=float("nan"), pval=float("nan"))
    odds, p = fisher_exact([[a, b], [c, d]])
    return dict(a=a, b=b, c=c, d=d, n_bg=len(bg), n_target=len(t), n_responsive=len(r),
                odds_ratio=odds, pval=p)


def main():
    regulon = pd.read_csv(f"{OUT}/regulon_table.tsv", sep="\t")
    measurable = {t: set(pd.read_csv(f"{OUT}/measurable_introns_{t}.tsv", sep="\t")["intron_id"])
                  for t in TISSUES}

    # ---- 2a: knockdown validation ----
    kd_rows = []
    for factor, fname in KD_FACTORS.items():
        delta = pd.read_csv(f"{STAGE0}/{fname}", sep="\t")
        abs_res = delta["residual"].abs()
        n_moving = max(20, int(len(delta) * MOVING_PCTILE))
        responsive = set(delta.set_index("intron_id")["residual"].abs()
                          .sort_values(ascending=False).index[:n_moving])
        delta_universe = set(delta["intron_id"])

        for tissue in TISSUES:
            sub = regulon[(regulon["factor"] == factor) & (regulon["tissue"] == tissue)]
            if len(sub) == 0:
                print(f"[KD] {factor}/{tissue}: no regulon rows, skipped", flush=True)
                continue
            target = set(sub["intron_id"])
            background = measurable[tissue] & delta_universe
            res = fisher_2x2(background, target, responsive)
            res.update(factor=factor, tissue=tissue, n_kd_delta_universe=len(delta_universe),
                       n_kd_responsive_total=len(responsive))
            kd_rows.append(res)
            print(f"[KD] {factor}/{tissue}: OR={res['odds_ratio']:.3f} p={res['pval']:.3g} "
                  f"(n_bg={res['n_bg']}, n_target={res['n_target']}, n_responsive={res['n_responsive']})",
                  flush=True)

    kd_df = pd.DataFrame(kd_rows)
    cols = ["factor", "tissue", "odds_ratio", "pval", "n_bg", "n_target", "n_responsive",
            "a", "b", "c", "d", "n_kd_delta_universe", "n_kd_responsive_total"]
    kd_df = kd_df[cols] if len(kd_df) else kd_df
    kd_df.to_csv(f"{OUT}/validation_kd.tsv", sep="\t", index=False)
    print(f"\nwrote {OUT}/validation_kd.tsv ({len(kd_df)} rows)")

    # ---- 2b: eCLIP validation ----
    eclip_rows = []
    # precompute intron coordinates once
    coords = pd.read_csv(f"{RES}/intron_universe.tsv", sep="\t",
                          usecols=["intron_id", "chrom", "start", "end"]).set_index("intron_id")
    all_measurable = set().union(*measurable.values())

    for factor, bed_path in ECLIP_FACTORS.items():
        if not regulon[regulon["factor"] == factor].shape[0]:
            print(f"[eCLIP] {factor}: no regulon rows anywhere, skipped", flush=True)
            continue
        by_chrom = load_bed(bed_path)
        n_peaks = sum(len(v[0]) for v in by_chrom.values())

        relevant = coords.reindex(list(all_measurable)).dropna()
        is_bound = {}
        for iid, row in relevant.iterrows():
            is_bound[iid] = overlaps_any(by_chrom, row["chrom"],
                                          int(row["start"]) - FLANK_BP, int(row["end"]) + FLANK_BP)
        bound_set = {iid for iid, v in is_bound.items() if v}

        for tissue in TISSUES:
            sub = regulon[(regulon["factor"] == factor) & (regulon["tissue"] == tissue)]
            if len(sub) == 0:
                continue
            target = set(sub["intron_id"])
            background = measurable[tissue]
            res = fisher_2x2(background, target, bound_set)
            res.update(factor=factor, tissue=tissue, n_eclip_peaks=n_peaks,
                       n_eclip_bound_in_bg=len(bound_set & background))
            eclip_rows.append(res)
            print(f"[eCLIP] {factor}/{tissue}: OR={res['odds_ratio']:.3f} p={res['pval']:.3g} "
                  f"(n_bg={res['n_bg']}, n_target={res['n_target']}, n_eclip_bound={res['n_responsive']})",
                  flush=True)

    eclip_df = pd.DataFrame(eclip_rows)
    cols = ["factor", "tissue", "odds_ratio", "pval", "n_bg", "n_target", "n_responsive",
            "a", "b", "c", "d", "n_eclip_peaks", "n_eclip_bound_in_bg"]
    eclip_df = eclip_df[cols] if len(eclip_df) else eclip_df
    eclip_df.to_csv(f"{OUT}/validation_eclip.tsv", sep="\t", index=False)
    print(f"wrote {OUT}/validation_eclip.tsv ({len(eclip_df)} rows)")


if __name__ == "__main__":
    sys.exit(main())
