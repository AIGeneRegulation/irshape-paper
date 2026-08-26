#!/usr/bin/env python3
"""Stage 0 perturbation probe, step 2 (SLURM CPU, LOCAL FILES ONLY, NO
NETWORK) -- per-factor genome-wide delta-IR (KD vs matched ENCODE control),
global-vs-specific decomposition, and eCLIP attribution enrichment.

Reads the 7 irshape (full-tier, best_perf) engine outputs from
results/stage0_probe/{arm}.tsv (produced by slurm/80_stage0_engine_run.sh,
one pooled-2-replicate run per arm). Applies the CLAUDE.md-mandatory
high-confidence depth filter (informative reads = intron_abundance_Ai +
max(splice_left,splice_right) >= 20, AND flanking-exon coverage >= 10 --
the latter is not a persisted engine column, but warn_LowCover==False is a
sufficient proxy: warn_LowCover is True if flank<10 OR (Ai<5 AND Ae<5), so
warn_LowCover==False guarantees flank>=10, see SCHEMA.md CLASSIC block) to
BOTH the kd and ctrl arm of a comparison before including an intron.

PART 1: delta = IRratio_corrected(kd) - IRratio_corrected(ctrl), best_perf
rows only, genome-wide, per factor. Distribution summary.

PART 2: global-vs-specific decomposition. global_offset = mean(delta) over
all qualifying introns for that factor (proliferation/global-shift
component). residual = delta - global_offset. Sum-of-squares split:
sum(delta^2) = n*global_offset^2 + sum(residual^2) (residual sums to zero by
construction), so fraction_global = n*global_offset^2 / sum(delta^2) and
fraction_specific = 1 - fraction_global. NOTE: with only pooled-replicate
(n=1 measurement per intron, no per-replicate error term) this is a
descriptive sum-of-squares split, not a noise-corrected variance-explained
estimate -- Part 3's eCLIP enrichment is the real specificity test.

PART 3: eCLIP attribution. For factors with a local K562 eCLIP peak set
(SRSF1, PCBP1, TIA1, U2AF2 -- ir-longread-project/data/encode_eclip/K562/),
test whether "moving" introns (top 5% by |residual|, i.e. the intron-
specific component after removing the global offset) are enriched for that
factor's own eCLIP peaks (overlap intron +/-50bp) vs "non-moving" introns
(bottom 50% by |residual|), via Fisher's exact test.

Writes:
  results/stage0_probe/delta_<factor>.tsv (per-factor delta table)
  results/stage0_perturbation_probe.md    (the report)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import fisher_exact  # noqa: E402

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
OUT = f"{RES}/stage0_probe"
ECLIP_DIR = os.environ.get("IR_LONGREAD_ROOT", ".") + "/data/encode_eclip/K562"
os.makedirs(OUT, exist_ok=True)

INFORM_MIN = 20
FLANK_MIN_PROXY_COL = "warn_LowCover"  # False => flank>=10 guaranteed (see docstring)

FACTORS = {
    "SRSF1": ("srsf1_kd", "ctrl_splicing"),
    "PCBP1": ("pcbp1_kd", "ctrl_splicing"),
    "TIA1": ("tia1_kd", "ctrl_splicing"),
    "U2AF2": ("u2af2_kd", "ctrl_splicing"),
    "UPF1": ("upf1_kd", "ctrl_upf1"),
}
ECLIP_FACTORS = {
    "SRSF1": f"{ECLIP_DIR}/SRSF1_ENCFF223KVR.bed",
    "PCBP1": f"{ECLIP_DIR}/PCBP1_ENCFF900IOH.bed",
    "TIA1": f"{ECLIP_DIR}/TIA1_ENCFF918KMT.bed",
    "U2AF2": f"{ECLIP_DIR}/U2AF2_ENCFF290DFO.bed",
}
FLANK_BP = 50   # eCLIP overlap window: intron interval extended +/-50bp (covers splice-site proximal binding)
MOVING_PCTILE = 0.05
NONMOVING_PCTILE = 0.50


def load_arm(arm):
    df = pd.read_csv(f"{RES}/stage0_probe/{arm}.tsv", sep="\t", low_memory=False)
    df = df[df["mask_policy"] == "best_perf"].copy()
    ae = df[["splice_left", "splice_right"]].max(axis=1)
    inform = df["intron_abundance_Ai"].fillna(0) + ae.fillna(0)
    df["_hiconf"] = (inform >= INFORM_MIN) & (df[FLANK_MIN_PROXY_COL] == False)  # noqa: E712
    return df.set_index("intron_id")


print("loading 7 engine arms...", flush=True)
arms = {}
for arm in ["srsf1_kd", "pcbp1_kd", "tia1_kd", "u2af2_kd", "ctrl_splicing", "upf1_kd", "ctrl_upf1"]:
    arms[arm] = load_arm(arm)
    print(f"  {arm}: {len(arms[arm])} rows, {arms[arm]['_hiconf'].sum()} high-conf", flush=True)


def load_eclip(path):
    peaks = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 2],
                         names=["chrom", "start", "end"])
    by_chrom = {}
    for chrom, sub in peaks.groupby("chrom"):
        starts = sub["start"].to_numpy()
        ends = sub["end"].to_numpy()
        order = np.argsort(starts)
        by_chrom[chrom] = (starts[order], ends[order])
    return by_chrom


def overlaps_any(by_chrom, chrom, start, end):
    if chrom not in by_chrom:
        return False
    starts, ends = by_chrom[chrom]
    import bisect
    i = bisect.bisect_right(starts, end)
    # scan backwards while candidate peaks could still end after `start`
    j = i - 1
    while j >= 0 and ends[j] >= start - 500:  # cheap early-out guard
        if starts[j] <= end and ends[j] >= start:
            return True
        j -= 1
        if i - j > 2000:  # pathological density guard, shouldn't trigger (peaks are sparse)
            break
    return False


report_lines = []
report_lines.append("# Stage 0 -- perturbation feasibility probe\n")
report_lines.append(
    "Kill-test: does knocking down a splicing factor shift IR in an "
    "intron-specific way (real trans-regulation) or just globally (a "
    "proliferation/transcription-rate confound)? irshape full-tier, "
    "best_perf, genome-wide. High-confidence filter (informative reads>=20 "
    "AND flank coverage>=10) applied in BOTH kd and ctrl arms.\n"
)

per_factor_summary = []
for factor, (kd_arm, ctrl_arm) in FACTORS.items():
    kd, ctrl = arms[kd_arm], arms[ctrl_arm]
    common = kd.index[kd["_hiconf"]].intersection(ctrl.index[ctrl["_hiconf"]])
    delta = kd.loc[common, "IRratio_corrected"] - ctrl.loc[common, "IRratio_corrected"]
    delta = delta.dropna()
    common = delta.index   # re-narrow to the post-dropna set before any further indexing
    n = len(delta)
    global_offset = float(delta.mean()) if n else float("nan")
    residual = delta - global_offset
    sum_sq_total = float((delta ** 2).sum())
    sum_sq_global = n * global_offset ** 2
    frac_global = (sum_sq_global / sum_sq_total) if sum_sq_total > 0 else float("nan")
    frac_specific = 1 - frac_global if sum_sq_total > 0 else float("nan")

    out_df = pd.DataFrame({
        "intron_id": common, "IR_ctrl": ctrl.loc[common, "IRratio_corrected"].values,
        "IR_kd": kd.loc[common, "IRratio_corrected"].values,
        "delta": delta.values, "residual": residual.values,
        "chrom": kd.loc[common, "chrom"].values, "start": kd.loc[common, "start"].values,
        "end": kd.loc[common, "end"].values,
    })
    out_df.to_csv(f"{OUT}/delta_{factor}.tsv", sep="\t", index=False)

    report_lines.append(f"\n## {factor} ({kd_arm} vs {ctrl_arm})\n")
    report_lines.append(f"- n high-confidence introns (both arms): {n}")
    if n == 0:
        report_lines.append("- NO qualifying introns -- skipped.\n")
        per_factor_summary.append((factor, n, float("nan"), float("nan"), float("nan"), None, None, None))
        continue
    report_lines.append(f"- delta IR: mean={delta.mean():+.4f}, median={delta.median():+.4f}, "
                         f"std={delta.std():.4f}, "
                         f"5th/95th pct=[{delta.quantile(.05):+.4f}, {delta.quantile(.95):+.4f}]")
    report_lines.append(f"- **global offset (mean delta)**: {global_offset:+.4f}")
    report_lines.append(f"- sum-of-squares split: fraction_global={frac_global:.3f}, "
                         f"fraction_specific(residual)={frac_specific:.3f}")

    # ---- Part 3: eCLIP attribution (factors with a local K562 peak set only) ----
    eclip_result = None
    n_peaks = None
    if factor in ECLIP_FACTORS:
        by_chrom = load_eclip(ECLIP_FACTORS[factor])
        n_peaks = sum(len(v[0]) for v in by_chrom.values())
        abs_res = residual.abs().sort_values(ascending=False)
        n_moving = max(20, int(len(abs_res) * MOVING_PCTILE))
        n_nonmoving_pool = int(len(abs_res) * NONMOVING_PCTILE)
        moving_ids = abs_res.index[:n_moving]
        nonmoving_ids = abs_res.index[-n_nonmoving_pool:]
        coords = out_df.set_index("intron_id")

        def hits(ids):
            h = 0
            for iid in ids:
                row = coords.loc[iid]
                if overlaps_any(by_chrom, row["chrom"], int(row["start"]) - FLANK_BP, int(row["end"]) + FLANK_BP):
                    h += 1
            return h

        mv_hits = hits(moving_ids)
        nm_hits = hits(nonmoving_ids)
        table = [[mv_hits, len(moving_ids) - mv_hits], [nm_hits, len(nonmoving_ids) - nm_hits]]
        odds, pval = fisher_exact(table)
        mv_rate = mv_hits / len(moving_ids)
        nm_rate = nm_hits / len(nonmoving_ids)
        eclip_result = (n_peaks, len(moving_ids), mv_hits, mv_rate, len(nonmoving_ids), nm_hits, nm_rate, odds, pval)
        report_lines.append(f"- eCLIP attribution ({n_peaks} {factor} K562 peaks, +/-{FLANK_BP}bp window):")
        report_lines.append(f"  - moving introns (top {MOVING_PCTILE*100:.0f}% |residual|, n={len(moving_ids)}): "
                             f"{mv_hits} overlap eCLIP ({mv_rate:.1%})")
        report_lines.append(f"  - non-moving introns (bottom {NONMOVING_PCTILE*100:.0f}% |residual|, "
                             f"n={len(nonmoving_ids)}): {nm_hits} overlap eCLIP ({nm_rate:.1%})")
        report_lines.append(f"  - odds ratio={odds:.2f}, Fisher exact p={pval:.3g}")
    else:
        report_lines.append("- eCLIP attribution: no local K562 eCLIP peak set for this factor "
                             "(expected for UPF1 -- an NMD helicase, not a direct sequence-specific "
                             "intron-binding splicing regulator; kept as the mechanistic contrast).")

    per_factor_summary.append((factor, n, global_offset, frac_global, frac_specific, eclip_result, n_peaks, None))

# ---- Part 4: verdict ----
report_lines.append("\n## Part 4 -- verdict\n")
specific_hits = []
for row in per_factor_summary:
    factor, n, global_offset, frac_global, frac_specific, eclip_result, *_ = row
    if eclip_result is not None:
        _, n_mv, mv_hits, mv_rate, n_nm, nm_hits, nm_rate, odds, pval = eclip_result
        if pval < 0.05 and odds > 1:
            specific_hits.append(factor)

if specific_hits:
    report_lines.append(
        f"**YES for {len(specific_hits)} factor(s): {', '.join(specific_hits)}** -- knockdown produces "
        f"intron-specific IR changes significantly enriched for that factor's own eCLIP targets, beyond "
        f"a global offset. The trans-regulation premise holds for at least these factors; Stage 1 "
        f"(scale IR across GTEx tissues) is worth the compute.\n"
    )
else:
    report_lines.append(
        "**NO factor reached significant eCLIP-target enrichment among its moving introns.** "
        "Either the global offset dominates (proliferation/transcription-rate confound) or the "
        "short-read IR proxy (rho~=0.44 vs long-read PIR) is too noisy at this sample size (n=2 vs "
        "n=2, pooled, no replicate error model) to resolve factor-specific structure. Recommend "
        "reporting honestly and reconsidering before spending on Stage 1 scale.\n"
    )

report_lines.append("\n### Per-factor summary table\n")
report_lines.append("| factor | n_introns | global_offset | frac_global | frac_specific | eCLIP odds ratio | eCLIP p |")
report_lines.append("|---|---|---|---|---|---|---|")
for row in per_factor_summary:
    factor, n, global_offset, frac_global, frac_specific, eclip_result, *_ = row
    if eclip_result is not None:
        odds, pval = eclip_result[7], eclip_result[8]
        odds_s, pval_s = f"{odds:.2f}", f"{pval:.3g}"
    else:
        odds_s, pval_s = "n/a", "n/a"
    report_lines.append(f"| {factor} | {n} | {global_offset:+.4f} | {frac_global:.3f} | "
                         f"{frac_specific:.3f} | {odds_s} | {pval_s} |")

with open(f"{RES}/stage0_perturbation_probe.md", "w") as o:
    o.write("\n".join(report_lines) + "\n")
print(f"wrote {RES}/stage0_perturbation_probe.md", flush=True)
print("\n".join(report_lines))
