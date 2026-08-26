#!/usr/bin/env python3
"""IR benchmark PARTS 4-6: score irshape (coverage-only, BAM-derived and
recount3-derived) against IRFinder-S (BAM mode), both vs SG-NEx long-read
truth. Writes results/benchmark_irfinders_scores.tsv (machine-readable) and
feeds 115_write_benchmark_report.py (Part 7 narrative).

Long-read truth convention -- REUSES the project's established rule exactly
(scripts/34_shape_longread_profiles.py): MIN_INFORMATIVE=15, DOMINANCE_FRAC=0.7
over total_informative = n_spanning + n_internal_end + n_spliced; per-line
class in {RETENTION, IPA, SPLICED_DOM, MIXED, NO_LR_EVIDENCE}. Continuous PIR
(for Spearman) = n_spanning / (n_spanning + n_spliced), the project's Phase-1a
metric (scripts/03_longread_pir.py), undefined (NaN) when that denominator is 0.

High-confidence filter (CLAUDE.md, mandatory everywhere): "informative reads
>= 20 AND flanking-exon coverage >= 10" -- operationalized per tool since the
two tools expose different raw columns:
  IRFinder-S: informative_reads = intron_depth + max(splice_left,splice_right)
              (Ai+Ae, same quantities IRratio itself is built from);
              flank = mean(exon_to_intron_left, exon_to_intron_right).
  irshape:    engine-native `not warn_LowCover and not warn_LowSplicing`
              (SCHEMA.md documents warn_LowCover as already encoding this
              exact CLAUDE.md gate internally; irshape does not persist a
              standalone flank-coverage column to recompute it externally).

Binary retention-call population (Part 5 precision/recall, Part 6 IPA
failure mode): common_ids = high-conf in IRFinder-S AND high-conf in irshape
AND long-read class in {RETENTION, IPA, SPLICED_DOM} with total_informative
>= 15 -- ONE shared intron set per line, scored identically for both tools.
Positive = RETENTION, negative = {IPA, SPLICED_DOM} (MIXED/NO_LR_EVIDENCE
excluded as ambiguous/uninformative, matching scripts/42_rescue_subreadlen.py's
established RETENTION/IPA/SPLICED_DOM panel convention).

Call thresholds: tuned ONCE on A549 (max-F1 grid sweep over the RETENTION-vs-
{IPA,SPLICED_DOM} task), then FROZEN and applied unchanged to HEYA8/Hct116 --
those two lines are untuned robustness checks, never re-tuned.
"""
import gzip
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
LINES = ["A549", "HEYA8", "Hct116"]

MIN_INFORMATIVE = 15
DOMINANCE_FRAC = 0.7
INFORM_MIN = 20   # CLAUDE.md high-conf gate (short-read side)
FLANK_MIN = 10


def classify_longread(row):
    ns, nie, nsp = row["n_spanning"], row["n_internal_end"], row["n_spliced"]
    tot = ns + nie + nsp
    if tot < MIN_INFORMATIVE:
        return "NO_LR_EVIDENCE", tot
    if ns / tot >= DOMINANCE_FRAC:
        return "RETENTION", tot
    if nie / tot >= DOMINANCE_FRAC:
        return "IPA", tot
    if nsp / tot >= DOMINANCE_FRAC:
        return "SPLICED_DOM", tot
    return "MIXED", tot


def load_longread(line):
    path = f"{RES}/shape_longread_labels_{line}.tsv"
    df = pd.read_csv(path, sep="\t", dtype={"n_spanning": int, "n_internal_end": int,
                                             "n_spliced": int, "n_other": int})
    cls, tot = [], []
    for _, r in df.iterrows():
        c, t = classify_longread(r)
        cls.append(c)
        tot.append(t)
    df["lr_cls"] = cls
    df["total_informative"] = tot
    denom = df["n_spanning"] + df["n_spliced"]
    df["PIR"] = np.where(denom > 0, df["n_spanning"] / denom, np.nan)
    return df.set_index("intron_id")


def load_irfinder(line):
    path = f"{RES}/irfinders_pooled_{line}.tsv"
    df = pd.read_csv(path, sep="\t")
    df["informative_reads"] = df["intron_depth"] + df[["splice_left", "splice_right"]].max(axis=1)
    df["flank"] = df[["exon_to_intron_left", "exon_to_intron_right"]].mean(axis=1)
    df["high_conf"] = (df["informative_reads"] >= INFORM_MIN) & (df["flank"] >= FLANK_MIN)
    return df.set_index("intron_id")


def load_irshape(path):
    df = pd.read_csv(path, sep="\t")
    df = df[df["mask_policy"] == "best_perf"].copy()
    df["high_conf"] = (~df["warn_LowCover"].astype(bool)) & (~df["warn_LowSplicing"].astype(bool))
    return df.set_index("intron_id")


def f1(prec, rec):
    if prec is None or rec is None or (prec + rec) == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def tune_threshold(scores, truth_positive):
    """scores, truth_positive: aligned arrays (bool). Returns (best_threshold, best_f1)."""
    mask = ~pd.isna(scores)
    scores = np.asarray(scores)[mask]
    truth_positive = np.asarray(truth_positive)[mask]
    if len(scores) == 0 or truth_positive.sum() == 0:
        return 0.5, 0.0
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.01, 1.00, 0.01):
        pred = scores >= t
        tp = (pred & truth_positive).sum()
        fp = (pred & ~truth_positive).sum()
        fn = (~pred & truth_positive).sum()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        score = f1(prec, rec)
        if score > best_f1:
            best_f1, best_t = score, t
    return round(float(best_t), 2), best_f1


def precision_recall(scores, truth_positive, threshold):
    mask = ~pd.isna(scores)
    scores = np.asarray(scores)[mask]
    truth_positive = np.asarray(truth_positive)[mask]
    n = len(scores)
    if n == 0:
        return dict(precision=np.nan, recall=np.nan, n=0)
    pred = scores >= threshold
    tp = int((pred & truth_positive).sum())
    fp = int((pred & ~truth_positive).sum())
    fn = int((~pred & truth_positive).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    rec = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    return dict(precision=prec, recall=rec, n=n, tp=tp, fp=fp, fn=fn)


def main():
    lr = {line: load_longread(line) for line in LINES}
    irf = {line: load_irfinder(line) for line in LINES}
    irs = {line: load_irshape(f"{RES}/irshape_bamcov_{line}.tsv") for line in LINES}

    common = {}
    for line in LINES:
        lr_ids = set(lr[line].index[lr[line]["lr_cls"].isin(["RETENTION", "IPA", "SPLICED_DOM"])])
        irf_ids = set(irf[line].index[irf[line]["high_conf"]])
        irs_ids = set(irs[line].index[irs[line]["high_conf"]])
        common[line] = sorted(lr_ids & irf_ids & irs_ids)
        print(f"{line}: lr_conf={len(lr_ids)} irf_hc={len(irf_ids)} irs_hc={len(irs_ids)} "
              f"common={len(common[line])}", flush=True)

    # ---- Part 5: Spearman rho vs long-read PIR ----
    rho_rows = []
    for line in LINES:
        ids = common[line]
        pir = lr[line].loc[ids, "PIR"]
        irf_ir = irf[line].loc[ids, "IRratio"]
        irs_ir = irs[line].loc[ids, "IRratio_classic"]
        for tool, vals in [("IRFinder-S", irf_ir), ("irshape", irs_ir)]:
            m = (~pir.isna()) & (~vals.isna())
            n = int(m.sum())
            if n >= 5:
                rho, pval = spearmanr(vals[m], pir[m])
            else:
                rho, pval = np.nan, np.nan
            rho_rows.append(dict(line=line, tool=tool, rho=rho, pval=pval, n_rho=n))
    rho_df = pd.DataFrame(rho_rows)

    # ---- threshold tuning on A549 only, frozen for all lines ----
    a_ids = common["A549"]
    a_truth_pos = (lr["A549"].loc[a_ids, "lr_cls"] == "RETENTION").values
    thr_irfinder, f1_irfinder = tune_threshold(irf["A549"].loc[a_ids, "IRratio"].values, a_truth_pos)
    thr_irshape_ratio, f1_irshape_ratio = tune_threshold(
        irs["A549"].loc[a_ids, "IRratio_classic"].values, a_truth_pos)
    conf_a = irs["A549"].loc[a_ids, "retention_confidence"] if "retention_confidence" in irs["A549"].columns else pd.Series(dtype=float)
    thr_irshape_conf, f1_irshape_conf = tune_threshold(conf_a.values, a_truth_pos) if len(conf_a) else (0.5, 0.0)
    print(f"frozen thresholds (A549-tuned): IRFinder-S IRratio>={thr_irfinder} (F1={f1_irfinder:.3f}), "
          f"irshape IRratio_classic>={thr_irshape_ratio} (F1={f1_irshape_ratio:.3f}), "
          f"irshape retention_confidence>={thr_irshape_conf} (F1={f1_irshape_conf:.3f})", flush=True)

    # ---- Part 5: precision/recall with frozen thresholds ----
    pr_rows = []
    for line in LINES:
        ids = common[line]
        truth_pos = (lr[line].loc[ids, "lr_cls"] == "RETENTION").values
        r_irf = precision_recall(irf[line].loc[ids, "IRratio"].values, truth_pos, thr_irfinder)
        r_irs = precision_recall(irs[line].loc[ids, "IRratio_classic"].values, truth_pos, thr_irshape_ratio)
        pr_rows.append(dict(line=line, tool="IRFinder-S", threshold=thr_irfinder, **r_irf))
        pr_rows.append(dict(line=line, tool="irshape", threshold=thr_irshape_ratio, **r_irs))
    pr_df = pd.DataFrame(pr_rows)

    scores_df = rho_df.merge(pr_df, on=["line", "tool"], how="outer")
    scores_df.to_csv(f"{RES}/benchmark_irfinders_scores.tsv", sep="\t", index=False)
    print(scores_df.to_string(index=False), flush=True)

    # ---- Part 4: recount3-vs-BAM-derived coverage equivalence (A549 only) ----
    r3 = load_irshape(f"{RES}/irshape_recount3_A549.tsv")
    bc = load_irshape(f"{RES}/irshape_bamcov_A549.tsv")
    shared_ids = sorted(set(r3.index) & set(bc.index))
    x_all = r3.loc[shared_ids, "IRratio_classic"]
    y_all = bc.loc[shared_ids, "IRratio_classic"]
    m_all = (~x_all.isna()) & (~y_all.isna())
    rho_all, _ = spearmanr(x_all[m_all], y_all[m_all])
    pr_all, _ = pearsonr(x_all[m_all], y_all[m_all])

    hc_ids = [i for i in shared_ids if r3.loc[i, "high_conf"] and bc.loc[i, "high_conf"]]
    x_hc = r3.loc[hc_ids, "IRratio_classic"]
    y_hc = bc.loc[hc_ids, "IRratio_classic"]
    m_hc = (~x_hc.isna()) & (~y_hc.isna())
    rho_hc, _ = spearmanr(x_hc[m_hc], y_hc[m_hc]) if m_hc.sum() >= 5 else (np.nan, np.nan)
    pr_hc, _ = pearsonr(x_hc[m_hc], y_hc[m_hc]) if m_hc.sum() >= 5 else (np.nan, np.nan)

    part4 = dict(n_shared=len(shared_ids), n_matched_all=int(m_all.sum()),
                 spearman_all=float(rho_all), pearson_all=float(pr_all),
                 n_high_conf=len(hc_ids), n_matched_hc=int(m_hc.sum()),
                 spearman_hc=float(rho_hc), pearson_hc=float(pr_hc))
    print("Part 4 (recount3 vs BAM-derived coverage, A549):", part4, flush=True)

    # ---- Part 6: IPA failure mode ----
    ipa_rows = []
    for line in LINES:
        ipa_ids = [i for i in common[line] if lr[line].loc[i, "lr_cls"] == "IPA"]
        n_ipa = len(ipa_ids)
        irf_scores = irf[line].loc[ipa_ids, "IRratio"]
        irs_ratio_scores = irs[line].loc[ipa_ids, "IRratio_classic"]
        irs_conf_scores = (irs[line].loc[ipa_ids, "retention_confidence"]
                            if "retention_confidence" in irs[line].columns else pd.Series(dtype=float))

        n_irf_mislabel = int((irf_scores.dropna() >= thr_irfinder).sum())
        n_irs_ratio_mislabel = int((irs_ratio_scores.dropna() >= thr_irshape_ratio).sum())
        n_conf_considered = int(irs_conf_scores.notna().sum())
        n_irs_conf_mislabel = int((irs_conf_scores.dropna() >= thr_irshape_conf).sum())

        ipa_rows.append(dict(
            line=line, n_ipa_truth=n_ipa,
            n_scored_irfinder=int(irf_scores.notna().sum()), n_mislabel_irfinder=n_irf_mislabel,
            n_scored_irshape_ratio=int(irs_ratio_scores.notna().sum()), n_mislabel_irshape_ratio=n_irs_ratio_mislabel,
            n_scored_irshape_confidence=n_conf_considered, n_mislabel_irshape_confidence=n_irs_conf_mislabel,
        ))
    ipa_df = pd.DataFrame(ipa_rows)
    ipa_df.to_csv(f"{RES}/benchmark_irfinders_ipa_failure_mode.tsv", sep="\t", index=False)
    print(ipa_df.to_string(index=False), flush=True)

    manifest = dict(
        thr_irfinder=thr_irfinder, f1_irfinder_A549=f1_irfinder,
        thr_irshape_ratio=thr_irshape_ratio, f1_irshape_ratio_A549=f1_irshape_ratio,
        thr_irshape_conf=thr_irshape_conf, f1_irshape_conf_A549=f1_irshape_conf,
        n_common_by_line={line: len(common[line]) for line in LINES},
        part4=part4,
    )
    with open(f"{RES}/benchmark_irfinders_manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"wrote manifest -> {RES}/benchmark_irfinders_manifest.json", flush=True)


if __name__ == "__main__":
    main()
