#!/usr/bin/env python3
"""Ad hoc, read-only follow-up on Block 2's GATE check (Part 3) -- restricts
the flagged-vs-unflagged cliff contrast to introns with a CONFIDENT pooled
long-read label, instead of all long-tier cliffs (whose denominator is
dominated by introns long-read can't adjudicate at all).

"Confident" here (from already-computed columns in
results/shape_longread_labels_pooled.tsv, no recomputation):
  - IPA-confident:        pooled_cls == "IPA"
  - RETENTION-confident:  pooled_cls == "RETENTION"
  - confident non-IPA (other): pooled_cls not in (IPA,RETENTION) AND at least
    one per-line call (cls_A549/cls_HEYA8/cls_Hct116) == "SPLICED_DOM" --
    i.e. an intron the pooled_cls column collapsed into "OTHER" but that DOES
    have a confident single-line spliced call, as opposed to genuinely no
    long-read evidence anywhere.
"confident non-IPA" for this contrast = RETENTION-confident + confident-other
(retention/other-confident), per the question's own grouping.

No engine rerun, no new fetch -- reads only the two already-written files.
"""
import os
import sys

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"

pooled = {}
with open(f"{RES}/shape_longread_labels_pooled.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        iid = f[ci["intron_id"]]
        pooled_cls = f[ci["pooled_cls"]]
        per_line_spliced = any(f[ci[c]] == "SPLICED_DOM" for c in ("cls_A549", "cls_HEYA8", "cls_Hct116"))
        pooled[iid] = (pooled_cls, per_line_spliced)


def confident_group(iid):
    entry = pooled.get(iid)
    if entry is None:
        return None
    pooled_cls, per_line_spliced = entry
    if pooled_cls == "IPA":
        return "IPA"
    if pooled_cls == "RETENTION":
        return "CONFIDENT_NON_IPA"
    if per_line_spliced:
        return "CONFIDENT_NON_IPA"
    return None  # unadjudicated (MIXED/CONFLICT/OTHER-with-no-per-line-spliced-call)


CLIFF_THRESHOLD = 0.80
n_total_high_cliff = 0
n_confident = 0
counts = {"flagged": {"IPA": 0, "CONFIDENT_NON_IPA": 0}, "unflagged": {"IPA": 0, "CONFIDENT_NON_IPA": 0}}

with open(f"{RES}/engine_block2_longtier.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        if f[ci["mask_policy"]] != "best_perf":
            continue
        cliff_score = f[ci["cliff_score"]]
        if cliff_score in ("", "NA", "<NA>"):
            continue
        try:
            cliff_score = float(cliff_score)
        except ValueError:
            continue
        if cliff_score < CLIFF_THRESHOLD:
            continue
        n_total_high_cliff += 1
        iid = f[ci["intron_id"]]
        grp = confident_group(iid)
        if grp is None:
            continue
        n_confident += 1
        bias_flag = f[ci["shape_bias_flag"]] == "True"
        bucket = "flagged" if bias_flag else "unflagged"
        counts[bucket][grp] += 1

print(f"long-tier cliffs with cliff_score>=0.80 (best_perf): {n_total_high_cliff}", flush=True)
print(f"of those, with a CONFIDENT pooled long-read label (IPA / RETENTION / per-line SPLICED_DOM): "
      f"{n_confident} ({100 * n_confident / n_total_high_cliff:.2f}% of all high cliffs)", flush=True)
print(flush=True)

for bucket in ("flagged", "unflagged"):
    n_ipa = counts[bucket]["IPA"]
    n_nonipa = counts[bucket]["CONFIDENT_NON_IPA"]
    n_bucket = n_ipa + n_nonipa
    pct_ipa = 100 * n_ipa / n_bucket if n_bucket else float("nan")
    pct_nonipa = 100 * n_nonipa / n_bucket if n_bucket else float("nan")
    print(f"{bucket}: n(confident)={n_bucket}  IPA={pct_ipa:.1f}% (n={n_ipa})  "
          f"confident-non-IPA={pct_nonipa:.1f}% (n={n_nonipa})", flush=True)
