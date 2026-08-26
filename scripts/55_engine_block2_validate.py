#!/usr/bin/env python3
"""Engine Block 2, step 4 (SLURM CPU, LOCAL FILES ONLY, NO NETWORK) --
validation (the go/no-go).

Go/no-go check against pooled long-read labels
(results/shape_longread_labels_pooled.tsv), restricted to Block 2's scope
(length_tier=="long"):
  1. uniformity AUC: RETENTION-vs-IPA, RETENTION-vs-background(OTHER).
     Expect ~0.94 / ~0.88 (results/shape_evidence_final.md, full-population
     figures -- RETENTION is intrinsically rare in the long tier, see #4).
  2. cliff_score/ipa_flag AUC: IPA-vs-background(OTHER). Expect ~0.72.
  3. GATE check (Part 3): are bias-flagged high cliffs enriched for long-read
     false positives (pooled_cls==OTHER) relative to un-flagged ones?
  4. CLK1 intron 4: reports the scope mismatch (378bp = awkward_mid, not
     long) rather than fabricating a result -- already validated in Block 1.
  5. shape_fittable coverage and the residual.

NOTE on `pooled_cls`: the pooled cross-line label column only takes values
{RETENTION, IPA, MIXED, CONFLICT, OTHER} -- SPLICED_DOM/NO_LR_EVIDENCE are
PER-LINE (cls_A549/cls_HEYA8/cls_Hct116) categories that collapse into
"OTHER" once pooled. "background" here = pooled_cls=="OTHER", matching the
precedent in scripts/44_rescue_annotation_concordance.py
(`cls = "background" if raw_cls in ("OTHER","CONFLICT") else raw_cls`).

Writes results/engine_block2_validation.md.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
CLIFF_THRESHOLD = 0.80


def auc(pos, neg):
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    pos = pos[~np.isnan(pos)]
    neg = neg[~np.isnan(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), len(pos), len(neg)
    stat, _p = mannwhitneyu(pos, neg, alternative="two-sided")
    return float(stat / (len(pos) * len(neg))), len(pos), len(neg)


table = pd.read_csv(f"{RES}/engine_block2_longtier.tsv", sep="\t")
bp = table[table["mask_policy"] == "best_perf"].copy()
for col in ("shape_fittable", "ipa_flag", "shape_bias_flag"):
    bp[col] = bp[col].map({"True": True, "False": False, True: True, False: False}).astype("boolean")
print(f"long-tier best_perf rows: {len(bp)}", flush=True)

pooled = {}
with open(f"{RES}/shape_longread_labels_pooled.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        pooled[f[ci["intron_id"]]] = f[ci["pooled_cls"]]

bp["pooled_cls"] = bp["intron_id"].map(pooled)
n_labeled = int(bp["pooled_cls"].notna().sum())
print(f"long-tier introns with a pooled long-read label: {n_labeled}", flush=True)
print(bp["pooled_cls"].value_counts(dropna=False), flush=True)

ret = bp[bp["pooled_cls"] == "RETENTION"]
ipa = bp[bp["pooled_cls"] == "IPA"]
bg = bp[bp["pooled_cls"].isin(["OTHER", "CONFLICT"])]

auc_ret_ipa, n_ret1, n_ipa1 = auc(ret["uniformity"], ipa["uniformity"])
auc_ret_bg, n_ret2, n_bg1 = auc(ret["uniformity"], bg["uniformity"])
auc_ipa_bg_cliff, n_ipa2, n_bg2 = auc(ipa["cliff_score"], bg["cliff_score"])
ipa_flag_rate_ipa = float(ipa["ipa_flag"].mean()) if len(ipa) else float("nan")
ipa_flag_rate_bg = float(bg["ipa_flag"].mean()) if len(bg) else float("nan")

high_cliff = bp[(bp["cliff_score"] >= CLIFF_THRESHOLD) & bp["pooled_cls"].isin(["IPA", "OTHER", "CONFLICT"])]
flagged = high_cliff[high_cliff["shape_bias_flag"] == True]      # noqa: E712
unflagged = high_cliff[high_cliff["shape_bias_flag"] == False]   # noqa: E712
fp_rate_flagged = float(flagged["pooled_cls"].isin(["OTHER", "CONFLICT"]).mean()) if len(flagged) else float("nan")
fp_rate_unflagged = float(unflagged["pooled_cls"].isin(["OTHER", "CONFLICT"]).mean()) if len(unflagged) else float("nan")

n_fittable = int(bp["shape_fittable"].sum())
n_total = len(bp)

with open(f"{RES}/engine_block2_validation.md", "w") as o:
    o.write("# Engine Block 2 validation (long tier, A549 whole-cell pool)\n\n")
    o.write(f"Scope: length_tier==\"long\" (>=1000bp), `best_perf` mask (the corrected default). "
            f"{n_total} introns in the reference; {n_labeled} carry a pooled long-read label "
            f"(RETENTION/IPA/MIXED/OTHER/CONFLICT -- see note below on `pooled_cls` values).\n\n")
    o.write("**Note on `pooled_cls`:** the pooled cross-line column only takes values "
            "{RETENTION, IPA, MIXED, CONFLICT, OTHER} -- SPLICED_DOM/NO_LR_EVIDENCE are "
            "PER-LINE categories (`cls_A549`/`cls_HEYA8`/`cls_Hct116`) that collapse into "
            "\"OTHER\" once pooled. \"background\" below = `pooled_cls` in {OTHER, CONFLICT}, "
            "matching the precedent in `scripts/44_rescue_annotation_concordance.py`.\n\n")

    o.write("## 1. Uniformity AUC (retention-vs-IPA, retention-vs-background)\n\n")
    o.write("| comparison | AUC | n(pos) | n(neg) |\n|---|---|---|---|\n")
    o.write(f"| RETENTION vs IPA | {auc_ret_ipa:.3f} | {n_ret1} | {n_ipa1} |\n")
    o.write(f"| RETENTION vs background (OTHER/CONFLICT) | {auc_ret_bg:.3f} | {n_ret2} | {n_bg1} |\n\n")
    o.write("Expected (`results/shape_evidence_final.md`, full-population figures): ~0.94 / ~0.88. "
            "RETENTION is intrinsically rare in the long tier -- median pooled-RETENTION intron "
            "length is ~187bp, and only 179/426 pooled-RETENTION calls genome-wide fall inside "
            "the protein-coding `intron_universe.tsv` scope at all "
            "(`results/rescue_characterization_summary.md` Part 1/5) -- so n(pos) above is small "
            "by construction, not a computation error; this uses the ENTROPY uniformity "
            "formulation (Block 2), not the historical 1-CV one, so an exact match to the "
            "historical number is not expected either way.\n\n")

    o.write("## 2. cliff_score / ipa_flag AUC (IPA-vs-background)\n\n")
    o.write(f"cliff_score AUC (IPA vs OTHER/CONFLICT): **{auc_ipa_bg_cliff:.3f}** "
            f"(n_IPA={n_ipa2}, n_background={n_bg2}). Expected ~0.72.\n\n")
    o.write(f"ipa_flag positive rate: IPA={ipa_flag_rate_ipa:.3f}, background={ipa_flag_rate_bg:.3f} "
            "(supplementary to the continuous cliff_score AUC above -- `ipa_flag` is a "
            "thresholded, bias-gated version of the same signal, so its rate should track the "
            "AUC direction, not match it numerically).\n\n")

    o.write("## 3. GC/mappability GATE check (Part 3)\n\n")
    o.write(f"Among long-tier introns with a raw cliff_score>={CLIFF_THRESHOLD} and a pooled "
            "label of IPA or OTHER/CONFLICT (OTHER/CONFLICT here stands in for a long-read-"
            f"confirmed cliff FALSE POSITIVE, since it is confidently NOT an IPA event): "
            f"{len(flagged)} bias-flagged, {len(unflagged)} not flagged.\n\n")
    o.write(f"- False-positive rate (pooled_cls in OTHER/CONFLICT) among bias-FLAGGED high-cliff "
            f"introns: **{fp_rate_flagged:.3f}** (n={len(flagged)})\n")
    o.write(f"- False-positive rate among NOT-flagged high-cliff introns: "
            f"**{fp_rate_unflagged:.3f}** (n={len(unflagged)})\n\n")
    if fp_rate_flagged == fp_rate_flagged and fp_rate_unflagged == fp_rate_unflagged:
        if fp_rate_flagged > fp_rate_unflagged:
            o.write("**Gate works as intended**: bias-flagged high cliffs are enriched for "
                    "long-read false positives relative to un-flagged high cliffs.\n\n")
        else:
            o.write("**Gate does NOT show the expected enrichment** in this population -- "
                    "flagged as an observation, not silently accepted. Possible reasons: "
                    "GC_TRANSITION_MIN_DELTA/MAPPABILITY_LOW_THRESHOLD (irshape/context.py) may "
                    "need retuning, or bias flags are too rare in this population to "
                    "distinguish (see counts above) -- not enough of the false-positive "
                    "population happens to sit on a GC/mappability artifact specifically.\n\n")
    else:
        o.write("**Gate check inconclusive** -- insufficient n in one or both groups.\n\n")

    o.write("## 4. CLK1 intron 4 regression\n\n")
    o.write("`CLK1:i4:200859747-200860124` is **378bp** (`awkward_mid` tier, per "
            "`results/intron_universe.tsv`), not `long` (>=1000bp) -- it is out of scope for "
            "Block 2's `length_tier==\"long\"` population **by construction**, not an omission. "
            "It was already validated under Block 1's engine "
            "(`results/engine_block1_validation.md`): high-IR under `best_perf` mask in all 3 "
            "A549 pools (91.8-94.7th percentile), fully masked out (NaN) under `classic` mask. "
            "The awkward-middle/two-point tier that actually covers this intron is Block 3's "
            "scope, not this block's -- re-check it there, not here.\n\n")

    o.write("## 5. shape_fittable coverage\n\n")
    o.write(f"{n_fittable}/{n_total} long-tier introns ({100 * n_fittable / n_total:.1f}%) are "
            "`shape_fittable` (>=3 valid bins surviving the `best_perf` mask + the 25%-of-bin-"
            f"span floor). Residual {n_total - n_fittable} "
            f"({100 * (n_total - n_fittable) / n_total:.1f}%) get null shape/cliff/uniformity "
            "values -- mask-heavy long introns where even `best_perf` leaves too little "
            "measurable span to bin.\n\n")

print("wrote results/engine_block2_validation.md", flush=True)
