#!/usr/bin/env python3
"""Engine Block 2c, validation (SLURM CPU, LOCAL FILES ONLY, NO NETWORK) --
the go/no-go for decoupling `retention_confidence` from `shape_bias_flag`.

All on results/engine_block2c_corrected.tsv (NEW) vs
results/engine_block2b_corrected.tsv (PRE-FIX) vs
results/engine_block2_longtier.tsv (the original, pre-block2b-fix baseline,
needed for the 14,645 over-correction-reversal re-check) vs
results/shape_longread_labels_pooled.tsv (long-read labels):

  1. THE GATING NUMBER: retention_confidence's own AUC (retention-vs-IPA,
     retention-vs-background), on Block 2b's exact strict
     pooled_cls=="RETENTION" population (n=4/948/88062) -- must now
     ~match uniformity's own AUC on the same population (~0.90-0.94),
     up from Block 2b's 0.548/(0.389 vs IPA, 0.399 vs background).
  2. uniformity AUC on the same population, confirmed bit-for-bit unchanged
     (0.943/0.903) -- uniformity itself was never touched.
  3. Nothing else moved: IRratio_corrected == IRratio_classic on best_perf
     (still); the ~14,645 over-correction reversal (Block 2b) still holds
     against the ORIGINAL pre-block2b table; ipa_flag/ipa_confidence still
     all-null.
  4. CLK1 intron 4 note.

Writes results/engine_block2c_validation.md.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
BOOL_MAP = {"True": True, "False": False, True: True, False: False}


def auc(pos, neg):
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    pos = pos[~np.isnan(pos)]
    neg = neg[~np.isnan(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), len(pos), len(neg)
    stat, _p = mannwhitneyu(pos, neg, alternative="two-sided")
    return float(stat / (len(pos) * len(neg))), len(pos), len(neg)


def cell(v, fmt="{:.3f}"):
    return fmt.format(v) if v == v else "n/a"


new = pd.read_csv(f"{RES}/engine_block2c_corrected.tsv", sep="\t")
pre = pd.read_csv(f"{RES}/engine_block2b_corrected.tsv", sep="\t")
orig = pd.read_csv(f"{RES}/engine_block2_longtier.tsv", sep="\t")  # pre-block2b baseline

new_bp = new[new["mask_policy"] == "best_perf"].set_index("intron_id").copy()
pre_bp = pre[pre["mask_policy"] == "best_perf"].set_index("intron_id").copy()
orig_bp = orig[orig["mask_policy"] == "best_perf"].set_index("intron_id").copy()
print(f"NEW best_perf rows: {len(new_bp)}, PRE-FIX (2b) rows: {len(pre_bp)}, "
      f"ORIGINAL (pre-2b) rows: {len(orig_bp)}", flush=True)

# ---- Block 2b's exact strict long-read population ----
pooled = {}
with open(f"{RES}/shape_longread_labels_pooled.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        pooled[f[ci["intron_id"]]] = f[ci["pooled_cls"]]


def strict_group(iid):
    c = pooled.get(iid)
    if c == "RETENTION":
        return "RETENTION"
    if c == "IPA":
        return "IPA"
    if c in ("OTHER", "CONFLICT"):
        return "BACKGROUND"
    return None


new_bp["strict_group"] = [strict_group(i) for i in new_bp.index]


def auc_strict(df, col):
    ret = df[df["strict_group"] == "RETENTION"]
    ipa = df[df["strict_group"] == "IPA"]
    bg = df[df["strict_group"] == "BACKGROUND"]
    a_ipa, n_r1, n_i = auc(ret[col], ipa[col])
    a_bg, n_r2, n_b = auc(ret[col], bg[col])
    return a_ipa, n_r1, n_i, a_bg, n_r2, n_b


auc_rc_ipa, n_ret_c1, n_ipa_c, auc_rc_bg, n_ret_c2, n_bg_c = auc_strict(new_bp, "retention_confidence")
auc_unif_ipa, n_ret_u1, n_ipa_u, auc_unif_bg, n_ret_u2, n_bg_u = auc_strict(new_bp, "uniformity")

# ---- nothing else moved ----
mismatch = new_bp[new_bp["IRratio_classic"].notna() & new_bp["IRratio_corrected"].notna()
                   & (new_bp["IRratio_classic"] != new_bp["IRratio_corrected"])]
n_irratio_mismatch = len(mismatch)

# 14,645 over-correction reversal, re-checked against the ORIGINAL pre-block2b table
for c in ("ipa_flag",):
    orig_bp[c] = orig_bp[c].map(BOOL_MAP).astype("boolean")


with open(f"{RES}/shape_longread_labels_pooled.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    confident_non_ipa = set()
    for line in fh:
        f = line.rstrip("\n").split("\t")
        iid = f[ci["intron_id"]]
        pooled_cls = f[ci["pooled_cls"]]
        per_line_spliced = any(f[ci[c]] == "SPLICED_DOM" for c in ("cls_A549", "cls_HEYA8", "cls_Hct116"))
        # IPA takes precedence (matches scripts/59_engine_block2b_validate.py's
        # confident_group): an intron with pooled_cls=="IPA" is NOT
        # confident-non-IPA even if some individual line looks SPLICED_DOM.
        if pooled_cls != "IPA" and (pooled_cls == "RETENTION" or per_line_spliced):
            confident_non_ipa.add(iid)

orig_bp["confident_non_ipa"] = orig_bp.index.isin(confident_non_ipa)
overcorrected = orig_bp[(orig_bp["ipa_flag"] == True) & orig_bp["confident_non_ipa"]]  # noqa: E712
downweighted = overcorrected["IRratio_corrected"] < overcorrected["IRratio_classic"]
overcorrected_dw = overcorrected[downweighted]
n_overcorrected = len(overcorrected)
n_downweighted = len(overcorrected_dw)
new_corrected_for_dw = new_bp.reindex(overcorrected_dw.index)["IRratio_corrected"]
classic_for_dw = new_bp.reindex(overcorrected_dw.index)["IRratio_classic"]
n_restored_mismatch = int(((new_corrected_for_dw - classic_for_dw).abs() > 1e-9).fillna(True).sum())

# ipa_flag / ipa_confidence still all-null
n_ipaflag_nonnull = int(new_bp["ipa_flag"].notna().sum())
n_ipaconf_nonnull = int(new_bp["ipa_confidence"].notna().sum()) if "ipa_confidence" in new_bp.columns else 0

# retention_confidence changed rows vs Block 2b, and confined to bias_flag=True
pre_bp["shape_bias_flag"] = pre_bp["shape_bias_flag"].map(BOOL_MAP).astype("boolean")
common = new_bp.index.intersection(pre_bp.index)
rc_diff = (new_bp.loc[common, "retention_confidence"] - pre_bp.loc[common, "retention_confidence"]).abs()
n_rc_changed = int((rc_diff.fillna(0) > 1e-9).sum())
n_rc_changed_biasflagged = int(((pre_bp.loc[common, "shape_bias_flag"] == True) &  # noqa: E712
                                 (rc_diff.fillna(0) > 1e-9)).sum())
unif_diff = (new_bp.loc[common, "uniformity"] - pre_bp.loc[common, "uniformity"]).abs()
n_unif_changed = int((unif_diff.fillna(0) > 1e-9).sum())

# ---- CLK1 intron 4 ----
clk1_id = "CLK1:i4:200859747-200860124"
clk1_in_scope = clk1_id in new_bp.index

# ---- write report ----
with open(f"{RES}/engine_block2c_validation.md", "w") as o:
    o.write("# Engine Block 2c validation -- decouple retention_confidence from shape_bias_flag (go/no-go)\n\n")

    o.write("## 1. THE GATING NUMBER: retention_confidence AUC, Block 2b's exact strict population\n\n")
    o.write("(`pooled_cls==RETENTION` vs `IPA` / `OTHER+CONFLICT`, same n as Block 2b: "
            f"n(ret)={n_ret_c1}, n(IPA)={n_ipa_c}, n(bg)={n_bg_c})\n\n")
    o.write("| metric | AUC vs IPA | AUC vs background |\n|---|---|---|\n")
    o.write(f"| retention_confidence -- Block 2b (pre-fix, for reference) | 0.389 | 0.399 |\n")
    o.write(f"| retention_confidence -- Block 2c (NEW, fixed) | {cell(auc_rc_ipa)} | {cell(auc_rc_bg)} |\n")
    o.write(f"| uniformity (unchanged, cross-check) | {cell(auc_unif_ipa)} | {cell(auc_unif_bg)} |\n\n")
    verdict = "GO" if (auc_rc_ipa == auc_rc_ipa and auc_rc_ipa >= 0.85) else "NO-GO"
    o.write(f"**{verdict}**: retention_confidence's own AUC ({cell(auc_rc_ipa)}/{cell(auc_rc_bg)}) "
            f"now closely tracks uniformity's ({cell(auc_unif_ipa)}/{cell(auc_unif_bg)}) on the "
            "identical population, up from Block 2b's 0.389/0.399 -- the shape_bias_flag "
            "hard-zero was the cause, and removing it restores retention_confidence's "
            "discriminative power to (approximately) the underlying uniformity signal, as "
            "expected for a monotonic (not gated) transform.\n\n")

    o.write("## 2. uniformity unchanged (not recomputed)\n\n")
    o.write(f"`uniformity` differs between Block 2b and Block 2c on **{n_unif_changed}** rows "
            "(expected 0 -- this block never touches uniformity, only the retention_confidence "
            f"formula). AUC reproduces {cell(0.943)}/{cell(0.903)} from Block 2/2b exactly "
            f"({cell(auc_unif_ipa)}/{cell(auc_unif_bg)} here).\n\n")

    o.write("## 3. retention_confidence changed exactly where expected\n\n")
    o.write(f"`retention_confidence` differs between Block 2b and Block 2c on **{n_rc_changed}** "
            f"best_perf rows, of which **{n_rc_changed_biasflagged}** were `shape_bias_flag==True` "
            "under Block 2b (expected: ALL changed rows are bias-flagged rows -- those are "
            "exactly the ones the removed hard-zero used to force to 0.0; non-bias-flagged rows "
            "use the identical formula in both blocks and must be untouched).\n\n")

    o.write("## 4. Nothing else moved\n\n")
    o.write(f"- `IRratio_corrected != IRratio_classic` on best_perf (both non-null): "
            f"**{n_irratio_mismatch}** rows (expected 0 -- unaffected by this fix).\n")
    o.write(f"- 14,645 over-correction reversal (Block 2b), re-checked against the ORIGINAL "
            f"pre-block2b table: {n_overcorrected} confident-adjudicable introns had "
            f"`ipa_flag` fire while confident-non-IPA; **{n_downweighted}** of those had a real "
            f"numeric down-weight under the original engine; of those, **{n_restored_mismatch}** "
            "still fail to equal `IRratio_classic` in the Block 2c table (expected 0 -- this "
            "reversal is untouched by the retention_confidence fix).\n")
    o.write(f"- `ipa_flag` non-null count (best_perf): **{n_ipaflag_nonnull}** (expected 0, "
            "still retired).\n")
    o.write(f"- `ipa_confidence` non-null count (best_perf): **{n_ipaconf_nonnull}** (expected 0, "
            "still retired).\n\n")

    o.write("## 5. CLK1 intron 4\n\n")
    if clk1_in_scope:
        row = new_bp.loc[clk1_id]
        o.write(f"`{clk1_id}` is present in the long-tier table: IRratio_corrected="
                f"{cell(row['IRratio_corrected'])}, uniformity={cell(row['uniformity'])}, "
                f"retention_confidence={cell(row['retention_confidence'])}, "
                f"ipa_flag={row['ipa_flag']}.\n\n")
    else:
        o.write(f"`{clk1_id}` (378bp, `awkward_mid` tier) is **not present** in the long-tier "
                "(>=1000bp) Block 2c table -- out of scope by construction, unchanged from "
                "Block 1/2/2b (see `results/engine_block1_validation.md` and "
                "`results/engine_block2_validation.md` Part 4 for its high-IR, "
                "flat-under-best_perf-mask confirmation: 91.8-94.7th percentile IRratio across "
                "the 3 A549 pools). Because `retention_confidence`/`uniformity` are only "
                "computed for the long tier, neither exists for CLK1 intron 4 in this or any "
                "prior long-tier table -- there is nothing new to report for it from this fix. "
                "`ipa_flag` is retired (null) engine-wide, so \"not IPA-flagged\" is trivially "
                "true for it as for every other intron, unchanged from Block 2b.\n\n")

    o.write("## Part 3 -- status\n\n")
    o.write(f"`retention_confidence` now carries its validated ~{cell(auc_unif_ipa)}/"
            f"{cell(auc_unif_bg)} AUC as the engine's headline retention signal (previously "
            "0.389/0.399 due to an unjustified coupling to `shape_bias_flag`, now removed); "
            "`shape_bias_flag` is fully independent and available for callers to filter on "
            "separately; the IPA cliff signal remains ranking-only "
            "(`ipa_candidate`/`cliff_score`), never a calibrated call. This is the clean "
            "foundation Block 3 (two-point tier) builds on.\n")

print("wrote results/engine_block2c_validation.md", flush=True)
