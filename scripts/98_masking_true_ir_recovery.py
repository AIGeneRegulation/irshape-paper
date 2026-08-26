import pandas as pd
import numpy as np

RESULTS = "results"

# --- long-read truth set ---
pooled = pd.read_csv(f"{RESULTS}/shape_longread_labels_pooled.tsv", sep="\t")
n_pooled_total = len(pooled)
retained = pooled[pooled["pooled_cls"] == "RETENTION"].copy()
n_retained = len(retained)
retained_ids = set(retained["intron_id"])

print(f"[info] pooled labels file: {n_pooled_total} introns total")
print(f"[info] confirmed-retained (pooled_cls==RETENTION): {n_retained}")

# --- engine outputs, per tier ---
# long tier: use block2c (final/corrected retention_confidence; IRratio_classic/masked_fraction
# identical to block2/block2b per block2b validation note -- confirmed 0-row diff)
long_tier = pd.read_csv(
    f"{RESULTS}/engine_block2c_corrected.tsv", sep="\t",
    usecols=["intron_id", "length_tier", "mask_policy", "IRratio_classic", "retention_confidence"],
)
# awkward_mid tier: only full per-intron classic/best_perf file available
mid_header = pd.read_csv(f"{RESULTS}/engine_block3_twopoint.tsv", sep="\t", nrows=0).columns
mid_cols = ["intron_id", "length_tier", "mask_policy", "IRratio_classic"]
if "retention_confidence" in mid_header:
    mid_cols.append("retention_confidence")
mid_tier = pd.read_csv(f"{RESULTS}/engine_block3_twopoint.tsv", sep="\t", usecols=mid_cols)

engine = pd.concat([long_tier, mid_tier], ignore_index=True)
print(f"[info] combined engine rows (long+awkward_mid, both mask policies): {len(engine)}")
print(f"[info] length_tier value counts:\n{engine['length_tier'].value_counts()}")

# restrict engine to confirmed-retained intron_ids
engine_ret = engine[engine["intron_id"].isin(retained_ids)].copy()
ret_ids_in_engine = set(engine_ret["intron_id"])
n_in_engine = len(ret_ids_in_engine)

print(f"[info] confirmed-retained introns present in engine universe (long+awkward_mid): {n_in_engine} / {n_retained}")

# sub_read tier caveat: no full per-intron classic/best_perf file exists at full scale
# (only aggregate census in results/masking_census.tsv / results/mask_recovery_sweep.tsv)
sub_read_ret_ids = set(retained[~retained["intron_id"].isin(ret_ids_in_engine)]["intron_id"])
# we cannot know from here which of these are sub_read vs simply absent (non-protein-coding /
# outside intron_universe.tsv) -- report both numbers, do not guess.

# cheap disambiguation: is the "not found" set inside intron_universe.tsv scope at all, and if
# so, does its length fall in the sub_read range (<300bp, per masking_census tier convention)?
universe = pd.read_csv(f"{RESULTS}/intron_universe.tsv", sep="\t", usecols=["intron_id", "start", "end"])
universe["length"] = universe["end"] - universe["start"]
uni_ids = set(universe["intron_id"])
not_found_df = pd.DataFrame({"intron_id": list(sub_read_ret_ids)})
not_found_df["in_universe"] = not_found_df["intron_id"].isin(uni_ids)
not_found_len = not_found_df.merge(universe[["intron_id", "length"]], on="intron_id", how="left")
# tier thresholds inferred from masking_census.tsv (sub_read < awkward_mid < long by construction;
# long tier definition stated in engine_block2_validation.md as >=1000bp)
def infer_tier(l):
    if pd.isna(l):
        return "NOT_IN_UNIVERSE"
    if l >= 1000:
        return "long (unexpected -- should have matched engine join)"
    return "sub_read_or_awkward_mid (short, likely sub_read)"
not_found_len["inferred"] = not_found_len["length"].apply(infer_tier)
not_found_breakdown = not_found_len["inferred"].value_counts()
print("\n[info] breakdown of 'not found' confirmed-retained introns:")
print(f"  in intron_universe.tsv scope: {not_found_df['in_universe'].sum()} / {len(not_found_df)}")
print(not_found_breakdown)

# --- one row per intron_id x tier with classic/best_perf columns (explicit merge;
# pivot_table's dropna=True/False semantics are unsafe here -- verified they either
# silently drop real rows or fabricate spurious cross-tier combinations) ---
classic_df = engine_ret[engine_ret["mask_policy"] == "classic"].drop_duplicates("intron_id")
bp_df = engine_ret[engine_ret["mask_policy"] == "best_perf"].drop_duplicates("intron_id")
piv = pd.merge(
    classic_df[["intron_id", "length_tier", "IRratio_classic", "retention_confidence"]],
    bp_df[["intron_id", "IRratio_classic", "retention_confidence"]],
    on="intron_id", how="outer", suffixes=("_classic", "_best_perf"),
)
assert len(piv) == n_in_engine, f"merge produced {len(piv)} rows, expected {n_in_engine}"

meas_classic = piv["IRratio_classic_classic"].notna()
meas_bestperf = piv["IRratio_classic_best_perf"].notna()

both = (meas_classic & meas_bestperf)
recovered = (~meas_classic & meas_bestperf)          # KEY: unmeasurable classic, measurable best_perf
neither = (~meas_classic & ~meas_bestperf)
regressed = (meas_classic & ~meas_bestperf)          # should be ~0

print("\n=== STEP 2: cross-tab (n =", len(piv), ") ===")
print("measurable BOTH:", both.sum())
print("RECOVERED (classic-missed, best_perf-caught):", recovered.sum())
print("unmeasurable BOTH:", neither.sum())
print("REGRESSED (classic-caught, best_perf-missed):", regressed.sum())

frac_recovered_of_universe = recovered.sum() / n_retained if n_retained else float("nan")
frac_recovered_of_adjudicable = recovered.sum() / n_in_engine if n_in_engine else float("nan")

# --- STEP 3: do the recovered ones read as retained? ---
rec_rows = piv[recovered].copy()
have_rc = "retention_confidence_best_perf" in rec_rows.columns
rc_stats = rec_rows["retention_confidence_best_perf"].describe() if have_rc else None
irr_stats = rec_rows["IRratio_classic_best_perf"].describe()

print("\n=== STEP 3: recovered-set distributions (best_perf) ===")
print("IRratio_classic (best_perf) describe:\n", irr_stats)
if have_rc:
    print("retention_confidence (best_perf) describe:\n", rc_stats)
    n_rc_notna = rec_rows["retention_confidence_best_perf"].notna().sum()
else:
    print("[warn] retention_confidence column not present for one or both tiers in the recovered set")
    n_rc_notna = 0

# breakdown by tier
tier_breakdown = piv.groupby("length_tier").apply(
    lambda d: pd.Series({
        "n": len(d),
        "both": (d["IRratio_classic_classic"].notna() & d["IRratio_classic_best_perf"].notna()).sum(),
        "recovered": (d["IRratio_classic_classic"].isna() & d["IRratio_classic_best_perf"].notna()).sum(),
        "neither": (d["IRratio_classic_classic"].isna() & d["IRratio_classic_best_perf"].isna()).sum(),
        "regressed": (d["IRratio_classic_classic"].notna() & d["IRratio_classic_best_perf"].isna()).sum(),
    })
)

# --- write markdown summary ---
out = []
out.append("# Masking census: true (long-read-confirmed) IR retention events recovered by best_perf vs classic\n")
out.append("Read-only counts. Long-read truth = `results/shape_longread_labels_pooled.tsv` (`pooled_cls==RETENTION`).\n")
out.append("Engine per-intron mask-policy comparison sources:\n")
out.append("- long tier: `results/engine_block2c_corrected.tsv` (final/corrected version; `IRratio_classic`/`masked_fraction` identical to block2/block2b -- validated 0-row diff in `results/engine_block2b_validation.md` -- so measurability is unaffected by which long-tier file is used; `retention_confidence` uses the corrected block2c formula).\n")
out.append("- awkward_mid tier: `results/engine_block3_twopoint.tsv` (only full per-intron classic/best_perf file for this tier; no IPA-derived `retention_confidence`-style call at this tier per `results/engine_block3_validation.md` -- ranking-only two-point signal).\n")
out.append("- sub_read tier: **no full per-intron classic/best_perf comparison file exists at full scale** (checked `results/rescue_subreadlen.tsv` -- different schema, no mask_policy column). Only aggregate counts exist in `results/masking_census.tsv` / `results/mask_recovery_sweep.tsv` (universe-wide `n_recovered`=2101 for sub_read, not restricted to confirmed-retained introns). This analysis therefore covers **long + awkward_mid tiers only**; any confirmed-retained intron whose length falls in the sub_read range cannot be adjudicated here and is reported separately below, not silently dropped.\n")

out.append("\n## Step 1 -- truth set and engine-universe join\n")
out.append(f"- Confirmed-retained introns (`pooled_cls==RETENTION`, all tiers, genome-wide): **{n_retained}**\n")
out.append(f"- Of these, present in the combined long+awkward_mid engine universe (classic AND/OR best_perf row exists): **{n_in_engine}** ({n_in_engine/n_retained:.1%} of {n_retained})\n")
out.append(f"- Not found in long+awkward_mid engine universe: **{len(sub_read_ret_ids)}**. Disambiguation (length-based, cheap check against `results/intron_universe.tsv`):\n")
out.append(f"  - in `intron_universe.tsv` scope at all: {not_found_df['in_universe'].sum()} / {len(not_found_df)}\n")
out.append("  - by inferred tier (length >=1000bp = long, else short/sub_read-or-awkward_mid range; NOT_IN_UNIVERSE = absent from `intron_universe.tsv` entirely, i.e. non-protein-coding or otherwise out of scope):\n\n")
out.append("```\n" + str(not_found_breakdown) + "\n```\n")
out.append("- Caveat carried over from prior masking work: the engine universe is restricted to protein-coding-gene introns in `intron_universe.tsv` scope, so this adjudicable set is a small fraction of all genome-wide RETENTION calls by construction, not a computation error.\n")

out.append("\n## Step 2 -- measurability cross-tab (adjudicable set, n=%d)\n" % len(piv))
out.append("| category | n | fraction of adjudicable (%d) |\n|---|---|---|\n" % n_in_engine)
out.append(f"| measurable under BOTH policies | {both.sum()} | {both.sum()/n_in_engine:.1%} |\n")
out.append(f"| **unmeasurable classic, measurable best_perf (RECOVERED)** | **{recovered.sum()}** | **{recovered.sum()/n_in_engine:.1%}** |\n")
out.append(f"| unmeasurable under BOTH | {neither.sum()} | {neither.sum()/n_in_engine:.1%} |\n")
out.append(f"| measurable classic, unmeasurable best_perf (regression -- expect ~0) | {regressed.sum()} | {regressed.sum()/n_in_engine:.1%} |\n")

out.append("\nBy length tier:\n\n")
out.append(tier_breakdown.to_markdown())
out.append("\n")

out.append("\n## Step 3 -- do the recovered introns read as retained once measurable?\n")
out.append(f"n recovered = {recovered.sum()}\n\n")
out.append("`IRratio_classic` (best_perf) distribution among recovered introns:\n\n")
out.append("```\n" + str(irr_stats) + "\n```\n")
if have_rc:
    out.append(f"\n`retention_confidence` (best_perf) distribution among recovered introns (n non-null = {n_rc_notna}):\n\n")
    out.append("```\n" + str(rc_stats) + "\n```\n")
    out.append("\nNote: awkward_mid tier has no `retention_confidence`-style call (ranking-only two_point signal per Block 3 design) -- if any recovered introns are awkward_mid, they will show NaN retention_confidence here by design, not as a data gap.\n")

out.append("\n## Step 4 -- verdict\n")
out.append(f"- best_perf rescues **{recovered.sum()}** confirmed-retained (long-read-truth) introns that classic marks unmeasurable, out of **{n_retained}** confirmed-retained introns genome-wide (**{frac_recovered_of_universe:.1%}** of all truth-set retentions) and out of **{n_in_engine}** introns actually adjudicable in the long+awkward_mid engine universe (**{frac_recovered_of_adjudicable:.1%}** of the adjudicable set).\n")
out.append(f"- Adjudicable-set size ({n_in_engine}) is the honest bound on this claim: {len(sub_read_ret_ids)} confirmed-retained introns fall outside the long+awkward_mid engine universe entirely (sub_read tier and/or scope exclusions) and are not counted in either direction.\n")
out.append(f"- Regression check: {regressed.sum()} introns became unmeasurable under best_perf that were measurable under classic (expected ~0).\n")

with open(f"{RESULTS}/masking_true_ir_recovery.md", "w") as f:
    f.writelines(out)

print("\n[done] wrote results/masking_true_ir_recovery.md")
