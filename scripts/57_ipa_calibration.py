#!/usr/bin/env python3
"""IPA calibration reanalysis -- decides Block 2b's IPA rule. Read-only: no
engine changes, no shape/coverage recomputation, no new fetch. Reuses:
  - results/engine_block2_longtier.tsv (Block 2's already-computed columns:
    cliff_score, cliff_position, shape_bias_flag, ipa_flag,
    ipa_annotation_support, ipa_confidence, IRratio_classic/corrected)
  - results/shape_longread_labels_pooled.tsv (pooled + per-line long-read
    labels)
  - data/external/polyasite/atlas.clusters.2.0.GRCh38.96.bed.gz (already
    fetched in the rescue-characterization work) -- re-SWEPT here (not
    re-fetched) only to recover a polyA-ONLY-near-cliff flag, since Block
    2's stored `ipa_annotation_support` is already OR-combined with
    GENCODE alt-3' and can't be split back apart. GENCODE alt-3' itself is
    NOT re-swept -- Part 2 rule c reuses `ipa_annotation_support` directly
    (it IS "polyA OR alt-3' near cliff_position", already computed).

Ground truth ("confident pooled long-read label"):
  - IPA-confident:      pooled_cls == "IPA"
  - confident non-IPA:  pooled_cls == "RETENTION", OR any per-line call
                         (cls_A549/cls_HEYA8/cls_Hct116) == "SPLICED_DOM"
    (same definition used in the prior ad hoc gate-confident-check)

Population for ALL sweeps: length_tier=="long" (the whole table already is),
best_perf mask, shape_fittable, with a confident label as above -- NOT
additionally pre-restricted to cliff_score>=0.80, because that would bias
recall's denominator by silently excluding confident-IPA introns whose
cliff fell below 0.80 before any sweep even starts. This population is
therefore larger than the previously-reported ~23,496 (which was
conditioned on cliff_score>=0.80 already) -- reported explicitly below.

`shape_bias_flag==True` is EXCLUDED from every IPA call throughout (the
gate was already validated in Block 2 Part 3), per the task.

Writes results/ipa_calibration.md.
"""
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from irshape import annotation as annotation_mod  # noqa: E402

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
POLYA_BED = f"{ROOT}/data/external/polyasite/atlas.clusters.2.0.GRCh38.96.bed.gz"


def _f(v):
    return float(v) if v not in ("", "NA", "<NA>") else float("nan")


def _i(v):
    return int(v) if v not in ("", "NA", "<NA>") else None


def _b(v):
    return v == "True"


# ---- 1. load engine table (best_perf rows only) ----
rows = []
with open(f"{RES}/engine_block2_longtier.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        if f[ci["mask_policy"]] != "best_perf":
            continue
        rows.append(dict(
            intron_id=f[ci["intron_id"]], chrom=f[ci["chrom"]],
            start=int(f[ci["start"]]), end=int(f[ci["end"]]), strand=f[ci["strand"]],
            cliff_score=_f(f[ci["cliff_score"]]), cliff_position=_i(f[ci["cliff_position"]]),
            shape_bias_flag=_b(f[ci["shape_bias_flag"]]), shape_fittable=_b(f[ci["shape_fittable"]]),
            ipa_flag=_b(f[ci["ipa_flag"]]), ipa_annotation_support=_b(f[ci["ipa_annotation_support"]]),
            ipa_confidence=_f(f[ci["ipa_confidence"]]),
            IRratio_classic=_f(f[ci["IRratio_classic"]]), IRratio_corrected=_f(f[ci["IRratio_corrected"]]),
        ))
print(f"long-tier best_perf rows: {len(rows)}", flush=True)

# ---- 2. confident long-read group ----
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
    e = pooled.get(iid)
    if e is None:
        return None
    pooled_cls, per_line_spliced = e
    if pooled_cls == "IPA":
        return "IPA"
    if pooled_cls == "RETENTION" or per_line_spliced:
        return "CONFIDENT_NON_IPA"
    return None


for r in rows:
    r["group"] = confident_group(r["intron_id"])

confident = [r for r in rows if r["group"] is not None and r["shape_fittable"]]
n_ipa_total = sum(1 for r in confident if r["group"] == "IPA")
n_nonipa_total = sum(1 for r in confident if r["group"] == "CONFIDENT_NON_IPA")
print(f"confident-adjudicable, shape_fittable, long-tier population: {len(confident)} "
      f"(IPA={n_ipa_total}, confident-non-IPA={n_nonipa_total})", flush=True)

# ---- 3. polyA-ONLY-near-cliff (rule b) -- re-swept from the local bed, no new fetch ----
polya_by_chrom = annotation_mod.load_polya_sites(POLYA_BED)
by_chrom = defaultdict(list)
strand_of = {}
for r in confident:
    by_chrom[r["chrom"]].append((r["intron_id"], r["start"], r["end"], None))
    strand_of[r["intron_id"]] = r["strand"]
for c in by_chrom:
    by_chrom[c].sort(key=lambda t: t[1])
polya_hits = annotation_mod.sweep_polya(by_chrom, polya_by_chrom, strand_of)

for r in confident:
    positions = polya_hits.get(r["intron_id"], [])
    r["polya_near_cliff"] = (annotation_mod.nearest_within(positions, r["cliff_position"])
                              if r["cliff_position"] is not None else False)

# ---- 4. PART 1: cliff threshold sweep ----
THRESHOLDS = [0.80, 0.85, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99, 0.995, 0.999]


def prf(n_called_ipa, n_called, n_actual_ipa):
    precision = (n_called_ipa / n_called) if n_called else float("nan")
    recall = (n_called_ipa / n_actual_ipa) if n_actual_ipa else float("nan")
    if precision == precision and recall == recall and (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = float("nan")
    return precision, recall, f1


sweep1 = []
for t in THRESHOLDS:
    called = [r for r in confident
              if r["cliff_score"] == r["cliff_score"] and r["cliff_score"] >= t and not r["shape_bias_flag"]]
    n_called = len(called)
    n_called_ipa = sum(1 for r in called if r["group"] == "IPA")
    precision, recall, f1 = prf(n_called_ipa, n_called, n_ipa_total)
    sweep1.append(dict(threshold=t, n_called=n_called, n_ipa=n_called_ipa,
                        precision=precision, recall=recall, f1=f1))

# ---- 5. PART 2: annotation-corroboration rules ----
high_t = None
for s in sweep1:
    if s["precision"] == s["precision"] and s["precision"] >= 0.5:
        high_t = s["threshold"]
        break


def rule_a(r):
    return r["cliff_score"] == r["cliff_score"] and r["cliff_score"] >= 0.80 and not r["shape_bias_flag"]


def rule_b(r):
    return rule_a(r) and r["polya_near_cliff"]


def rule_c(r):
    return rule_a(r) and r["ipa_annotation_support"]


def rule_d(r):
    if high_t is None:
        return False
    return r["cliff_score"] == r["cliff_score"] and r["cliff_score"] >= high_t and not r["shape_bias_flag"]


def rule_e(r):
    return rule_d(r) and r["ipa_annotation_support"]


rule_defs = [
    ("a: cliff>=0.80 alone (current rule)", rule_a),
    ("b: cliff>=0.80 AND polyA-near-cliff", rule_b),
    ("c: cliff>=0.80 AND (polyA OR alt3')-near-cliff", rule_c),
    (f"d: cliff>={high_t} alone" if high_t is not None else "d: cliff>=<no threshold reached precision>=0.5>", rule_d),
    (f"e: cliff>={high_t} AND (polyA OR alt3')-near-cliff" if high_t is not None else "e: (unavailable)", rule_e),
]

sweep2 = []
for name, fn in rule_defs:
    called = [r for r in confident if fn(r)]
    n_called = len(called)
    n_called_ipa = sum(1 for r in called if r["group"] == "IPA")
    precision, recall, f1 = prf(n_called_ipa, n_called, n_ipa_total)
    sweep2.append(dict(rule=name, n_called=n_called, n_ipa=n_called_ipa,
                        precision=precision, recall=recall, f1=f1))

# ---- 6. PART 3: empirical precision of the CURRENT tiered ipa_confidence ----
tier_defs = [
    ("high (0.9): ipa_flag AND ipa_annotation_support", lambda r: r["ipa_flag"] and r["ipa_annotation_support"]),
    ("medium (0.6): ipa_flag AND NOT ipa_annotation_support", lambda r: r["ipa_flag"] and not r["ipa_annotation_support"]),
    ("low (0.3): NOT ipa_flag AND (annotation alone OR bias-borderline)",
     lambda r: (not r["ipa_flag"]) and (r["ipa_confidence"] == 0.3 if r["ipa_confidence"] == r["ipa_confidence"] else False)),
    ("none (0.0)", lambda r: r["ipa_confidence"] == 0.0 if r["ipa_confidence"] == r["ipa_confidence"] else False),
]
tier_table = []
for name, fn in tier_defs:
    grp = [r for r in confident if fn(r)]
    n = len(grp)
    n_ipa = sum(1 for r in grp if r["group"] == "IPA")
    precision = (n_ipa / n) if n else float("nan")
    tier_table.append(dict(tier=name, n=n, n_ipa=n_ipa, precision=precision))

# ---- 7. PART 4: over-correction under the OLD (current) ipa_flag rule ----
old_called = [r for r in confident if r["ipa_flag"]]
old_overcorrected = [r for r in old_called if r["group"] == "CONFIDENT_NON_IPA"]
n_old_called = len(old_called)
n_old_overcorrected = len(old_overcorrected)
n_old_overcorrected_numerically_adjusted = sum(
    1 for r in old_overcorrected
    if r["IRratio_corrected"] == r["IRratio_corrected"] and r["IRratio_classic"] == r["IRratio_classic"]
    and r["IRratio_corrected"] < r["IRratio_classic"]
)

# ---- 8. write report ----
def cell(v, fmt="{:.3f}"):
    return fmt.format(v) if v == v else "n/a"


with open(f"{RES}/ipa_calibration.md", "w") as o:
    o.write("# IPA calibration -- finding the real operating point before Block 3\n\n")
    o.write("Reanalysis only (no engine changes, no shape/coverage recomputation, no new fetch). "
            "Reuses `results/engine_block2_longtier.tsv`, "
            "`results/shape_longread_labels_pooled.tsv`, and the already-local PolyASite 2.0 "
            "atlas (re-swept for a polyA-only-near-cliff flag, not re-fetched).\n\n")
    o.write("**Motivation:** at cliff_score>=0.80, on the confident-long-read-adjudicable subset, "
            "the prior ad hoc check found un-flagged-cliff IPA precision of only ~3.3% -- the "
            "cliff-vs-background AUC (~0.72) hid a base-rate precision problem, because true IPA "
            "is rare among long introns even after excluding bias-flagged cliffs. This reanalysis "
            "finds the threshold/corroboration rule where the IPA call is actually trustworthy, "
            "and the recall cost of getting there.\n\n")
    o.write(f"**Population:** length_tier==\"long\", `best_perf` mask, `shape_fittable`, with a "
            f"CONFIDENT pooled long-read label (IPA-confident: `pooled_cls==\"IPA\"`; confident "
            f"non-IPA: `pooled_cls==\"RETENTION\"` or any per-line `SPLICED_DOM` call) -- "
            f"**{len(confident)}** introns (IPA={n_ipa_total}, confident-non-IPA={n_nonipa_total}). "
            f"This is NOT pre-restricted to cliff_score>=0.80 (unlike the ~23,496 figure quoted in "
            f"the motivation, which WAS conditioned on cliff>=0.80 already and would bias recall's "
            f"denominator) -- it is the full confident-adjudicable long-tier population, so it is "
            f"larger. `shape_bias_flag==True` is excluded from every rule below.\n\n")

    o.write("## Part 1 -- cliff-threshold sweep (precision/recall vs long-read IPA)\n\n")
    o.write("| threshold | n called | n true IPA | precision | recall | F1 |\n|---|---|---|---|---|---|\n")
    for s in sweep1:
        o.write(f"| {s['threshold']} | {s['n_called']} | {s['n_ipa']} | {cell(s['precision'])} | "
                f"{cell(s['recall'])} | {cell(s['f1'])} |\n")
    o.write("\n")
    usable_50 = [s for s in sweep1 if s["precision"] == s["precision"] and s["precision"] >= 0.5]
    usable_70 = [s for s in sweep1 if s["precision"] == s["precision"] and s["precision"] >= 0.7]
    if usable_50:
        s = usable_50[0]
        o.write(f"- **Precision>=0.5 first reached at threshold {s['threshold']}** "
                f"(precision={s['precision']:.3f}, recall={s['recall']:.3f}, n_called={s['n_called']}).\n")
    else:
        o.write("- **Precision never reaches 0.5 anywhere in this sweep, including at cliff_score>=0.999.**\n")
    if usable_70:
        s = usable_70[0]
        o.write(f"- **Precision>=0.7 first reached at threshold {s['threshold']}** "
                f"(precision={s['precision']:.3f}, recall={s['recall']:.3f}, n_called={s['n_called']}).\n\n")
    else:
        o.write("- **Precision never reaches 0.7 anywhere in this sweep.**\n\n")

    o.write("## Part 2 -- annotation-corroboration rules\n\n")
    o.write("| rule | n called | n true IPA | precision | recall | F1 |\n|---|---|---|---|---|---|\n")
    for s in sweep2:
        o.write(f"| {s['rule']} | {s['n_called']} | {s['n_ipa']} | {cell(s['precision'])} | "
                f"{cell(s['recall'])} | {cell(s['f1'])} |\n")
    o.write("\n")

    o.write("## Part 3 -- current tiered ipa_confidence, empirical precision per tier\n\n")
    o.write("| tier (as currently implemented) | n | n true IPA | precision |\n|---|---|---|---|\n")
    for t in tier_table:
        o.write(f"| {t['tier']} | {t['n']} | {t['n_ipa']} | {cell(t['precision'])} |\n")
    o.write("\n")

    o.write("## Part 3 -- recommended operating scheme\n\n")
    best_rule = max(sweep2, key=lambda s: (s["precision"] if s["precision"] == s["precision"] else -1))
    o.write(f"(Recommendation text below is data-driven from the tables above; see the numbers "
            f"themselves for the actual verdict -- this is an observation, not a committed change.)\n\n")
    o.write(f"Best single rule by precision among Part 2's candidates: **{best_rule['rule']}** "
            f"(precision={cell(best_rule['precision'])}, recall={cell(best_rule['recall'])}, "
            f"n={best_rule['n_called']}).\n\n")

    o.write("## Part 4 -- over-correction of IRratio_corrected under the OLD (current) rule\n\n")
    o.write(f"Current `ipa_flag` (cliff>=0.80, bias-excluded) fires on **{n_old_called}** "
            f"confident-adjudicable introns. Of those, **{n_old_overcorrected}** are actually "
            f"confident-non-IPA by long-read (i.e. the old rule over-corrected real retention/"
            f"non-IPA signal into a false IPA call) -- "
            f"{100 * n_old_overcorrected / n_old_called if n_old_called else float('nan'):.1f}% of "
            f"all old-rule IPA calls in the confident-adjudicable population. Of those "
            f"over-corrected introns, **{n_old_overcorrected_numerically_adjusted}** actually had "
            f"`IRratio_corrected < IRratio_classic` (i.e. a real numeric down-weighting happened, "
            f"not just a flag with no effect because `IRratio_classic` was already 0).\n\n")

print("wrote results/ipa_calibration.md", flush=True)
