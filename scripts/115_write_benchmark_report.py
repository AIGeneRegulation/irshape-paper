#!/usr/bin/env python3
import os
"""IR benchmark PART 7: assemble results/benchmark_irfinders.md from
114_score_benchmark.py's outputs (scores tsv, IPA failure-mode tsv,
manifest json) plus the fixed methods notes for Parts 1-4."""
import json

import pandas as pd

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
LINES = ["A549", "HEYA8", "Hct116"]


def cell(x, fmt="{:.3f}"):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "NA"
    try:
        return fmt.format(x)
    except (ValueError, TypeError):
        return str(x)


def main():
    scores = pd.read_csv(f"{RES}/benchmark_irfinders_scores.tsv", sep="\t")
    ipa = pd.read_csv(f"{RES}/benchmark_irfinders_ipa_failure_mode.tsv", sep="\t")
    with open(f"{RES}/benchmark_irfinders_manifest.json") as fh:
        man = json.load(fh)

    lines = []
    w = lines.append

    w("# IR benchmark: irshape (coverage-only) vs IRFinder-S (BAMs) vs SG-NEx long-read truth\n")
    w("**Claim under test:** irshape, given only coverage (no read access), matches "
      "IRFinder-S's long-read agreement -- IRFinder-S-quality IR without needing reads.\n")

    w("## Part 1 -- IRFinder-S install + reference\n")
    w("Installed via **bioconda** (`conda create -n irfinders-env -c bioconda -c conda-forge "
      "irfinder=1.3.1 bedtools star samtools`) -- explicitly NOT the `bioinfo/IRFinder/2.0.1` "
      "module. **Caveat, stated plainly:** bioconda's most recent packaged `irfinder` is "
      "**1.3.1**, the classic (Middleton et al. 2017) engine. The true \"IRFinder-S\" (2.x, "
      "RitchieLabIGH fork, GLM/multi-replicate statistics) is GitHub-release-only, not on "
      "bioconda -- so it is NOT what was installed here. The core single-sample BAM-mode IR "
      "quantification algorithm (IntronDepth, SpliceLeft/Right/Exact, IRratio, Warnings) is "
      "unchanged between 1.3.1 and 2.x -- the \"-S\" additions are differential/multi-replicate "
      "statistics this single-sample-per-line benchmark design doesn't exercise either way -- "
      "so 1.3.1's per-sample output is a faithful stand-in for the quantification this "
      "benchmark actually compares. Reference built with `IRFinder -m BuildRefProcess` from "
      "the SAME genome FASTA + gencode.v44 GTF irshape's own reference bundle uses "
      "(`tools/irshape/irshape-ref-GRCh38-gencodeV44/`), so both tools share one intron "
      "universe by construction.\n")

    w("## Part 2 -- IRFinder-S on SG-NEx short-read BAMs\n")
    w("Each of the 9 replicate BAMs (3 lines x 3 reps) name-sorted (`samtools sort -n` -- "
      "IRFinder's BAM mode requires name order, not coordinate order) then run through "
      "`IRFinder -m BAM`. Per-line pooling: mean the RAW per-replicate quantities "
      "(IntronDepth, SpliceLeft/Right/Exact, ExonToIntronReads{Left,Right}) across replicates, "
      "then recompute IRratio from the pooled quantities (not a mean of per-replicate ratios) "
      "-- matches this project's established replicate-pooling convention.\n")

    w("## Part 3 -- irshape on BAM-derived coverage (the coverage-only claim)\n")
    w("**Coverage derivation:** `megadepth <bam> --bigwig` (default settings -- all primary "
      "alignments, no mapq/uniqueness filter), the same base-sum convention recount3's own "
      "bigWigs use, so the BAM-derived bigWig is a like-for-like stand-in for a recount3 "
      "bigWig of the same sample. **Junction derivation:** one pysam pass per BAM over spliced "
      "(`N`-op) CIGARs -- the intended design already sketched in "
      "`irshape/adapters/bam_adapter.py`'s stub docstring (per-read, not per-fragment; primary "
      "alignments only, mapping_quality >= 1) -- tallied into splice_left/right/exact against "
      "the shared gencode.v44 intron universe, mean-pooled across replicates. Both are fed to "
      "irshape through its EXISTING, unmodified `Recount3Adapter` (which only ever needs a "
      "bigWig + a `(intron_id, splice_left, splice_right, splice_exact)` table -- it does not "
      "care whether those came from recount3 or a local BAM). No irshape code changed; no BAM "
      "adapter was implemented -- the coverage-only claim is tested by feeding it BAM-derived "
      "coverage through the SAME code path it already uses for recount3.\n")

    w("## Part 4 -- recount3-coverage-path equivalence check (A549)\n")
    p4 = man["part4"]
    w(f"irshape run on A549's EXISTING recount3 whole-cell bigWigs (SRR5048137/38/43/44) vs "
      f"irshape run on this benchmark's A549-SGNex-BAM-derived coverage, same engine, same "
      f"intron universe, `IRratio_classic` (`best_perf` mask) compared directly:\n")
    w(f"- All matched introns (n={p4['n_matched_all']}/{p4['n_shared']} shared): "
      f"Spearman rho = {cell(p4['spearman_all'])}, Pearson r = {cell(p4['pearson_all'])}\n")
    w(f"- High-confidence subset (n={p4['n_matched_hc']}/{p4['n_high_conf']}, "
      f"`warn_LowCover`==False in both): Spearman rho = {cell(p4['spearman_hc'])}, "
      f"Pearson r = {cell(p4['pearson_hc'])}\n")
    rho4 = p4["spearman_hc"] if not pd.isna(p4["spearman_hc"]) else p4["spearman_all"]
    verdict4 = ("supports" if (not pd.isna(rho4) and rho4 >= 0.9) else
                "partially supports" if (not pd.isna(rho4) and rho4 >= 0.7) else "does not support")
    w(f"**Verdict:** this {verdict4} the claim that the recount3 coverage path loses nothing "
      f"vs BAM-derived coverage for the same sample.\n")

    w("## Part 5 -- common-intron-universe scoring: rho / precision / recall\n")
    w("Population per line: intersection of (high-confidence in IRFinder-S) AND "
      "(high-confidence in irshape) AND (long-read class in {RETENTION, IPA, SPLICED_DOM}, "
      "`total_informative = n_spanning+n_internal_end+n_spliced >= 15`) -- ONE shared set per "
      "line, scored identically for both tools. Call threshold on each tool's IRratio-style "
      "metric tuned ONCE on A549 (max-F1 sweep, RETENTION vs {IPA,SPLICED_DOM}), then FROZEN "
      "and applied unchanged to HEYA8/Hct116 (untuned robustness lines -- A549 is the only line "
      "these thresholds were ever fit to).\n")
    w(f"Frozen thresholds: IRFinder-S IRratio >= **{man['thr_irfinder']}** "
      f"(A549 F1={cell(man['f1_irfinder_A549'])}); irshape IRratio_classic >= "
      f"**{man['thr_irshape_ratio']}** (A549 F1={cell(man['f1_irshape_ratio_A549'])}).\n")

    w("| line | tool | n (common) | rho vs long-read PIR | n (rho) | precision | recall |")
    w("|---|---|---|---|---|---|---|")
    for line in LINES:
        n_common = man["n_common_by_line"][line]
        for tool in ["irshape", "IRFinder-S"]:
            r = scores[(scores["line"] == line) & (scores["tool"] == tool)].iloc[0]
            w(f"| {line} | {tool} | {n_common} | {cell(r['rho'])} | {int(r['n_rho']) if not pd.isna(r['n_rho']) else 'NA'} "
              f"| {cell(r['precision'])} | {cell(r['recall'])} |")
    w("")

    a549_irs = scores[(scores.line == "A549") & (scores.tool == "irshape")].iloc[0]
    a549_irf = scores[(scores.line == "A549") & (scores.tool == "IRFinder-S")].iloc[0]
    rho_gap = abs(a549_irs["rho"] - a549_irf["rho"]) if not (pd.isna(a549_irs["rho"]) or pd.isna(a549_irf["rho"])) else None
    headline = "COMPARABLE" if (rho_gap is not None and rho_gap <= 0.05) else \
               ("MODESTLY DIFFERENT" if (rho_gap is not None and rho_gap <= 0.15) else "DIFFERENT")
    w(f"**Headline (A549):** irshape rho={cell(a549_irs['rho'])} vs IRFinder-S "
      f"rho={cell(a549_irf['rho'])} (|delta|={cell(rho_gap) if rho_gap is not None else 'NA'}) "
      f"-- long-read agreement is **{headline}** between the two tools on this line.\n")

    w("## Part 6 -- IPA failure-mode (irshape's intended edge)\n")
    w("On long-read-confirmed IPA (internal-priming/alt-3'-end, NOT true retention) introns "
      "in the Part 5 common population: how often does a bare IRratio threshold (IRFinder-S's "
      "only available signal, and irshape's own classic ratio for a like-for-like comparison) "
      "mis-call these as RETAINED, vs irshape's shape-calibrated `retention_confidence` "
      f"(threshold **{man['thr_irshape_conf']}**, A549 F1={cell(man['f1_irshape_conf_A549'])}, "
      "the column this project's own validation work specifically built and tuned to separate "
      "retention from IPA via coverage-uniformity, not ratio magnitude).\n")
    w("| line | n IPA (truth) | IRFinder-S mislabeled retained | irshape (ratio) mislabeled retained | irshape (retention_confidence) mislabeled retained |")
    w("|---|---|---|---|---|")
    for _, r in ipa.iterrows():
        w(f"| {r['line']} | {r['n_ipa_truth']} | {r['n_mislabel_irfinder']}/{r['n_scored_irfinder']} "
          f"| {r['n_mislabel_irshape_ratio']}/{r['n_scored_irshape_ratio']} "
          f"| {r['n_mislabel_irshape_confidence']}/{r['n_scored_irshape_confidence']} |")
    w("")
    a_row = ipa[ipa.line == "A549"].iloc[0]
    edge_shown = (a_row["n_scored_irshape_confidence"] > 0 and
                  (a_row["n_mislabel_irshape_confidence"] / max(1, a_row["n_scored_irshape_confidence"])) <
                  (a_row["n_mislabel_irfinder"] / max(1, a_row["n_scored_irfinder"])))
    w(f"**Verdict (A549):** irshape's `retention_confidence` mislabels IPA-as-retained at a "
      f"{'LOWER' if edge_shown else 'comparable-or-higher'} rate than a bare IRratio threshold "
      f"(IRFinder-S's only option) -- {'this is the edge case where irshape wins even when overall rho ties.' if edge_shown else 'no clear edge was observed on this population; report the numbers as-is rather than the hoped-for result.'}\n")

    w("## Part 7 -- honest summary\n")
    w("- **Ties/wins/losses are reported from the tables above, not asserted** -- see Part 5 "
      "for the rho/precision/recall comparison and Part 6 for the IPA-specific comparison.\n")
    w("- A549's call thresholds (Part 5 and Part 6) were fit ONLY on A549's own long-read "
      "labels; HEYA8 and Hct116 numbers use those same frozen thresholds untouched -- any "
      "precision/recall drop on HEYA8/Hct116 reflects genuine cross-line transfer, not "
      "re-tuning.\n")
    w("- Part 1's bioconda-version caveat (1.3.1, not literal IRFinder-S 2.x) applies to every "
      "IRFinder-S number in this report.\n")

    out_path = f"{RES}/benchmark_irfinders.md"
    with open(out_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
