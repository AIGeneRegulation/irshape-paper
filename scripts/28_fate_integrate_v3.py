#!/usr/bin/env python3
"""NMD label upgrade, part 4 (SLURM CPU, LOCAL FILES ONLY, NO NETWORK) --
re-integrate fate labels with the new K562 two-perturbation NMD label as the
PRIMARY NMD axis (was: HeLa combined-KD label, results/label_nmd.tsv). The
old HeLa label is kept as a secondary comparison column (nmd_sensitive_hela),
not dropped -- it remains the axis with an actual rescue arm, whereas the
K562 label is a same-line consistency label without a rescue control.

Joins on intron_id, same as script 22:
  - results/label_nmd_k562.tsv -> nmd_sensitive_k562           (PRIMARY, new)
  - results/label_nmd.tsv      -> nmd_sensitive (HeLa)         (secondary column)
  - results/label_translated.tsv -> translated (K562/HepG2 Ribo-seq)
  - results/label_fraction.tsv   -> nuclear_enriched / cyto_accessible (A549)

Fate booleans (now K562-NMD-driven):
  nuclear_detained = nuclear_enriched AND NOT nmd_sensitive_k562
  NMD_coupled      = cyto_accessible  AND nmd_sensitive_k562
  translated_flag  = translated AND NOT host_ncRNA

Writes results/fate_labels.tsv and results/fate_labels_summary.md (both
overwritten in place, matching the numbering convention established when
script 22 replaced the first-pass fate table).
"""
import os, sys, statistics
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"

def read_tsv(path):
    with open(path) as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            yield dict(zip(hdr, line.rstrip("\n").split("\t")))

nmd_k562 = {}
for r in read_tsv(f"{RES}/label_nmd_k562.tsv"):
    nmd_k562[r["intron_id"]] = (r["gene"], r["nmd_sensitive_k562"] == "True")

nmd_hela = {}
for r in read_tsv(f"{RES}/label_nmd.tsv"):
    nmd_hela[r["intron_id"]] = r["nmd_sensitive"] == "True"

transl = {}
for r in read_tsv(f"{RES}/label_translated.tsv"):
    transl[r["intron_id"]] = (r["gene"], r["translated"] == "True",
                               r["host_ncRNA"] == "True")

fraction = {}
for r in read_tsv(f"{RES}/label_fraction.tsv"):
    fraction[r["intron_id"]] = (r["gene"], r["nuclear_enriched"] == "True",
                                 r["cyto_accessible"] == "True")

print(f"axes loaded: nmd_k562={len(nmd_k562)} nmd_hela={len(nmd_hela)} "
      f"translated={len(transl)} fraction={len(fraction)}", flush=True)

overlap_nmd_fraction = set(nmd_k562) & set(fraction)
print(f"K562-NMD axis x fraction axis overlap: {len(overlap_nmd_fraction)} introns",
      flush=True)

all_iids = set(nmd_k562) | set(transl) | set(fraction)
rows = []
for iid in all_iids:
    gene = (nmd_k562.get(iid) or transl.get(iid) or fraction.get(iid))[0]
    has_nmd = iid in nmd_k562
    has_transl = iid in transl
    has_frac = iid in fraction
    axes_observable = sum([has_nmd, has_transl, has_frac])

    nmd_sensitive = nmd_k562[iid][1] if has_nmd else None
    nmd_sensitive_hela = nmd_hela.get(iid)   # secondary column, may be None
    translated, host_ncRNA = (transl[iid][1], transl[iid][2]) if has_transl else (None, None)
    nuclear_enriched, cyto_accessible = (fraction[iid][1], fraction[iid][2]) if has_frac else (None, None)

    multi_axis = axes_observable >= 2
    nuclear_detained = nmd_coupled = translated_flag = None
    if multi_axis:
        if has_frac and has_nmd:
            nuclear_detained = nuclear_enriched and not nmd_sensitive
            nmd_coupled = cyto_accessible and nmd_sensitive
        if has_transl:
            translated_flag = translated and not host_ncRNA

    rows.append((iid, gene, has_nmd, has_transl, has_frac, axes_observable, multi_axis,
                 nmd_sensitive, nmd_sensitive_hela, translated, host_ncRNA,
                 nuclear_enriched, cyto_accessible,
                 nuclear_detained, nmd_coupled, translated_flag))

def b2s(v):
    return "NA" if v is None else str(v)

with open(f"{RES}/fate_labels.tsv", "w") as o:
    o.write("intron_id\tgene\thas_nmd_axis\thas_transl_axis\thas_frac_axis\t"
            "axes_observable\tmulti_axis_supported\tnmd_sensitive\tnmd_sensitive_hela\t"
            "translated\thost_ncRNA\tnuclear_enriched\tcyto_accessible\tnuclear_detained\t"
            "nmd_coupled\ttranslated_flag\n")
    for (iid, gene, hn, ht, hf, ao, ma, ns, nsh, tr, hnc, ne, ca, nd, nc, tf) in sorted(
            rows, key=lambda r: (-r[5], r[0])):
        o.write(f"{iid}\t{gene}\t{hn}\t{ht}\t{hf}\t{ao}\t{ma}\t{b2s(ns)}\t{b2s(nsh)}\t"
                f"{b2s(tr)}\t{b2s(hnc)}\t{b2s(ne)}\t{b2s(ca)}\t{b2s(nd)}\t{b2s(nc)}\t{b2s(tf)}\n")
print(f"wrote {len(rows)} rows -> {RES}/fate_labels.tsv", flush=True)

# -----------------------------------------------------------------------
# summary stats
# -----------------------------------------------------------------------
n_total = len(rows)
n_axes = {1: 0, 2: 0, 3: 0}
for r in rows:
    n_axes[r[5]] += 1
n_multi = n_axes[2] + n_axes[3]
n_nd = sum(1 for r in rows if r[13] is True)
n_nc = sum(1 for r in rows if r[14] is True)
n_tr = sum(1 for r in rows if r[15] is True)
n_nd_and_nc = sum(1 for r in rows if r[13] is True and r[14] is True)
n_multilabel = sum(1 for r in rows if sum(x is True for x in (r[13], r[14], r[15])) >= 2)

OLD_NMD_COUPLED = 48  # from the HeLa-only pass (results/fate_labels_summary.md, prior run)

# K562-vs-HeLa NMD label concordance (two independent NMD perturbation sources)
overlap_k_h = [(r[7], r[8]) for r in rows if r[7] is not None and r[8] is not None]
n_overlap_k_h = len(overlap_k_h)
if n_overlap_k_h >= 4:
    table = [[0, 0], [0, 0]]
    for k, h in overlap_k_h:
        table[0 if k else 1][0 if h else 1] += 1
    odds_kh, p_kh = fisher_exact(table)
    rate_k_sens_h_sens = table[0][0] / sum(table[0]) if sum(table[0]) else float("nan")
    rate_k_nonsens_h_sens = table[1][0] / sum(table[1]) if sum(table[1]) else float("nan")
else:
    odds_kh, p_kh, rate_k_sens_h_sens, rate_k_nonsens_h_sens = (float("nan"),) * 4

# K562 NMD-sensitive vs K562/HepG2 Ribo-seq translation axis (SAME line now)
transl_flank = {r["intron_id"]: float(r["rpf_flank"])
                for r in read_tsv(f"{RES}/label_translated.tsv")
                if r["high_conf"] == "True"}
overlap_nt = sorted(set(nmd_k562) & set(transl_flank))
sens_flank = [transl_flank[i] for i in overlap_nt if nmd_k562[i][1]]
nonsens_flank = [transl_flank[i] for i in overlap_nt if not nmd_k562[i][1]]
if len(sens_flank) >= 2 and len(nonsens_flank) >= 2:
    _, p_nt = mannwhitneyu(sens_flank, nonsens_flank, alternative="less")
    med_sens_nt = statistics.median(sens_flank)
    med_nonsens_nt = statistics.median(nonsens_flank)
else:
    p_nt, med_sens_nt, med_nonsens_nt = float("nan"), float("nan"), float("nan")

with open(f"{RES}/fate_labels_summary.md", "w") as o:
    o.write("# NMD label upgrade — K562 two-perturbation (UPF1+UPF2) NMD label "
            "replaces HeLa-only axis\n\n")
    o.write(f"- {n_total} introns with >=1 observable axis.\n")
    o.write(f"- Axis sizes: NMD(K562, primary)={len(nmd_k562)}, "
            f"NMD(HeLa, secondary)={len(nmd_hela)}, translated={len(transl)}, "
            f"fraction={len(fraction)}.\n")
    o.write(f"- **NMD(K562) x fraction overlap: {len(overlap_nmd_fraction)} introns** "
            f"(gates whether NMD_coupled can populate).\n\n")

    o.write("## Axis coverage\n\n")
    o.write("| axes observable | n introns |\n|---|---|\n")
    for k in (1, 2, 3):
        o.write(f"| {k} | {n_axes[k]} |\n")
    o.write(f"\nMulti-axis-supported (>=2 axes): **{n_multi}**\n\n")

    o.write("## Fate class counts (among multi-axis-supported introns)\n\n")
    o.write("| class | n | prior (HeLa-only) |\n|---|---|---|\n")
    o.write(f"| nuclear_detained (nuclear-enriched AND NOT NMD-sensitive) | {n_nd} | 65537 |\n")
    o.write(f"| NMD_coupled (cytoplasmic-accessible AND NMD-sensitive) | {n_nc} | {OLD_NMD_COUPLED} |\n")
    o.write(f"| translated (ribosome-occupied, high-conf, NOT ncRNA-host) | {n_tr} | 2966 |\n\n")
    o.write(f"- **New NMD_coupled count: {n_nc} vs the old {OLD_NMD_COUPLED}** "
            f"(HeLa-only axis).\n")
    o.write(f"- nuclear_detained AND NMD_coupled simultaneously: {n_nd_and_nc} "
            f"(should be 0 by construction).\n")
    o.write(f"- introns carrying >=2 of the 3 fate flags at once: {n_multilabel}.\n\n")

    o.write("## K562 vs HeLa NMD-label concordance (two independent NMD sources)\n\n")
    o.write(f"Overlap (both axes observed): **{n_overlap_k_h} introns**.\n\n")
    if n_overlap_k_h >= 4:
        o.write(f"- HeLa-sensitive rate | K562-sensitive: {rate_k_sens_h_sens:.4f}\n")
        o.write(f"- HeLa-sensitive rate | K562-non-sensitive: {rate_k_nonsens_h_sens:.4f}\n")
        o.write(f"- Fisher exact p = {p_kh:.3g}, odds ratio = {odds_kh:.2f}\n\n")
    else:
        o.write(f"- Overlap too small (n={n_overlap_k_h}) for a meaningful statistic.\n\n")

    o.write("## K562 NMD-sensitive introns vs K562/HepG2 translation axis "
            "(now SAME line as NMD)\n\n")
    o.write(f"Overlap: **{len(overlap_nt)} introns** "
            f"({sum(1 for i in overlap_nt if nmd_k562[i][1])} nmd_sensitive).\n\n")
    if len(sens_flank) >= 2 and len(nonsens_flank) >= 2:
        o.write(f"- Median flanking-exon RPF, nmd_sensitive introns: {med_sens_nt:.3f}\n")
        o.write(f"- Median flanking-exon RPF, non-sensitive introns: {med_nonsens_nt:.3f}\n")
        o.write(f"- Mann-Whitney U (one-sided, sensitive < non-sensitive) p = {p_nt:.3g}\n\n")
    else:
        o.write(f"- Overlap too small (n={len(overlap_nt)}) for a meaningful statistic.\n\n")

    o.write("## Axis provenance\n\n")
    o.write("- NMD (primary): K562, UPF1 shRNA-KD (ENCSR251ABP vs ctrl ENCSR174OYC) AND "
            "UPF2 shRNA-KD (ENCSR810FHY vs ctrl ENCSR438MDN) consistency label -- "
            "recount3-SRA SRP013565, genome-wide universe, 2 reps/arm, "
            "Cliff's delta=+1.0 full-separation in BOTH perturbations required.\n")
    o.write("- NMD (secondary): HeLa combined SMG6+SMG7 knockdown + matched rescue "
            "(GSE86148/SRP083135), genome-wide universe, FDR-controlled.\n")
    o.write("- translated: K562/HepG2 Ribo-seq (GSE129061), genome-wide universe, "
            "periodicity-gated, snoRNA/miRNA-host excluded.\n")
    o.write("- fraction: A549 nucleus vs cytosol (SRP013565), genome-wide universe.\n")

print(f"wrote {RES}/fate_labels_summary.md", flush=True)
print(f"\ntotal={n_total} multi_axis={n_multi} nuclear_detained={n_nd} "
      f"nmd_coupled={n_nc} (was {OLD_NMD_COUPLED}) translated={n_tr} "
      f"nmd_k562_x_fraction_overlap={len(overlap_nmd_fraction)} "
      f"k562_vs_hela_overlap={n_overlap_k_h}", flush=True)
