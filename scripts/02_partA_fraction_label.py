#!/usr/bin/env python3
"""PART A — nuclear/cytoplasmic fate-label source.

A1: inventory subcellular-fraction RNA-seq in snaptron's ENCODE compilation.
A2: usability spot-check — compute the (coverage-based) short-read IRratio for a
    curated panel (CLK1 intron4 + literature detained/retained-IR vs AS-NMD genes)
    in A549 NUCLEUS vs CYTOSOL, using recount3 A549 fraction bigWigs (SRP013565)
    + snaptron srav3h junctions. Check detained introns are higher in nucleus.

Login-node only (snaptron + recount3 S3 + megadepth). Writes results/partA_*.
"""
import os, sys, statistics
sys.path.insert(0, os.path.dirname(__file__))
import irlib

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
TMP = f"{ROOT}/data/processed"
META = f"{ROOT}/data/external/encode1159_samples.tsv"
os.makedirs(RES, exist_ok=True)

# ---- curated panel (gene -> class). Coordinate-verified intron extraction below.
# 'detained' = nuclear-retained / detained introns (Boutz&Sharp 2015; Ninomiya 2011;
#              SR/RBP autoregulatory intron retention).
# 'nmd'      = AS-NMD / PTC-introducing unproductive splicing genes.
PANEL = {
    "CLK1": "detained", "CLK4": "detained", "ARGLU1": "detained", "SF3B1": "detained",
    "SRSF7": "detained", "EIF4A2": "detained", "LUC7L3": "detained", "MFAP1": "detained",
    "RBM39": "detained", "ZRANB2": "detained", "HNRNPDL": "detained", "SETD2": "detained",
    "SRSF2": "nmd", "SRSF3": "nmd", "SRSF6": "nmd", "TRA2B": "nmd", "HNRNPL": "nmd",
    "PTBP1": "nmd", "SMG5": "nmd", "TARDBP": "nmd", "HNRNPA2B1": "nmd", "RPS9": "nmd",
}
CLK1_I4 = (200859747, 200860124)   # verified positive control

# ============================ A1: fraction inventory =======================
print("=== A1: subcellular-fraction inventory (encode1159) ===")
inv = []
with open(META) as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        frac = f[ci["Biosample subcellular fraction term name"]]
        if frac in ("nucleus", "cytosol"):
            inv.append((f[ci["Biosample term name"]], frac,
                        f[ci["Experiment accession"]], f[ci["Assay"]],
                        f[ci["auc"]], f[ci["junction_coverage"]]))
inv_path = f"{RES}/partA_fraction_label.tsv"
with open(inv_path, "w") as o:
    o.write("section\tcell_line\tfraction\texperiment\tassay\tauc\tjunction_coverage\n")
    for r in sorted(inv):
        o.write("fraction_inventory\t" + "\t".join(r) + "\n")
# cell lines with BOTH fractions
fr_by_cl = {}
for cl, frac, *_ in inv:
    fr_by_cl.setdefault(cl, set()).add(frac)
both = sorted([cl for cl, s in fr_by_cl.items() if {"nucleus", "cytosol"} <= s])
print(f"  fraction samples: {len(inv)}; cell lines with BOTH fractions: {both}")

# ============================ A2: spot-check ===============================
print("\n=== A2: building intron panel & masking ===")
introns_by_gene = irlib.transcript_introns(want_genes=set(PANEL))
spans = irlib.gene_spans(want_genes=set(PANEL))
exidx = irlib.exon_index()

# assemble intron list with stable ids
intron_rows = []   # (iid, gene, cls, chrom, istart, iend, strand, idx)
for gene, ints in introns_by_gene.items():
    cls = PANEL[gene]
    for (chrom, istart, iend, strand, idx) in ints:
        iid = f"{gene}:i{idx}:{istart}-{iend}"
        intron_rows.append((iid, gene, cls, chrom, istart, iend, strand, idx))
print(f"  panel genes resolved: {len(introns_by_gene)}/{len(PANEL)}; introns: {len(intron_rows)}")
# verify CLK1 intron4 present in panel
clk1_ok = any(g == "CLK1" and (s, e) == CLK1_I4 for _, g, _, _, s, e, _, _ in intron_rows)
print(f"  CLK1 intron4 {CLK1_I4} present in extracted panel: {clk1_ok}")

bed = f"{TMP}/partA_panel_masked.bed"
sub = irlib.write_masked_bed(
    [(r[0], r[3], r[4], r[5], spans[r[1]][4]) for r in intron_rows], exidx, bed)

# coverage: ONE megadepth pass per bigWig, then aggregate per intron
print("\n=== A2: megadepth coverage over A549 fraction bigWigs ===")
cov = {}   # fraction -> {iid: mean_cov}
for frac in ("nucleus", "cytosol"):
    per_srr = []
    for srr in irlib.A549[frac]["srr"]:
        cm = irlib.megadepth_mean(irlib.bw_url(srr), bed)
        per_srr.append(irlib.aggregate_cov(sub, cm))
        print(f"  {frac} {srr}: {len(cm)} intervals measured")
    cov[frac] = {iid: statistics.mean([d[iid] for d in per_srr if iid in d and d[iid] == d[iid]] or [float('nan')])
                 for iid in sub}

# junctions: per-gene snaptron srav3h query, then exact lookup
print("\n=== A2: snaptron srav3h junctions (per gene) ===")
jdepth = {"nucleus": {}, "cytosol": {}}
for gene, (chrom, gs, ge, strand, gid) in spans.items():
    rj = irlib.snaptron_region("srav3h", chrom, gs, ge)
    for (iid, g, cls, c, istart, iend, st, idx) in intron_rows:
        if g != gene:
            continue
        for frac in ("nucleus", "cytosol"):
            jdepth[frac][iid] = irlib.junction_depth(rj, istart, iend, irlib.A549[frac]["rail"])

# IRratio
def irratio(c, j):
    if c != c:  # nan
        return float("nan")
    return c / (c + j) if (c + j) > 0 else 0.0

with open(inv_path, "a") as o:
    o.write("\nsection\tgene\tclass\tintron\tnuc_cov\tnuc_jnc\tnuc_IRratio\tcyt_cov\tcyt_jnc\tcyt_IRratio\tnuc_minus_cyt\n")
    per_intron = []
    for (iid, gene, cls, chrom, istart, iend, strand, idx) in intron_rows:
        if iid not in cov["nucleus"] or iid not in cov["cytosol"]:
            continue   # intron fully overlapped by other exons -> no maskable positions
        nc, cc = cov["nucleus"][iid], cov["cytosol"][iid]
        nj, cj = jdepth["nucleus"][iid], jdepth["cytosol"][iid]
        irn, irc = irratio(nc, nj), irratio(cc, cj)
        if irn != irn or irc != irc:
            continue
        d = irn - irc
        per_intron.append((iid, gene, cls, irn, irc, d, nc, nj, cc, cj))
        o.write(f"irratio\t{gene}\t{cls}\t{iid}\t{nc:.2f}\t{nj:.1f}\t{irn:.3f}\t"
                f"{cc:.2f}\t{cj:.1f}\t{irc:.3f}\t{d:+.3f}\n")

# per gene: representative intron = max mean IRratio (independent of nuc/cyt direction)
rep = {}
for (iid, gene, cls, irn, irc, d, *_ ) in per_intron:
    score = (irn + irc) / 2
    if gene not in rep or score > rep[gene][0]:
        rep[gene] = (score, cls, iid, irn, irc, d)

det = [v for v in rep.values() if v[1] == "detained"]
nmd = [v for v in rep.values() if v[1] == "nmd"]
def med(xs): return statistics.median(xs) if xs else float("nan")
det_enr = med([v[5] for v in det]); nmd_enr = med([v[5] for v in nmd])

# CLK1 i4 specific
clk1 = next(((irn, irc, d) for (iid, g, cls, irn, irc, d, *_) in per_intron
             if g == "CLK1" and f"{CLK1_I4[0]}-{CLK1_I4[1]}" in iid), None)

print("\n=== A2 RESULT ===")
print(f"  representative introns: detained n={len(det)}, nmd n={len(nmd)}")
print(f"  median (nuc-cyt) IRratio  detained={det_enr:+.3f}  nmd={nmd_enr:+.3f}")
if clk1:
    print(f"  CLK1 intron4: nuc IRratio={clk1[0]:.3f}  cyt IRratio={clk1[1]:.3f}  nuc-cyt={clk1[2]:+.3f}")
det_pos = sum(1 for v in det if v[5] > 0)
print(f"  detained introns nuclear-enriched (nuc>cyt): {det_pos}/{len(det)}")

# markdown report
with open(f"{RES}/partA_fraction_label.md", "w") as o:
    o.write("# Part A — nuclear/cytoplasmic fate-label source\n\n")
    o.write("## A1. Fraction inventory (snaptron `encode1159`)\n\n")
    o.write(f"- {len(inv)} subcellular-fraction RNA-seq samples (nucleus/cytosol).\n")
    o.write(f"- Cell lines with BOTH fractions: {', '.join(both)}.\n")
    o.write("- recount3 S3 has NO encode source; encode1159 merged bigWigs exist only for "
            "K562/HepG2 RBP-KD. Fraction coverage is obtained instead from recount3 **SRA** "
            "(A549 fractions = SRP013565), with junctions from snaptron `srav3h` (rail-matched).\n\n")
    o.write("## A2. Usability spot-check (A549 nucleus vs cytosol)\n\n")
    o.write(f"- Panel: {len(introns_by_gene)} genes, {len(per_intron)} introns scored "
            f"(detained/retained-IR vs AS-NMD). CLK1 intron4 control present: {clk1_ok}.\n")
    if clk1:
        o.write(f"- **CLK1 intron4**: nucleus IRratio={clk1[0]:.3f}, cytosol={clk1[1]:.3f}, "
                f"nuc−cyt={clk1[2]:+.3f}.\n")
    o.write(f"- Median (nuc−cyt) IRratio: detained={det_enr:+.3f}, nmd={nmd_enr:+.3f}.\n")
    o.write(f"- Detained introns nuclear-enriched: {det_pos}/{len(det)}.\n\n")
    o.write("Coverage numerator = mean (megadepth `--op mean`) over MASKED intronic positions "
            "(intron minus any overlapping gencode.v44 exon); denominator adds snaptron spliced-"
            "junction depth. Note: mean used (megadepth has no median op).\n")

print("\nwrote:", inv_path, "and partA_fraction_label.md")
