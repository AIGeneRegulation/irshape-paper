#!/usr/bin/env python3
"""STAGE 2 (SLURM CPU, NO NETWORK) — Part B pool diagnostic compute.

Reads ONLY local Stage-1 tables (data/processed/partB_diag/) + partB_longread_pir.tsv.
Computes short-read IRratio in 3 pools (whole-cell, cytosol, nucleus), correlates
against dRNA PIR (all + high-conf), and writes the 3x2 matrix to
results/partB_pool_diagnostic.md. No megadepth, no snaptron, no downloads here.

IRratio(intron,pool) = masked-intron coverage / (that + spliced-junction depth).
  coverage: length-weighted MEAN over masked intronic sub-intervals (megadepth remote
  bigWig gives per-interval mean; there is no median op -> mean, matching Part B's
  rho~0.247 anchor), averaged across the pool's bigWigs.
  junction depth: mean over the pool's snaptron rails.
"""
import os, sys, statistics
import numpy as np
from scipy.stats import spearmanr

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
DIAG = f"{ROOT}/data/processed/partB_diag"
CLK1_I4 = "200859747-200860124"

POOLS = {
    "whole-cell": {"srr": ["SRR5048137", "SRR5048138", "SRR5048143", "SRR5048144"],
                   "rail": ["988027", "988045", "988220", "988238"]},
    "cytosol":    {"srr": ["SRR5048137", "SRR5048138"], "rail": ["988027", "988045"]},
    "nucleus":    {"srr": ["SRR5048143", "SRR5048144"], "rail": ["988220", "988238"]},
}
INFORM_MIN = 20     # >= informative dRNA reads (retained+spliced)
FLANK_MIN = 10      # >= pool flanking-exon coverage -> adequate short-read depth

def read_tsv(path):
    with open(path) as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            yield dict(zip(hdr, line.rstrip("\n").split("\t")))

# ---- target map: coords -> list of (type, intron) ----
tmap = {}
for r in read_tsv(f"{DIAG}/target_map.tsv"):
    key = (r["chrom"], int(r["start"]), int(r["end"]))
    tmap.setdefault(key, []).append((r["type"], r["intron"]))

# ---- per-srr coverage keyed by coords ----
cov_srr = {}
for srr in ["SRR5048137", "SRR5048138", "SRR5048143", "SRR5048144"]:
    d = {}
    for r in read_tsv(f"{DIAG}/cov_{srr}.tsv"):
        d[(r["chrom"], int(r["start"]), int(r["end"]))] = float(r["mean"])
    cov_srr[srr] = d

# ---- accumulate per-intron: for each srr, length-weighted mean over I and over F ----
# build intron -> {srr: (Inum,Iden,Fnum,Fden)}
acc = {}
for key, entries in tmap.items():
    chrom, bs, be = key
    ln = be - bs
    for (typ, iid) in entries:
        a = acc.setdefault(iid, {s: [0.0, 0.0, 0.0, 0.0] for s in cov_srr})
        for srr, d in cov_srr.items():
            c = d.get(key)
            if c is None:
                continue
            if typ == "I":
                a[srr][0] += c * ln; a[srr][1] += ln
            else:
                a[srr][2] += c * ln; a[srr][3] += ln

def srr_intron_cov(iid, srr):
    v = acc.get(iid, {}).get(srr)
    if not v or v[1] == 0:
        return float("nan")
    return v[0] / v[1]

def srr_flank_cov(iid, srr):
    v = acc.get(iid, {}).get(srr)
    if not v or v[3] == 0:
        return float("nan")
    return v[2] / v[3]

# ---- junctions per intron per rail ----
jnc = {}
for r in read_tsv(f"{DIAG}/junctions.tsv"):
    jnc[r["intron"]] = {k[4:]: float(v) for k, v in r.items() if k.startswith("jnc_")}

# ---- long-read PIR + informative reads ----
pir = {}; inform = {}
for r in read_tsv(f"{RES}/partB_longread_pir.tsv"):
    pir[r["intron"]] = float(r["PIR"])
    inform[r["intron"]] = int(r["retained"]) + int(r["spliced"])

# ---- per-pool IRratio + flank depth ----
def pool_metrics(iid, pool):
    srrs = POOLS[pool]["srr"]; rails = POOLS[pool]["rail"]
    icovs = [srr_intron_cov(iid, s) for s in srrs]
    icovs = [c for c in icovs if c == c]
    fcovs = [srr_flank_cov(iid, s) for s in srrs]
    fcovs = [c for c in fcovs if c == c]
    if not icovs:
        return None
    cov = statistics.mean(icovs)
    flank = statistics.mean(fcovs) if fcovs else 0.0
    jj = jnc.get(iid, {})
    jdepth = statistics.mean([jj.get(r, 0.0) for r in rails]) if rails else 0.0
    ir = cov / (cov + jdepth) if (cov + jdepth) > 0 else 0.0
    return ir, flank, jdepth, cov

def spearman_report(pool, high_conf):
    xs, ys, iids = [], [], []
    for iid in pir:
        if iid not in acc:
            continue
        m = pool_metrics(iid, pool)
        if m is None:
            continue
        ir, flank, jdepth, cov = m
        if high_conf and not (inform.get(iid, 0) >= INFORM_MIN and flank >= FLANK_MIN):
            continue
        xs.append(ir); ys.append(pir[iid]); iids.append(iid)
    if len(xs) < 5:
        return (float("nan"), len(xs), None)
    rho, p = spearmanr(np.array(xs), np.array(ys))
    # CLK1 i4 percentile within this set
    clk1 = None
    for k, iid in enumerate(iids):
        if iid.startswith("CLK1") and CLK1_I4 in iid:
            x = np.array(xs); y = np.array(ys)
            clk1 = (xs[k], (np.sum(x <= xs[k]) / len(x)) * 100,
                    ys[k], (np.sum(y <= ys[k]) / len(y)) * 100)
            break
    return (rho, len(xs), clk1)

matrix = {}
for pool in POOLS:
    matrix[pool] = {"all": spearman_report(pool, False),
                    "high": spearman_report(pool, True)}

# ---- library table ----
librows = list(read_tsv(f"{DIAG}/library_type.tsv"))
hct_note = open(f"{DIAG}/hct116_heya8_note.txt").read().strip() if os.path.exists(f"{DIAG}/hct116_heya8_note.txt") else "n/a"

# ---- write report ----
def cell(t):
    rho, n, clk1 = t
    return f"rho={rho:.3f} (n={n})" if rho == rho else f"n/a (n={n})"

with open(f"{RES}/partB_pool_diagnostic.md", "w") as o:
    o.write("# Part B pool diagnostic — dRNA PIR vs short-read IRratio by pool\n\n")
    o.write("## Mask status\n\n")
    o.write("- Short-read IRratio here uses the **CORRECTED** Part A mask (subtracts only "
            "OTHER-gene exons; keeps same-gene alternative-isoform exons).\n")
    o.write("- Part B's original 2,604-intron short-read table **also used the corrected mask** "
            "(it was produced after the mask fix; CLK1 intron4 is present there with real "
            "coverage, which the over-aggressive mask would have dropped). So rho=0.247 is NOT "
            "a masking artifact.\n\n")
    o.write("## 3x2 Spearman matrix (dRNA PIR vs short-read IRratio)\n\n")
    o.write("| pool | all common introns | high-conf subset |\n|---|---|---|\n")
    for pool in ["whole-cell", "cytosol", "nucleus"]:
        o.write(f"| {pool} | {cell(matrix[pool]['all'])} | {cell(matrix[pool]['high'])} |\n")
    o.write(f"\nHigh-conf = informative dRNA reads (retained+spliced) >= {INFORM_MIN} "
            f"AND pool flanking-exon coverage >= {FLANK_MIN}.\n\n")
    o.write("### CLK1 intron4 position (value, percentile within set)\n\n")
    o.write("| pool | subset | short-read IRratio (pct) | dRNA PIR (pct) |\n|---|---|---|---|\n")
    for pool in ["whole-cell", "cytosol", "nucleus"]:
        for sub in ["all", "high"]:
            c = matrix[pool][sub][2]
            if c:
                o.write(f"| {pool} | {sub} | {c[0]:.3f} ({c[1]:.1f}) | {c[2]:.3f} ({c[3]:.1f}) |\n")
            else:
                o.write(f"| {pool} | {sub} | n/a | n/a |\n")
    o.write("\n## Library type per sample\n\n")
    o.write("| SRR | fraction | library_source | library_selection | library_strategy |\n|---|---|---|---|---|\n")
    for r in librows:
        o.write(f"| {r['srr']} | {r['fraction']} | {r['library_source']} | "
                f"{r['library_selection']} | {r['library_strategy']} |\n")
    o.write("\n(whole-cell pool = all four fraction samples combined, per the Part B config.)\n\n")
    o.write("## Hct116 / HEYA8 availability in srav3h\n\n```\n" + hct_note + "\n```\n")

print("=== 3x2 matrix ===")
for pool in ["whole-cell", "cytosol", "nucleus"]:
    print(f"{pool:12s} all={cell(matrix[pool]['all'])}  high={cell(matrix[pool]['high'])}")
print("wrote results/partB_pool_diagnostic.md")
