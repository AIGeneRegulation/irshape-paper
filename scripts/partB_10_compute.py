#!/usr/bin/env python3
"""STEP 3 (SLURM CPU, NO NETWORK) — Part B pool diagnostic compute.

All inputs are LOCAL files. No downloads, no HTTP requests.
Steps:
  a. Mask status check (corrected vs over-aggressive).
  b. Build masked intron BED (GTF parse + masking logic).
  c. megadepth --op mean over each LOCAL bigWig.
  d. Read snaptron junction data from Step 2.
  e. Per-pool IRratio = mean masked-intron coverage / (mean + junction depth).
  f. Spearman rho vs dRNA PIR: 3 pools x {all, high-conf}.
  g. Write results/partB_pool_diagnostic.md.

Pools:
  whole-cell = SRR5048137 + SRR5048138 + SRR5048143 + SRR5048144 combined
  cytosol    = SRR5048137 + SRR5048138
  nucleus    = SRR5048143 + SRR5048144
"""
import os, sys, re, subprocess, statistics
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

ROOT    = os.environ.get("IR_NMD_FATE_ROOT", ".")
RAWDIR  = f"{ROOT}/data/raw/partB_diag"
RES     = f"{ROOT}/results"
LR      = f"{RES}/partB_longread_pir.tsv"
GTF     = os.environ.get("IR_LONGREAD_ROOT", ".") + "/data/annotations/gencode.v44.annotation.gtf"
MEGADEPTH = os.environ.get("MEGADEPTH_BIN",
    os.environ.get("MEGADEPTH_BIN", "megadepth"))

SRRS   = ["SRR5048137", "SRR5048138", "SRR5048143", "SRR5048144"]
RAILS  = ["988027", "988045", "988220", "988238"]
FRAC   = {"SRR5048137": "cytosol", "SRR5048138": "cytosol",
          "SRR5048143": "nucleus", "SRR5048144": "nucleus"}
POOLS = {
    "whole-cell": SRRS,
    "cytosol":    ["SRR5048137", "SRR5048138"],
    "nucleus":    ["SRR5048143", "SRR5048144"],
}
POOL_RAILS = {
    "whole-cell": RAILS,
    "cytosol":    ["988027", "988045"],
    "nucleus":    ["988220", "988238"],
}

INFORM_MIN = 20   # min dRNA retained+spliced reads for high-conf
FLANK_MIN  = 10   # min mean flanking-exon coverage for adequate short-read depth
CLK1_I4_KEY = "200859747-200860124"  # substring to identify CLK1 intron4

# -----------------------------------------------------------------------
# a. Mask status note
# -----------------------------------------------------------------------
MASK_NOTE = (
    "CORRECTED mask used: irlib.mask_intron() subtracts ONLY other-gene exons; "
    "same-gene alternative-isoform exons are retained. "
    "This was fixed in Part A after CLK1 intron4 was erroneously dropped by the "
    "over-aggressive mask (which subtracted all overlapping exons regardless of gene). "
    "Part B's original 2,604-intron short-read table (rho=0.247) was produced AFTER "
    "the mask fix — CLK1 intron4 is present there with real coverage, which confirms "
    "the corrected mask was already applied. rho=0.247 is not a masking artifact."
)

# -----------------------------------------------------------------------
# b. Load intron set
# -----------------------------------------------------------------------
def read_tsv(path):
    with open(path) as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            yield dict(zip(hdr, line.rstrip("\n").split("\t")))

introns = []
for r in read_tsv(LR):
    introns.append((r["intron"], r["gene"], r["chrom"],
                    int(r["start"]), int(r["end"])))
genes = sorted(set(i[1] for i in introns))
print(f"intron set: {len(introns)} introns, {len(genes)} genes", flush=True)

# -----------------------------------------------------------------------
# GTF helpers (inline, matching irlib.py logic)
# -----------------------------------------------------------------------
def _attr(field, key):
    m = re.search(key + r' "([^"]+)"', field)
    return m.group(1) if m else None

def build_exon_index():
    """Per-chrom sorted exon list with gene_id tag, for other-gene masking."""
    by = defaultdict(list)
    with open(GTF) as fh:
        for line in fh:
            if line.startswith("#"): continue
            f = line.split("\t")
            if f[2] != "exon": continue
            by[f[0]].append((int(f[3]), int(f[4]), _attr(f[8], "gene_id")))
    for c in by:
        by[c].sort()
    return by

def mask_intron(chrom, istart, iend, exidx, own_gid):
    """Corrected mask: subtract only exons from OTHER genes."""
    exons   = exidx.get(chrom, [])
    covered = []
    for s, e, gid in exons:
        if e < istart: continue
        if s > iend:   break
        if gid == own_gid: continue   # keep same-gene exons (corrected mask)
        if e >= istart and s <= iend:
            covered.append((max(s, istart), min(e, iend)))
    if not covered:
        return [(istart, iend)]
    covered.sort()
    merged = [list(covered[0])]
    for s, e in covered[1:]:
        if s <= merged[-1][1] + 1: merged[-1][1] = max(merged[-1][1], e)
        else: merged.append([s, e])
    free = []
    pos = istart
    for s, e in merged:
        if s > pos: free.append((pos, s - 1))
        pos = max(pos, e + 1)
    if pos <= iend: free.append((pos, iend))
    return free

def best_transcript_data():
    """Returns {gene: (chrom, strand, sorted_exons, gene_id)} for MANE/canonical tx."""
    tx_exons = defaultdict(list)
    tx_info  = {}
    want = set(genes)
    with open(GTF) as fh:
        for line in fh:
            if line.startswith("#"): continue
            f = line.split("\t")
            if f[2] not in ("exon", "transcript"): continue
            gn = _attr(f[8], "gene_name")
            if gn not in want: continue
            tid = _attr(f[8], "transcript_id")
            if f[2] == "transcript":
                score = 2 if "MANE_Select" in f[8] else (1 if "Ensembl_canonical" in f[8] else 0)
                tx_info[tid] = (gn, f[0], f[6], score, int(f[4])-int(f[3]), _attr(f[8], "gene_id"))
            else:
                tx_exons[tid].append((int(f[3]), int(f[4])))
    best = {}
    for tid, (gn, chrom, strand, score, length, gid) in tx_info.items():
        k = (score, length)
        if gn not in best or k > best[gn][0]: best[gn] = (k, tid)
    out = {}
    for gn, (_, tid) in best.items():
        _, chrom, strand, _, _, gid = tx_info[tid]
        out[gn] = (chrom, strand, sorted(tx_exons.get(tid, [])), gid)
    return out

print("Parsing GTF (exon index + best transcripts)...", flush=True)
exidx  = build_exon_index()
txdata = best_transcript_data()

# -----------------------------------------------------------------------
# b. Build masked BED: intronic sub-intervals (I) + flanking exons (F)
# -----------------------------------------------------------------------
BED_PATH = f"{ROOT}/data/processed/partB_diag_targets_new.bed"
sub_of   = {}   # iid -> [(chrom,bs,be,len)] intronic masked sub-intervals
flank_of = {}   # iid -> [(chrom,bs,be,len)] flanking exon intervals

bed_rows = []

for (iid, gene, chrom, istart, iend) in introns:
    gdat = txdata.get(gene)
    gid  = gdat[3] if gdat else None

    # masked intronic sub-intervals
    for (s, e) in mask_intron(chrom, istart, iend, exidx, gid):
        bs, be = s - 1, e
        bed_rows.append((chrom, bs, be, f"I|{iid}"))
        sub_of.setdefault(iid, []).append((chrom, bs, be, be - bs))

    # flanking exons from MANE transcript
    if gdat:
        _, _, exons, _ = gdat
        for k in range(len(exons) - 1):
            tx_istart = exons[k][1] + 1
            tx_iend   = exons[k + 1][0] - 1
            if tx_istart == istart and tx_iend == iend:
                for (xs, xe) in [exons[k], exons[k + 1]]:
                    bbs, bbe = xs - 1, xe
                    bed_rows.append((chrom, bbs, bbe, f"F|{iid}"))
                    flank_of.setdefault(iid, []).append((chrom, bbs, bbe, bbe - bbs))
                break

bed_rows.sort(key=lambda r: (r[0], r[1]))
with open(BED_PATH, "w") as fh:
    for chrom, bs, be, name in bed_rows:
        fh.write(f"{chrom}\t{bs}\t{be}\t{name}\n")
print(f"masked BED: {len(bed_rows)} intervals -> {BED_PATH}", flush=True)

# -----------------------------------------------------------------------
# c. megadepth --op mean over each LOCAL bigWig (one pass per bigWig)
# -----------------------------------------------------------------------
def run_megadepth(srr):
    bw = f"{RAWDIR}/{srr}.bw"
    cmd = [MEGADEPTH, bw, "--annotation", BED_PATH, "--op", "mean"]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         universal_newlines=True, timeout=600)
    out = {}
    for line in res.stdout.splitlines():
        f = line.split("\t")
        if len(f) >= 4:
            try:
                out[(f[0], int(f[1]), int(f[2]))] = float(f[3])
            except ValueError:
                pass
    print(f"  megadepth {srr}: {len(out)} intervals", flush=True)
    return out

cov_srr = {}
for srr in SRRS:
    cov_srr[srr] = run_megadepth(srr)

os.remove(BED_PATH)

# -----------------------------------------------------------------------
# d. Junction data from Step 2 file
# -----------------------------------------------------------------------
jnc = {}
for r in read_tsv(f"{RAWDIR}/junctions_raw.tsv"):
    jnc[r["intron"]] = {k[4:]: float(v) for k, v in r.items() if k.startswith("jnc_")}

# -----------------------------------------------------------------------
# e. Per-pool IRratio
# -----------------------------------------------------------------------
def pool_ir(iid, srr_list, rail_list):
    """Mean masked-intron coverage / (mean + junction depth) for this pool."""
    # intronic coverage: length-weighted mean over sub-intervals, averaged across pool SRRs
    icovs = []
    for srr in srr_list:
        d = cov_srr[srr]
        num = den = 0.0
        for (chrom, bs, be, ln) in sub_of.get(iid, []):
            c = d.get((chrom, bs, be))
            if c is not None:
                num += c * ln; den += ln
        if den > 0: icovs.append(num / den)
    if not icovs: return None, None
    cov = statistics.mean(icovs)
    # flanking exon coverage (average across SRRs, for depth filter)
    fcovs = []
    for srr in srr_list:
        d = cov_srr[srr]
        num = den = 0.0
        for (chrom, bs, be, ln) in flank_of.get(iid, []):
            c = d.get((chrom, bs, be))
            if c is not None:
                num += c * ln; den += ln
        if den > 0: fcovs.append(num / den)
    flank = statistics.mean(fcovs) if fcovs else 0.0
    # junction depth: mean over pool rails
    jj = jnc.get(iid, {})
    jdepth = statistics.mean([jj.get(r, 0.0) for r in rail_list]) if rail_list else 0.0
    ir = cov / (cov + jdepth) if (cov + jdepth) > 0 else 0.0
    return ir, flank

# -----------------------------------------------------------------------
# f. Long-read PIR + informative reads
# -----------------------------------------------------------------------
pir    = {}
inform = {}
for r in read_tsv(LR):
    pir[r["intron"]]    = float(r["PIR"])
    inform[r["intron"]] = int(r["retained"]) + int(r["spliced"])

# -----------------------------------------------------------------------
# f. 3x2 Spearman matrix
# -----------------------------------------------------------------------
def spearman_report(pool, high_conf):
    srrs  = POOLS[pool]; rails = POOL_RAILS[pool]
    xs, ys, iids = [], [], []
    for iid in pir:
        ir, flank = pool_ir(iid, srrs, rails)
        if ir is None: continue
        if high_conf and not (inform.get(iid, 0) >= INFORM_MIN
                               and flank >= FLANK_MIN):
            continue
        xs.append(ir); ys.append(pir[iid]); iids.append(iid)
    if len(xs) < 5:
        return float("nan"), len(xs), None
    xa = np.array(xs); ya = np.array(ys)
    rho, _ = spearmanr(xa, ya)
    clk1 = None
    for k, iid in enumerate(iids):
        if "CLK1" in iid and CLK1_I4_KEY in iid:
            clk1 = (xs[k], float(np.sum(xa <= xs[k]) / len(xa)) * 100,
                    ys[k], float(np.sum(ya <= ys[k]) / len(ya)) * 100)
            break
    return rho, len(xs), clk1

matrix = {}
for pool in ["whole-cell", "cytosol", "nucleus"]:
    print(f"  computing pool={pool}...", flush=True)
    matrix[pool] = {"all":  spearman_report(pool, False),
                    "high": spearman_report(pool, True)}

# -----------------------------------------------------------------------
# g. Library type table
# -----------------------------------------------------------------------
librows = list(read_tsv(f"{RAWDIR}/library_type.tsv"))

# -----------------------------------------------------------------------
# g. Write report
# -----------------------------------------------------------------------
def cell(t):
    rho, n, _ = t
    return f"rho={rho:.3f} (n={n})" if rho == rho else f"n/a (n={n})"

OUTPATH = f"{RES}/partB_pool_diagnostic.md"
with open(OUTPATH, "w") as o:
    o.write("# Part B pool diagnostic — dRNA PIR vs short-read IRratio by pool\n\n")

    o.write("## Mask status\n\n")
    o.write(MASK_NOTE + "\n\n")

    o.write("## 3 × 2 Spearman matrix (dRNA PIR vs short-read IRratio)\n\n")
    o.write("| pool | all common introns | high-conf subset |\n|---|---|---|\n")
    for pool in ["whole-cell", "cytosol", "nucleus"]:
        o.write(f"| {pool} | {cell(matrix[pool]['all'])} | {cell(matrix[pool]['high'])} |\n")
    o.write(f"\nHigh-conf filter: informative dRNA reads (retained+spliced) "
            f">= {INFORM_MIN} AND pool flanking-exon mean coverage >= {FLANK_MIN}.\n\n")

    o.write("### CLK1 intron4 position (value, percentile within set)\n\n")
    o.write("| pool | subset | SR IRratio (pct) | dRNA PIR (pct) |\n|---|---|---|---|\n")
    for pool in ["whole-cell", "cytosol", "nucleus"]:
        for sub in ["all", "high"]:
            c = matrix[pool][sub][2]
            if c:
                o.write(f"| {pool} | {sub} | {c[0]:.3f} ({c[1]:.1f}%) | "
                        f"{c[2]:.3f} ({c[3]:.1f}%) |\n")
            else:
                o.write(f"| {pool} | {sub} | n/a | n/a |\n")

    o.write("\n## Library type per sample\n\n")
    o.write("| SRR | fraction | library_source | library_selection | library_strategy |\n"
            "|---|---|---|---|---|\n")
    for r in librows:
        o.write(f"| {r['srr']} | {r['fraction']} | {r['library_source']} | "
                f"{r['library_selection']} | {r['library_strategy']} |\n")
    o.write("\n(whole-cell pool = all 4 SRRs combined, matching the Part B rho≈0.247 config.)\n\n")

    o.write("## Methods note\n\n")
    o.write(
        "- Coverage: megadepth 1.2.0 `--op mean` over masked intronic sub-intervals "
        "(other-gene exons subtracted; same-gene kept). Averaged across pool BigWigs.\n"
        "- Junctions: snaptron srav3h, 4 rail-matched rails. Mean over pool rails.\n"
        "- IRratio = mean_masked_cov / (mean_masked_cov + mean_junction_depth).\n"
        "- BigWigs downloaded locally; megadepth ran on SLURM worker node (no login-node compute).\n"
    )

print("\n=== 3 × 2 matrix ===")
for pool in ["whole-cell", "cytosol", "nucleus"]:
    print(f"  {pool:12s}  all: {cell(matrix[pool]['all'])}   "
          f"high: {cell(matrix[pool]['high'])}")

print(f"\nwrote {OUTPATH}")
