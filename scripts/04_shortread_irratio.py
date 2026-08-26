#!/usr/bin/env python3
"""PART B step 6 (login) — short-read recount3 IRratio for the SAME intron set.

Reads the intron set from results/partB_longread_pir.tsv and computes, for A549
short-read (all 4 SRP013565 fraction samples = whole-cell A549):
  IRratio = mean masked-intron coverage / (that + spliced-junction depth)
  coverage : megadepth --op mean over MASKED intronic positions, ONE pass per bigWig
  junctions: snaptron srav3h, exact intron junction, mean over the 4 rails
Writes results/partB_shortread_irratio.tsv.
"""
import os, sys, time, statistics
sys.path.insert(0, os.path.dirname(__file__))
import irlib

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
TMP = f"{ROOT}/data/processed"
LR = f"{RES}/partB_longread_pir.tsv"

ALL_SRR = irlib.A549["nucleus"]["srr"] + irlib.A549["cytosol"]["srr"]
ALL_RAIL = irlib.A549["nucleus"]["rail"] + irlib.A549["cytosol"]["rail"]

# ---- load intron set ----
introns = []   # (iid, gene, chrom, istart, iend)
with open(LR) as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        introns.append((f[ci["intron"]], f[ci["gene"]], f[ci["chrom"]],
                        int(f[ci["start"]]), int(f[ci["end"]])))
print(f"intron set: {len(introns)} introns, {len(set(i[1] for i in introns))} genes", flush=True)

# ---- coverage: masked BED + one megadepth pass per bigWig ----
exidx = irlib.exon_index()
spans = irlib.gene_spans(want_genes=set(i[1] for i in introns))
bed = f"{TMP}/partB_shortread_masked.bed"
sub = irlib.write_masked_bed(
    [(i[0], i[2], i[3], i[4], spans[i[1]][4]) for i in introns if i[1] in spans],
    exidx, bed)
print("masked BED written; running megadepth ...", flush=True)
cov_per_srr = []
for srr in ALL_SRR:
    cm = irlib.megadepth_mean(irlib.bw_url(srr), bed, timeout=1200)
    cov_per_srr.append(irlib.aggregate_cov(sub, cm))
    print(f"  {srr}: {len(cm)} intervals", flush=True)
cov = {}
for iid in sub:
    vals = [d[iid] for d in cov_per_srr if iid in d and d[iid] == d[iid]]
    cov[iid] = statistics.mean(vals) if vals else float("nan")

# ---- junctions: per-gene snaptron srav3h ----
spans = irlib.gene_spans(want_genes=set(i[1] for i in introns))
by_gene = {}
for (iid, gene, chrom, istart, iend) in introns:
    by_gene.setdefault(gene, []).append((iid, chrom, istart, iend))
from concurrent.futures import ThreadPoolExecutor, as_completed
jnc = {}
print(f"snaptron srav3h: querying {len(by_gene)} genes (fast path, 8 threads) ...", flush=True)

def query_gene(gene, items):
    if gene not in spans:
        return {iid: 0.0 for (iid, c, s, e) in items}
    chrom, gs, ge, strand, gid = spans[gene]
    rj = {}
    for attempt in range(3):
        try:
            rj = irlib.snaptron_region("srav3h", chrom, gs, ge, timeout=90, rails=ALL_RAIL)
            break
        except Exception:
            if attempt == 2:
                rj = {}
    return {iid: irlib.junction_depth(rj, istart, iend, ALL_RAIL)
            for (iid, c, istart, iend) in items}

done = 0
with ThreadPoolExecutor(max_workers=8) as ex:
    futs = {ex.submit(query_gene, g, it): g for g, it in by_gene.items()}
    for fut in as_completed(futs):
        jnc.update(fut.result())
        done += 1
        if done % 100 == 0:
            print(f"   ... {done}/{len(by_gene)} genes", flush=True)

# ---- IRratio ----
out = open(f"{RES}/partB_shortread_irratio.tsv", "w")
out.write("intron\tgene\tsr_cov\tsr_jnc\tIRratio\n")
nw = 0
for (iid, gene, chrom, istart, iend) in introns:
    c = cov.get(iid, float("nan")); j = jnc.get(iid, 0.0)
    if c != c:
        continue
    ir = c / (c + j) if (c + j) > 0 else 0.0
    out.write(f"{iid}\t{gene}\t{c:.3f}\t{j:.2f}\t{ir:.4f}\n")
    nw += 1
out.close()
print(f"done: wrote {nw} short-read IRratios to results/partB_shortread_irratio.tsv", flush=True)
