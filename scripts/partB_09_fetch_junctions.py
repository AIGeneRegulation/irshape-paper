#!/usr/bin/env python3
import os
"""STEP 2b — LOGIN NODE, PURE DOWNLOAD.

Reads intron coordinates from results/partB_longread_pir.tsv (no computation,
just coordinate parsing) then issues one urllib GET per gene-region to
snaptron srav3h, using sids= to request ONLY the 4 target rail counts
(reduces response size ~3000x vs unfiltered). Writes:
  data/raw/partB_diag/junctions_raw.tsv
  data/raw/partB_diag/library_type.tsv
No IRratio, no aggregation, no megadepth.
"""
import gzip, os, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT   = os.environ.get("IR_NMD_FATE_ROOT", ".")
LR     = f"{ROOT}/results/partB_longread_pir.tsv"
GTF    = os.environ.get("IR_LONGREAD_ROOT", ".") + "/data/annotations/gencode.v44.annotation.gtf"
OUTDIR = f"{ROOT}/data/raw/partB_diag"
OUT    = f"{OUTDIR}/junctions_raw.tsv"
META   = f"{OUTDIR}/library_type.tsv"
EXTMETA = f"{ROOT}/data/external/sra.sra.SRP013565.MD.gz"

RAILS = ["988027", "988045", "988220", "988238"]
SRRS  = ["SRR5048137", "SRR5048138", "SRR5048143", "SRR5048144"]
FRAC  = {"SRR5048137": "cytosol", "SRR5048138": "cytosol",
         "SRR5048143": "nucleus",  "SRR5048144": "nucleus"}
SIDS_PARAM = ",".join(RAILS)

os.makedirs(OUTDIR, exist_ok=True)

# -- 1. load intron set: coordinates only
introns = []
genes   = set()
with open(LR) as fh:
    ci = {n: i for i, n in enumerate(fh.readline().rstrip("\n").split("\t"))}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        introns.append((f[ci["intron"]], f[ci["gene"]], f[ci["chrom"]],
                        int(f[ci["start"]]), int(f[ci["end"]])))
        genes.add(f[ci["gene"]])
print(f"intron set: {len(introns)} introns, {len(genes)} genes", flush=True)

# -- 2. gene span lookup (reads only 'gene' records from GTF)
def _attr(field, key):
    m = re.search(key + r' "([^"]+)"', field)
    return m.group(1) if m else None

gene_span = {}
with open(GTF) as fh:
    for line in fh:
        if line.startswith("#"): continue
        f = line.split("\t")
        if f[2] != "gene": continue
        gn = _attr(f[8], "gene_name")
        if gn in genes:
            gene_span[gn] = (f[0], int(f[3]), int(f[4]))
print(f"gene spans loaded: {len(gene_span)}/{len(genes)} genes", flush=True)

# -- 3. per-gene snaptron query using sids= filter (12 threads)
by_gene = {}
for (iid, gene, chrom, istart, iend) in introns:
    by_gene.setdefault(gene, []).append((iid, istart, iend))

pats = {r: re.compile("," + re.escape(r) + r":(\d+)") for r in RAILS}

def fetch_gene(gene, items):
    if gene not in gene_span:
        return [(iid, {r: 0 for r in RAILS}) for (iid, s, e) in items]
    chrom, gs, ge = gene_span[gene]
    url = (f"https://snaptron.cs.jhu.edu/srav3h/snaptron"
           f"?regions={chrom}:{gs}-{ge}&sids={SIDS_PARAM}")
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    rj  = {}
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                for line in r.read().decode(errors="ignore").splitlines():
                    f = line.split("\t")
                    if len(f) < 14 or not f[1].isdigit(): continue
                    js, je = int(f[3]), int(f[4])
                    sfield = next((c for c in f if c.startswith(",") and ":" in c), "")
                    samp = {}
                    for rail, pat in pats.items():
                        m = pat.search(sfield)
                        if m: samp[rail] = int(m.group(1))
                    rj[(js, je)] = samp
            break
        except Exception as exc:
            if attempt == 3:
                print(f"  WARNING: snaptron failed for {gene} ({exc})", flush=True)
            time.sleep(3 * (attempt + 1))
    return [(iid, rj.get((istart, iend), {r: 0 for r in RAILS}))
            for (iid, istart, iend) in items]

rows = []
done = 0
TOTAL = len(by_gene)

with ThreadPoolExecutor(max_workers=12) as ex:
    futs = {ex.submit(fetch_gene, gene, items): gene for gene, items in by_gene.items()}
    for fut in as_completed(futs):
        rows.extend(fut.result())
        done += 1
        if done % 50 == 0:
            print(f"  snaptron {done}/{TOTAL} genes", flush=True)

print(f"  snaptron {TOTAL}/{TOTAL} genes — done", flush=True)

with open(OUT, "w") as o:
    o.write("intron\t" + "\t".join("jnc_" + r for r in RAILS) + "\n")
    for iid, samp in rows:
        o.write(iid + "\t" + "\t".join(str(samp.get(r, 0)) for r in RAILS) + "\n")
print(f"wrote {len(rows)} junction rows -> {OUT}", flush=True)

# -- 4. library type from local SRA metadata (no network)
libinfo = {}
if os.path.exists(EXTMETA):
    with gzip.open(EXTMETA, "rt") as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        mi  = {n: i for i, n in enumerate(hdr)}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            srr = f[mi["external_id"]] if "external_id" in mi else ""
            if srr in SRRS:
                libinfo[srr] = (
                    f[mi["library_source"]]    if "library_source"    in mi else "NA",
                    f[mi["library_selection"]] if "library_selection" in mi else "NA",
                    f[mi["library_strategy"]]  if "library_strategy"  in mi else "NA",
                )

with open(META, "w") as o:
    o.write("srr\tfraction\tlibrary_source\tlibrary_selection\tlibrary_strategy\n")
    for srr in SRRS:
        src, sel, strat = libinfo.get(srr, ("NA", "NA", "NA"))
        o.write(f"{srr}\t{FRAC[srr]}\t{src}\t{sel}\t{strat}\n")
print(f"wrote library metadata -> {META}", flush=True)
