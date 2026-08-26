#!/usr/bin/env python3
"""STAGE 1 (LOGIN NODE, FETCH ONLY) — Part B pool diagnostic.

Streams coverage (megadepth HTTP-range on recount3-SRA bigWigs) and junction counts
(snaptron srav3h, 4-rail fast path) for the A549 short-read samples, over the SAME
intron set as results/partB_longread_pir.tsv. Writes compact MB-scale tables to
data/processed/partB_diag/. NO IRratio, NO correlation here — all computation is
deferred to the SLURM stage (07). No bigWigs are downloaded (range streaming only).

Samples (resolved in Part A):
  cytosol : SRR5048137 (rail 988027), SRR5048138 (rail 988045)   [ENCSR000CTL]
  nucleus : SRR5048143 (rail 988220), SRR5048144 (rail 988238)   [ENCSR000CTM]
  whole-cell = all four combined (the Part B configuration).
"""
import os, sys, gzip
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, os.path.dirname(__file__))
import irlib

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
OUT = f"{ROOT}/data/processed/partB_diag"
TMP = f"{ROOT}/data/processed"
LR = f"{RES}/partB_longread_pir.tsv"
META = f"{ROOT}/data/external/sra.sra.SRP013565.MD.gz"
os.makedirs(OUT, exist_ok=True)

SRRS = ["SRR5048137", "SRR5048138", "SRR5048143", "SRR5048144"]
RAILS = ["988027", "988045", "988220", "988238"]

# ---- intron set (reuse; do NOT recompute long-read PIR) ----
introns = []   # (iid, gene, chrom, istart, iend)
with open(LR) as fh:
    ci = {n: i for i, n in enumerate(fh.readline().rstrip("\n").split("\t"))}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        introns.append((f[ci["intron"]], f[ci["gene"]], f[ci["chrom"]],
                        int(f[ci["start"]]), int(f[ci["end"]])))
genes = sorted(set(i[1] for i in introns))
print(f"intron set: {len(introns)} introns, {len(genes)} genes", flush=True)

# ---- build fetch-target BED: masked intron sub-intervals (corrected mask) + flanking exons ----
exidx = irlib.exon_index()
texons = irlib.transcript_exons(want_genes=set(genes))
# map (gene,istart,iend) -> flanking exon intervals from the MANE transcript
flank_of = {}
for g, (chrom, strand, exons, gid) in texons.items():
    for k in range(len(exons) - 1):
        istart, iend = exons[k][1] + 1, exons[k + 1][0] - 1
        flank_of[(g, istart, iend)] = (exons[k], exons[k + 1], gid)

bed = f"{TMP}/partB_diag_targets.bed"
rows = []
sub_of = {}   # iid -> list of (chrom,bs,be,len) masked intronic sub-intervals
for (iid, gene, chrom, istart, iend) in introns:
    gid = texons.get(gene, (None, None, None, None))[3]
    for (s, e) in irlib.mask_intron(chrom, istart, iend, exidx, own_gene_id=gid):
        rows.append((chrom, s - 1, e, f"I|{iid}"))
        sub_of.setdefault(iid, []).append((chrom, s - 1, e, e - (s - 1)))
    fl = flank_of.get((gene, istart, iend))
    if fl:
        (us, ue), (ds, de), _ = fl
        rows.append((chrom, us - 1, ue, f"F|{iid}"))
        rows.append((chrom, ds - 1, de, f"F|{iid}"))
rows.sort(key=lambda r: (r[0], r[1]))
with open(bed, "w") as fh:
    for chrom, bs, be, name in rows:
        fh.write(f"{chrom}\t{bs}\t{be}\t{name}\n")
print(f"fetch-target BED: {len(rows)} intervals", flush=True)

# ---- (a) megadepth: ONE pass per bigWig; coverage attributed to introns by coords ----
for srr in SRRS:
    cm = irlib.megadepth_mean(irlib.bw_url(srr), bed, timeout=1800)  # {(chrom,bs,be): mean}
    with open(f"{OUT}/cov_{srr}.tsv", "w") as o:
        o.write("chrom\tstart\tend\tmean\n")
        for (chrom, bs, be), mean in cm.items():
            o.write(f"{chrom}\t{bs}\t{be}\t{mean}\n")
    print(f"  megadepth {srr}: {len(cm)} intervals -> cov table", flush=True)

# name->interval map so the SLURM stage can attribute coverage back to introns
with open(f"{OUT}/target_map.tsv", "w") as o:
    o.write("chrom\tstart\tend\ttype\tintron\n")
    for chrom, bs, be, name in rows:
        typ, iid = name.split("|", 1)
        o.write(f"{chrom}\t{bs}\t{be}\t{typ}\t{iid}\n")

# ---- (b) snaptron: 4-rail junction counts per intron ----
spans = irlib.gene_spans(want_genes=set(genes))
by_gene = {}
for (iid, gene, chrom, istart, iend) in introns:
    by_gene.setdefault(gene, []).append((iid, istart, iend))

def q(gene, items):
    if gene not in spans:
        return [(iid, {}) for (iid, s, e) in items]
    chrom, gs, ge, strand, gid = spans[gene]
    rj = {}
    for attempt in range(3):
        try:
            rj = irlib.snaptron_region("srav3h", chrom, gs, ge, timeout=90, rails=RAILS)
            break
        except Exception:
            if attempt == 2:
                rj = {}
    res = []
    for (iid, istart, iend) in items:
        res.append((iid, rj.get((istart, iend), {})))
    return res

jrows = []
done = 0
with ThreadPoolExecutor(max_workers=6) as ex:
    futs = [ex.submit(q, g, it) for g, it in by_gene.items()]
    for fut in as_completed(futs):
        jrows.extend(fut.result())
        done += 1
        if done % 100 == 0:
            print(f"  snaptron {done}/{len(by_gene)} genes", flush=True)
with open(f"{OUT}/junctions.tsv", "w") as o:
    o.write("intron\t" + "\t".join("jnc_" + r for r in RAILS) + "\n")
    for iid, samp in jrows:
        o.write(iid + "\t" + "\t".join(str(samp.get(r, 0)) for r in RAILS) + "\n")
print(f"snaptron: wrote junctions for {len(jrows)} introns", flush=True)

# ---- (c) library-type metadata from local recount3 SRA MD (no network) ----
libinfo = {}
if os.path.exists(META):
    with gzip.open(META, "rt") as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        mi = {n: i for i, n in enumerate(hdr)}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if f[mi["external_id"]] in SRRS:
                libinfo[f[mi["external_id"]]] = (
                    f[mi.get("library_source", 0)] if "library_source" in mi else "NA",
                    f[mi.get("library_selection", 0)] if "library_selection" in mi else "NA",
                    f[mi.get("library_strategy", 0)] if "library_strategy" in mi else "NA")
frac = {"SRR5048137": "cytosol", "SRR5048138": "cytosol",
        "SRR5048143": "nucleus", "SRR5048144": "nucleus"}
with open(f"{OUT}/library_type.tsv", "w") as o:
    o.write("srr\tfraction\tlibrary_source\tlibrary_selection\tlibrary_strategy\n")
    for srr in SRRS:
        src, sel, strat = libinfo.get(srr, ("NA", "NA", "NA"))
        o.write(f"{srr}\t{frac[srr]}\t{src}\t{sel}\t{strat}\n")
print("wrote library_type.tsv", flush=True)

# ---- (d) Hct116/HEYA8 availability in srav3h (light attempt only) ----
note = []
import urllib.request, urllib.parse
for cl in ["HCT116", "HCT-116", "HeyA8", "HEYA8"]:
    hit = "unknown"
    try:
        url = ("https://snaptron.cs.jhu.edu/srav3h/samples?"
               + urllib.parse.urlencode({"fields": "external_id,study,description",
                                         "sfilter": cl}))
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
        with urllib.request.urlopen(req, timeout=45) as r:
            body = r.read().decode(errors="ignore")
        n = sum(1 for ln in body.splitlines() if cl.lower() in ln.lower())
        hit = f"query_ok:{n}_lines_matched"
    except Exception as e:
        hit = f"query_unsupported ({type(e).__name__})"
    note.append(f"{cl}: {hit}")
with open(f"{OUT}/hct116_heya8_note.txt", "w") as o:
    o.write("\n".join(note) + "\n")
    o.write("If sfilter search is unsupported, availability requires streaming the "
            "1.1GB srav3h metadata (deferred: heavy transfer).\n")
print("Hct116/HEYA8 note:", "; ".join(note), flush=True)

# ---- cleanup temp slice ----
os.remove(bed)
print("STAGE 1 done. tables in data/processed/partB_diag/ ; temp BED removed.", flush=True)
