import os
"""Shared helpers for ir-nmd-fate Phase 1a.

Conventions
-----------
Intron coords are 1-based inclusive [start, end] = snaptron junction coords:
  start = upstream_exon_end + 1 ; end = downstream_exon_start - 1.
BED is 0-based half-open: start-1, end.
"""
import gzip, subprocess, urllib.request, urllib.parse, re, os, sys
from collections import defaultdict

GTF = os.environ.get("IR_LONGREAD_ROOT", ".") + "/data/annotations/gencode.v44.annotation.gtf"

# ---- recount3 A549 subcellular-fraction bigWigs (SRP013565) ----
_BWBASE = ("https://recount-opendata.s3.amazonaws.com/recount3/release/human/"
           "data_sources/sra/base_sums/65/SRP013565")
def bw_url(srr):
    return f"{_BWBASE}/{srr[-2:]}/sra.base_sums.SRP013565_{srr}.ALL.bw"

A549 = {
    "nucleus":  {"srr": ["SRR5048143", "SRR5048144"], "rail": ["988220", "988238"]},
    "cytosol":  {"srr": ["SRR5048137", "SRR5048138"], "rail": ["988027", "988045"]},
}

# --------------------------------------------------------------------------
# GTF parsing
# --------------------------------------------------------------------------
def _attr(field, key):
    m = re.search(key + r' "([^"]+)"', field)
    return m.group(1) if m else None

def gene_spans(gtf=GTF, want_genes=None):
    """Return {gene_name: (chrom, start, end, strand, gene_id)} for protein-coding genes."""
    out = {}
    with open(gtf) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t")
            if f[2] != "gene":
                continue
            gn = _attr(f[8], "gene_name")
            if want_genes is not None and gn not in want_genes:
                continue
            out[gn] = (f[0], int(f[3]), int(f[4]), f[6], _attr(f[8], "gene_id"))
    return out

def transcript_introns(gtf=GTF, want_genes=None, prefer_tag="MANE_Select"):
    """For each gene, pick one transcript (MANE_Select if available else Ensembl_canonical
    else longest) and return its introns.
    Returns {gene_name: [(chrom, istart, iend, strand, intron_idx_tx_order), ...]}.
    """
    # collect exons per transcript + transcript-level tags
    tx_exons = defaultdict(list)      # tid -> [(start,end)]
    tx_info = {}                      # tid -> (gene, chrom, strand, tagscore)
    with open(gtf) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t")
            if f[2] not in ("exon", "transcript"):
                continue
            gn = _attr(f[8], "gene_name")
            if want_genes is not None and gn not in want_genes:
                continue
            tid = _attr(f[8], "transcript_id")
            if f[2] == "transcript":
                tag = f[8]
                score = 2 if "MANE_Select" in tag else (1 if "Ensembl_canonical" in tag else 0)
                tx_info[tid] = (gn, f[0], f[6], score, int(f[4]) - int(f[3]))
            else:
                tx_exons[tid].append((int(f[3]), int(f[4])))
    # choose best transcript per gene
    best = {}   # gene -> (score, length, tid)
    for tid, (gn, chrom, strand, score, length) in tx_info.items():
        key = (score, length)
        if gn not in best or key > best[gn][0]:
            best[gn] = (key, tid)
    introns = {}
    for gn, (_, tid) in best.items():
        ex = sorted(tx_exons.get(tid, []))
        if len(ex) < 2:
            continue
        chrom = tx_info[tid][1]; strand = tx_info[tid][2]
        ints = []
        for i in range(len(ex) - 1):
            istart = ex[i][1] + 1
            iend = ex[i + 1][0] - 1
            if iend < istart:
                continue
            # intron number in transcription order
            idx = i + 1 if strand == "+" else (len(ex) - 1 - i)
            ints.append((chrom, istart, iend, strand, idx))
        introns[gn] = ints
    return introns

def transcript_exons(gtf=GTF, want_genes=None):
    """Same best-transcript selection as transcript_introns, but return the exon list.
    Returns {gene: (chrom, strand, [(start,end),...] sorted, gene_id)}."""
    tx_exons = defaultdict(list)
    tx_info = {}
    with open(gtf) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t")
            if f[2] not in ("exon", "transcript"):
                continue
            gn = _attr(f[8], "gene_name")
            if want_genes is not None and gn not in want_genes:
                continue
            tid = _attr(f[8], "transcript_id")
            if f[2] == "transcript":
                score = 2 if "MANE_Select" in f[8] else (1 if "Ensembl_canonical" in f[8] else 0)
                tx_info[tid] = (gn, f[0], f[6], score, int(f[4]) - int(f[3]), _attr(f[8], "gene_id"))
            else:
                tx_exons[tid].append((int(f[3]), int(f[4])))
    best = {}
    for tid, (gn, chrom, strand, score, length, gid) in tx_info.items():
        key = (score, length)
        if gn not in best or key > best[gn][0]:
            best[gn] = (key, tid)
    out = {}
    for gn, (_, tid) in best.items():
        chrom, strand, gid = tx_info[tid][1], tx_info[tid][2], tx_info[tid][5]
        out[gn] = (chrom, strand, sorted(tx_exons.get(tid, [])), gid)
    return out

def exon_index(gtf=GTF):
    """Per-chrom sorted list of exon intervals tagged by gene_id, for masking.
    Returns {chrom: [(start,end,gene_id), ...] sorted}."""
    by = defaultdict(list)
    with open(gtf) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t")
            if f[2] != "exon":
                continue
            by[f[0]].append((int(f[3]), int(f[4]), _attr(f[8], "gene_id")))
    for c in by:
        by[c].sort()
    return by

def mask_intron(chrom, istart, iend, exidx, own_gene_id=None):
    """Subtract overlapping exons from OTHER genes from intron [istart,iend].
    Same-gene exons are kept (a detained/retained intron is exonic in alternative
    isoforms of its own gene; masking those away would erase the signal).
    Returns list of masked sub-intervals (1-based inclusive)."""
    exons = exidx.get(chrom, [])
    covered = []
    for s, e, gid in exons:
        if e < istart:
            continue
        if s > iend:
            break
        if gid == own_gene_id:
            continue
        if e >= istart and s <= iend:
            covered.append((max(s, istart), min(e, iend)))
    if not covered:
        return [(istart, iend)]
    covered.sort()
    merged = [list(covered[0])]
    for s, e in covered[1:]:
        if s <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    free = []
    pos = istart
    for s, e in merged:
        if s > pos:
            free.append((pos, s - 1))
        pos = max(pos, e + 1)
    if pos <= iend:
        free.append((pos, iend))
    return free

# --------------------------------------------------------------------------
# snaptron junctions
# --------------------------------------------------------------------------
def snaptron_region(compilation, chrom, start, end, timeout=90, rails=None):
    """Return {(jstart,jend): {rail:count}} for junctions overlapping region.

    If `rails` (iterable of rail_id strings) is given, extract ONLY those rails'
    counts via regex instead of splitting the whole per-sample field. This is
    essential for large compilations (srav3h has ~3e5 samples per junction row);
    parsing the full field is very CPU-heavy and gets reaped on the login node.
    """
    url = f"https://snaptron.cs.jhu.edu/{compilation}/snaptron?regions={chrom}:{start}-{end}"
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    pats = {r: re.compile("," + re.escape(r) + r":(\d+)") for r in rails} if rails else None
    out = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r.read().decode().splitlines():
            f = line.split("\t")
            if len(f) < 14 or not f[1].isdigit():
                continue
            js, je = int(f[3]), int(f[4])
            sfield = None
            for col in f:
                if col.startswith(",") and ":" in col:
                    sfield = col
                    break
            samp = {}
            if sfield:
                if pats is not None:                       # fast path: only target rails
                    for rid, pat in pats.items():
                        m = pat.search(sfield)
                        if m:
                            samp[rid] = int(m.group(1))
                else:
                    for tok in sfield.strip(",").split(","):
                        if ":" in tok:
                            rid, cnt = tok.split(":")[:2]
                            if cnt.isdigit():
                                samp[rid] = int(cnt)
            out[(js, je)] = samp
    return out

def junction_depth(region_junctions, istart, iend, rails):
    """Mean junction count over `rails` for the exact intron junction."""
    samp = region_junctions.get((istart, iend), {})
    vals = [samp.get(r, 0) for r in rails]
    return sum(vals) / len(rails) if rails else 0.0

# --------------------------------------------------------------------------
# megadepth coverage (ONE pass per bigWig over a BED)
# --------------------------------------------------------------------------
def megadepth_mean(bigwig, bed_path, timeout=600):
    """Run megadepth once; return {(chrom,bedstart,bedend): mean_cov}."""
    cmd = ["megadepth", bigwig, "--annotation", bed_path, "--op", "mean"]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         universal_newlines=True, timeout=timeout)
    out = {}
    for line in res.stdout.splitlines():
        f = line.split("\t")
        if len(f) >= 4:
            try:
                out[(f[0], int(f[1]), int(f[2]))] = float(f[3])
            except ValueError:
                pass
    return out

def mask_introns_sorted(sorted_introns, exons_sorted):
    """Genome-scale CORRECTED mask via a two-pointer sweep (same semantics as
    mask_intron: subtract only OTHER-gene exons, keep same-gene exons).

    mask_intron() rescans exons_sorted from index 0 on every call, which is
    O(introns * exons_before_each_intron) -- fine for a several-hundred-gene
    panel but too slow genome-wide (~150k introns x ~exons-per-chrom). This
    processes ALL introns of one chromosome in ONE forward sweep.

    sorted_introns: [(iid, istart, iend, own_gene_id), ...] SORTED by istart.
    exons_sorted:   exon_index()[chrom]  (already sorted by start).
    Returns {iid: [(mstart,mend), ...]} masked sub-intervals (1-based incl).

    Correctness: `lo` only advances past an exon once exon.end < the CURRENT
    intron's istart; since istart is non-decreasing across the sweep, such an
    exon can never overlap the current OR any later intron, so skipping it
    permanently is safe. Exons at/after `lo` may still be revisited for later
    introns (a long exon can span several downstream introns of other genes).
    """
    n = len(exons_sorted)
    lo = 0
    out = {}
    for (iid, istart, iend, own_gid) in sorted_introns:
        while lo < n and exons_sorted[lo][1] < istart:
            lo += 1
        covered = []
        j = lo
        while j < n and exons_sorted[j][0] <= iend:
            s, e, gid = exons_sorted[j]
            if gid != own_gid and e >= istart:
                covered.append((max(s, istart), min(e, iend)))
            j += 1
        if not covered:
            out[iid] = [(istart, iend)]
            continue
        covered.sort()
        merged = [list(covered[0])]
        for s, e in covered[1:]:
            if s <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        free = []
        pos = istart
        for s, e in merged:
            if s > pos:
                free.append((pos, s - 1))
            pos = max(pos, e + 1)
        if pos <= iend:
            free.append((pos, iend))
        out[iid] = free
    return out

def mask_categories_sorted(sorted_introns, exons_sorted, smallrna_gene_ids):
    """Decompose WHY each masked base is masked under the CORRECTED mask (same two-
    pointer sweep as mask_introns_sorted, but returns a per-base category array instead
    of just the free-interval complement).

    A base is masked (per the current mask_intron logic) iff >=1 OTHER-gene exon overlaps
    it, regardless of gene_type and regardless of whether a SAME-gene exon ALSO overlaps
    that exact base (own-gene exons never contribute to masking on their own, but they
    also never *prevent* an other-gene exon from masking a position -- these can coincide
    at nested/overlapping-gene loci). Categories (numpy int8, priority order):
      0 = free (unmasked)
      1 = OTHER_GENE      (masked; no same-gene exon here, other-gene is not a snoRNA/miRNA)
      2 = SAME_GENE_OVERLAP (masked; but a same-gene alt-isoform exon ALSO covers this base
                              -- the current mask's "other gene" reason and the intron's own
                              gene's alternative splicing coincide here; candidate over-mask)
      3 = SNORNA_MIRNA_HOST (masked; the other-gene exon covering this base belongs to a
                              snoRNA/miRNA gene -- takes priority over category 2 if both
                              would otherwise apply)

    sorted_introns: [(iid, istart, iend, own_gene_id), ...] SORTED by istart.
    exons_sorted:   exon_index()[chrom].
    smallrna_gene_ids: set of gene_id with gene_type in {snoRNA, miRNA}.
    Returns {iid: numpy.int8 array of length (iend-istart+1)}.
    """
    import numpy as np
    n = len(exons_sorted)
    lo = 0
    out = {}
    for (iid, istart, iend, own_gid) in sorted_introns:
        while lo < n and exons_sorted[lo][1] < istart:
            lo += 1
        L = iend - istart + 1
        other_mask = np.zeros(L, dtype=bool)
        same_mask = np.zeros(L, dtype=bool)
        small_mask = np.zeros(L, dtype=bool)
        j = lo
        while j < n and exons_sorted[j][0] <= iend:
            s, e, gid = exons_sorted[j]
            if e >= istart:
                a, b = max(s, istart), min(e, iend)
                if b >= a:
                    if gid == own_gid:
                        same_mask[a - istart: b - istart + 1] = True
                    else:
                        other_mask[a - istart: b - istart + 1] = True
                        if gid in smallrna_gene_ids:
                            small_mask[a - istart: b - istart + 1] = True
            j += 1
        cat = np.zeros(L, dtype=np.int8)
        cat[other_mask & ~same_mask & ~small_mask] = 1
        cat[other_mask & same_mask & ~small_mask] = 2
        cat[other_mask & small_mask] = 3
        out[iid] = cat
    return out

def transcript_cds_context(gtf=GTF, want_genes=None):
    """Same best-transcript selection as transcript_introns/transcript_exons
    (MANE_Select > Ensembl_canonical > longest), extended with CDS segments
    and start/stop-codon genomic positions for that SAME transcript -- used
    for in-frame PTC calling and P-site periodicity QC.

    Returns {gene_name: dict(chrom, strand, gene_id,
                              exons=[(s,e),...] genomic-sorted,
                              cds=[(s,e),...] genomic-sorted,
                              start_codon=int|None, stop_codon=int|None)}
    start_codon/stop_codon are the GENOMIC 1-based position of the
    transcript-5'-most nucleotide of that codon (a start/stop codon record
    can be split across a splice junction into 2 GTF lines; genomic
    5'-most = min(start) for + strand, max(end) for - strand).
    """
    tx_exons = defaultdict(list)
    tx_cds = defaultdict(list)
    tx_start = defaultdict(list)   # tid -> [(start,end), ...]
    tx_stop = defaultdict(list)
    tx_info = {}
    with open(gtf) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t")
            if f[2] not in ("exon", "transcript", "CDS", "start_codon", "stop_codon"):
                continue
            gn = _attr(f[8], "gene_name")
            if want_genes is not None and gn not in want_genes:
                continue
            tid = _attr(f[8], "transcript_id")
            if f[2] == "transcript":
                tag = f[8]
                score = 2 if "MANE_Select" in tag else (1 if "Ensembl_canonical" in tag else 0)
                tx_info[tid] = (gn, f[0], f[6], score, int(f[4]) - int(f[3]))
            elif f[2] == "exon":
                tx_exons[tid].append((int(f[3]), int(f[4])))
            elif f[2] == "CDS":
                tx_cds[tid].append((int(f[3]), int(f[4])))
            elif f[2] == "start_codon":
                tx_start[tid].append((int(f[3]), int(f[4])))
            elif f[2] == "stop_codon":
                tx_stop[tid].append((int(f[3]), int(f[4])))

    best = {}
    for tid, (gn, chrom, strand, score, length) in tx_info.items():
        key = (score, length)
        if gn not in best or key > best[gn][0]:
            best[gn] = (key, tid)

    out = {}
    for gn, (_, tid) in best.items():
        chrom, strand = tx_info[tid][1], tx_info[tid][2]
        exons = sorted(tx_exons.get(tid, []))
        cds = sorted(tx_cds.get(tid, []))
        starts = tx_start.get(tid, [])
        stops = tx_stop.get(tid, [])
        if strand == "+":
            start_codon = min(s for s, e in starts) if starts else None
            stop_codon = min(s for s, e in stops) if stops else None
        else:
            start_codon = max(e for s, e in starts) if starts else None
            stop_codon = max(e for s, e in stops) if stops else None
        out[gn] = dict(chrom=chrom, strand=strand, gene_id=None,
                        exons=exons, cds=cds,
                        start_codon=start_codon, stop_codon=stop_codon)
    return out

def cumulative_cds_length(ctx, pos):
    """1-based nt count from the first CDS base (the A of ATG) through and
    including genomic position `pos`, walking in TRANSCRIPT direction.
    Returns None if `pos` does not fall inside any CDS segment of this
    transcript (5'UTR, 3'UTR, or intronic)."""
    strand = ctx["strand"]
    cds = ctx["cds"]
    total = 0
    if strand == "+":
        for (s, e) in cds:
            if pos < s:
                break
            if pos <= e:
                return total + (pos - s + 1)
            total += e - s + 1
        return None
    else:
        for (s, e) in reversed(cds):
            if pos > e:
                break
            if pos >= s:
                return total + (e - pos + 1)
            total += e - s + 1
        return None

def to_bam_chrom(chrom):
    """GENCODE 'chrN' -> Ensembl-style BAM contig naming ('N', 'MT') used by SG-NEx BAMs."""
    if chrom == "chrM":
        return "MT"
    return chrom[3:] if chrom.startswith("chr") else chrom

def gene_type_spans(gtf=GTF, want_types=None):
    """Per-chrom sorted list of gene intervals restricted to `want_types`
    (a set of gene_type strings, e.g. {"snoRNA","miRNA"}). For overlap flags
    (e.g. small-RNA-host introns), not for masking.
    Returns {chrom: [(start,end,gene_id), ...] sorted}."""
    by = defaultdict(list)
    with open(gtf) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t")
            if f[2] != "gene":
                continue
            gt = _attr(f[8], "gene_type")
            if want_types is not None and gt not in want_types:
                continue
            by[f[0]].append((int(f[3]), int(f[4]), _attr(f[8], "gene_id")))
    for c in by:
        by[c].sort()
    return by

def overlaps_any_sorted(sorted_introns, spans_sorted):
    """Two-pointer sweep: for each (iid, istart, iend, _) in sorted_introns
    (sorted by istart), True if it overlaps ANY interval in spans_sorted
    (sorted by start, same chromosome). Returns {iid: bool}."""
    n = len(spans_sorted)
    lo = 0
    out = {}
    for (iid, istart, iend, _own) in sorted_introns:
        while lo < n and spans_sorted[lo][1] < istart:
            lo += 1
        hit = False
        j = lo
        while j < n and spans_sorted[j][0] <= iend:
            if spans_sorted[j][1] >= istart:
                hit = True
                break
            j += 1
        out[iid] = hit
    return out

def write_masked_bed(introns_with_id, exidx, bed_path):
    """introns_with_id: list of (intron_id, chrom, istart, iend, gene_id).
    Writes masked sub-intervals as BED (name=intron_id). Returns
    {intron_id: [(chrom,bedstart,bedend,length), ...]} for aggregation."""
    sub = defaultdict(list)
    rows = []
    for iid, chrom, istart, iend, gid in introns_with_id:
        for (s, e) in mask_intron(chrom, istart, iend, exidx, own_gene_id=gid):
            bs, be = s - 1, e
            rows.append((chrom, bs, be, iid))
            sub[iid].append((chrom, bs, be, be - bs))
    rows.sort(key=lambda r: (r[0], r[1]))
    with open(bed_path, "w") as fh:
        for chrom, bs, be, iid in rows:
            fh.write(f"{chrom}\t{bs}\t{be}\t{iid}\n")
    return sub

def aggregate_cov(sub_by_id, cov_map):
    """Length-weighted mean coverage over masked positions per intron_id."""
    out = {}
    for iid, parts in sub_by_id.items():
        num = den = 0.0
        for chrom, bs, be, ln in parts:
            c = cov_map.get((chrom, bs, be))
            if c is not None:
                num += c * ln; den += ln
        out[iid] = (num / den) if den else float("nan")
    return out
