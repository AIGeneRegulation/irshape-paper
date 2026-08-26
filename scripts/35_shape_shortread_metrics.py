#!/usr/bin/env python3
"""SHAPE Part 3 (SLURM, megadepth + local recount3 A549 bigwigs) -- matched
SHORT-READ coverage-shape metrics, corrected mask, for the same long-read-
informed intron panel as Parts 1-2 plus a sampled background so Part 4 can
test the "high SR signal, no LR retention" nascent-inference question too.

Reuses, per CLAUDE.md ("reuse results/intron_universe.tsv and irlib.py"):
  - data/raw/a549_fraction/*.bw            local A549 bigwigs (already fetched
                                            on login in a prior phase -- SLURM
                                            compute only, no network here)
  - data/raw/a549_fraction/junctions_genomewide.tsv   snaptron srav3h junction
                                            depth for the 4 A549 rails, already
                                            parsed from the flat MM/RR/ID files
                                            (NOT a fresh snaptron REST loop)
  - data/processed/universe_flank.bed      genome-wide flank-exon BED (corrected
                                            mask universe), for the mandatory
                                            flanking-exon-coverage>=10 filter

Panel = ALL RETENTION/IPA/MIXED confident introns (same MIN_INFORMATIVE=15,
DOMINANCE_FRAC=0.7 as script 34) + a random sample (seed=42) of 4000 SPLICED_DOM
and 4000 NO_LR_EVIDENCE (total_informative<15) introns -- sampled, not
exhaustive, purely for compute cost; sizes are fixed constants and reported
in results/shape_characterization_summary.md, not silently dropped.

Shape metrics per intron, over the CORRECTED-masked intron body, binned into
NBIN = clip(raw_length // 30, 10, 40) transcript-5'->3'-oriented bins (adaptive
so long introns get finer position resolution for cliff-matching against the
long-read internal-end position, short introns still get >=10 bins):
  gradient_score : slope of bin coverage vs bin index / mean coverage (relative
                   decline per bin; negative = 5'->3' decline = nascent signature)
  cliff_score    : largest single-step relative drop between ADJACENT VALID bins
  cliff_pos      : genomic (1-based) position of that step (bin boundary midpoint)
  uniformity     : 1 - coefficient_of_variation over valid bins
A bin is "valid" if >=MIN_BIN_FRAC of its raw span survives the corrected mask.
Introns with raw_length<50 or <5 valid bins are flagged insufficient_bins and
get blank metrics (negative-space input, not dropped).

Output: results/shape_shortread_metrics_A549.tsv
"""
import os, sys, gzip, random, statistics
sys.path.insert(0, os.path.dirname(__file__))
import irlib

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
RAWDIR = f"{ROOT}/data/raw/a549_fraction"
PROC = f"{ROOT}/data/processed"

MIN_INFORMATIVE = 15
DOMINANCE_FRAC = 0.7
N_SAMPLE_SPLICED_DOM = 4000
N_SAMPLE_NO_LR = 4000
SEED = 42
MIN_BIN_FRAC = 0.5
MIN_RAW_LEN = 50
MIN_VALID_BINS = 5

ALL_SRR = irlib.A549["nucleus"]["srr"] + irlib.A549["cytosol"]["srr"]
ALL_RAIL = irlib.A549["nucleus"]["rail"] + irlib.A549["cytosol"]["rail"]

# ---- 1. load Part 1 labels, assign classes, build panel ----
rows_by_cls = {"RETENTION": [], "IPA": [], "MIXED": [], "SPLICED_DOM": [], "NO_LR_EVIDENCE": []}
with open(f"{RES}/shape_longread_labels_A549.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        ns, nie, nsp = int(f[ci["n_spanning"]]), int(f[ci["n_internal_end"]]), int(f[ci["n_spliced"]])
        tot = ns + nie + nsp
        rec = dict(intron_id=f[ci["intron_id"]], gene=f[ci["gene"]], chrom=f[ci["chrom"]],
                   start=int(f[ci["start"]]), end=int(f[ci["end"]]), strand=f[ci["strand"]],
                   lr_total_informative=tot)
        if tot < MIN_INFORMATIVE:
            rec["lr_cls"] = "NO_LR_EVIDENCE"
        elif ns / tot >= DOMINANCE_FRAC:
            rec["lr_cls"] = "RETENTION"
        elif nie / tot >= DOMINANCE_FRAC:
            rec["lr_cls"] = "IPA"
        elif nsp / tot >= DOMINANCE_FRAC:
            rec["lr_cls"] = "SPLICED_DOM"
        else:
            rec["lr_cls"] = "MIXED"
        rows_by_cls[rec["lr_cls"]].append(rec)

random.seed(SEED)
panel = (rows_by_cls["RETENTION"] + rows_by_cls["IPA"] + rows_by_cls["MIXED"]
         + random.sample(rows_by_cls["SPLICED_DOM"], min(N_SAMPLE_SPLICED_DOM, len(rows_by_cls["SPLICED_DOM"])))
         + random.sample(rows_by_cls["NO_LR_EVIDENCE"], min(N_SAMPLE_NO_LR, len(rows_by_cls["NO_LR_EVIDENCE"]))))
print(f"panel: {len(panel)} introns "
      f"(RETENTION={len(rows_by_cls['RETENTION'])}, IPA={len(rows_by_cls['IPA'])}, "
      f"MIXED={len(rows_by_cls['MIXED'])}, "
      f"SPLICED_DOM sampled={min(N_SAMPLE_SPLICED_DOM,len(rows_by_cls['SPLICED_DOM']))}/{len(rows_by_cls['SPLICED_DOM'])}, "
      f"NO_LR_EVIDENCE sampled={min(N_SAMPLE_NO_LR,len(rows_by_cls['NO_LR_EVIDENCE']))}/{len(rows_by_cls['NO_LR_EVIDENCE'])})",
      flush=True)

panel_iids = {r["intron_id"] for r in panel}
panel_genes = {r["gene"] for r in panel}

# ---- 2. gene_id lookup (for corrected-mask own-gene exclusion) ----
spans = irlib.gene_spans(want_genes=panel_genes)
for r in panel:
    r["gene_id"] = spans.get(r["gene"], (None, None, None, None, None))[4]
panel = [r for r in panel if r["gene_id"] is not None]

# ---- 3. corrected mask (genome-scale sweep, same as script 16) ----
print("building exon index...", flush=True)
exidx = irlib.exon_index()
by_chrom = {}
for r in panel:
    by_chrom.setdefault(r["chrom"], []).append((r["intron_id"], r["start"], r["end"], r["gene_id"]))
free_of = {}   # iid -> [(s,e)] 1-based inclusive unmasked sub-intervals
for chrom, items in by_chrom.items():
    items.sort(key=lambda t: t[1])
    masked = irlib.mask_introns_sorted(items, exidx.get(chrom, []))
    free_of.update(masked)
print(f"masked {len(free_of)} panel introns", flush=True)

# ---- 4. adaptive NBIN raw genomic bins x intersect with mask -> BED rows ----
def intersect(a_s, a_e, intervals):
    """Sum of overlap length + kept sub-ranges of [a_s,a_e] (1-based incl) vs sorted intervals."""
    kept = []
    tot = 0
    for (s, e) in intervals:
        if e < a_s:
            continue
        if s > a_e:
            break
        cs, ce = max(s, a_s), min(e, a_e)
        if ce >= cs:
            kept.append((cs, ce))
            tot += ce - cs + 1
    return tot, kept

bed_rows = []       # (chrom, bs, be, "iid#bin")
bin_raw_len = {}     # (iid,bin) -> raw bin length
nbin_of = {}         # iid -> nbin used
for r in panel:
    iid, chrom, istart, iend = r["intron_id"], r["chrom"], r["start"], r["end"]
    L = iend - istart + 1
    if L < MIN_RAW_LEN:
        nbin_of[iid] = 0
        continue
    nbin = max(10, min(40, L // 30))
    nbin_of[iid] = nbin
    free = free_of.get(iid, [(istart, iend)])
    for b in range(nbin):
        bs_g = istart + (b * L) // nbin
        be_g = istart + ((b + 1) * L) // nbin - 1
        if b == nbin - 1:
            be_g = iend
        raw_len = be_g - bs_g + 1
        bin_raw_len[(iid, b)] = raw_len
        _, kept = intersect(bs_g, be_g, free)
        for (s, e) in kept:
            bed_rows.append((chrom, s - 1, e, f"{iid}#{b}"))

bed_rows.sort(key=lambda x: (x[0], x[1]))
bin_bed = f"{PROC}/shape_shortread_bins.bed"
with open(bin_bed, "w") as fh:
    for chrom, bs, be, name in bed_rows:
        fh.write(f"{chrom}\t{bs}\t{be}\t{name}\n")
print(f"binned BED: {len(bed_rows)} intervals across {len(nbin_of)} introns", flush=True)

# ---- 5. flank BED, filtered to panel (reuse genome-wide universe_flank.bed) ----
flank_bed = f"{PROC}/shape_shortread_flank.bed"
n_flank = 0
with open(f"{PROC}/universe_flank.bed") as fin, open(flank_bed, "w") as fout:
    for line in fin:
        f = line.rstrip("\n").split("\t")
        iid = f[3].split("|", 1)[1]
        if iid in panel_iids:
            fout.write(line)
            n_flank += 1
print(f"flank BED (panel-filtered): {n_flank} intervals", flush=True)

# ---- 6. megadepth over the 4 local A549 bigwigs (SLURM compute, local files) ----
bin_cov_per_srr = []     # list of {(chrom,bs,be): mean}
flank_cov_per_srr = []
for srr in ALL_SRR:
    bw = f"{RAWDIR}/{srr}.bw"
    bin_cov_per_srr.append(irlib.megadepth_mean(bw, bin_bed, timeout=1800))
    flank_cov_per_srr.append(irlib.megadepth_mean(bw, flank_bed, timeout=1800))
    print(f"  megadepth {srr}: bins={len(bin_cov_per_srr[-1])} flank={len(flank_cov_per_srr[-1])}",
          flush=True)

# aggregate bin coverage: per (chrom,bs,be) mean across 4 SRRs -> then attribute back via bed_rows
interval_mean = {}
for key in set().union(*[d.keys() for d in bin_cov_per_srr]):
    vals = [d[key] for d in bin_cov_per_srr if key in d and d[key] == d[key]]
    interval_mean[key] = statistics.mean(vals) if vals else float("nan")

bin_cov = {}   # (iid,bin) -> length-weighted mean coverage
bin_parts = {}
for chrom, bs, be, name in bed_rows:
    iid, b = name.rsplit("#", 1)
    b = int(b)
    bin_parts.setdefault((iid, b), []).append(((chrom, bs, be), be - bs))
for key, parts in bin_parts.items():
    num = den = 0.0
    for (ivl, ln) in parts:
        c = interval_mean.get(ivl)
        if c is not None and c == c:
            num += c * ln; den += ln
    bin_cov[key] = (num / den) if den else float("nan")

# flank coverage per intron (length-weighted mean across its flank sub-intervals, then across SRRs)
flank_interval_mean = {}
for key in set().union(*[d.keys() for d in flank_cov_per_srr]):
    vals = [d[key] for d in flank_cov_per_srr if key in d and d[key] == d[key]]
    flank_interval_mean[key] = statistics.mean(vals) if vals else float("nan")
flank_parts = {}
with open(flank_bed) as fh:
    for line in fh:
        f = line.rstrip("\n").split("\t")
        chrom, bs, be = f[0], int(f[1]), int(f[2])
        iid = f[3].split("|", 1)[1]
        flank_parts.setdefault(iid, []).append(((chrom, bs, be), be - bs))
flank_cov = {}
for iid, parts in flank_parts.items():
    num = den = 0.0
    for (ivl, ln) in parts:
        c = flank_interval_mean.get(ivl)
        if c is not None and c == c:
            num += c * ln; den += ln
    flank_cov[iid] = (num / den) if den else float("nan")

# ---- 7. junction depth (reuse pre-parsed flat file, no snaptron REST loop) ----
jnc = {}
with open(f"{RAWDIR}/junctions_genomewide.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    rail_cols = [i for i, h in enumerate(hdr) if h.startswith("jnc_")]
    for line in fh:
        f = line.rstrip("\n").split("\t")
        if f[0] in panel_iids:
            vals = [int(f[i]) for i in rail_cols]
            jnc[f[0]] = statistics.mean(vals)

# ---- 8. per-intron shape metrics from the binned profile ----
def linreg_slope(xs, ys):
    n = len(xs)
    mx = sum(xs) / n; my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0

out = open(f"{RES}/shape_shortread_metrics_A549.tsv", "w")
out.write("intron_id\tgene\tchrom\tstart\tend\tstrand\tlr_cls\tlr_total_informative\t"
          "sr_jnc\tsr_flank_cov\thigh_conf\tn_bins\tn_valid_bins\tmean_cov\t"
          "gradient_score\tcliff_score\tcliff_pos\tuniformity\tinsufficient_bins\n")

n_written = 0
for r in panel:
    iid, chrom, istart, iend, strand = r["intron_id"], r["chrom"], r["start"], r["end"], r["strand"]
    nbin = nbin_of.get(iid, 0)
    sr_jnc = jnc.get(iid, 0.0)
    sr_flank = flank_cov.get(iid, float("nan"))
    high_conf = (sr_jnc >= 20 and sr_flank == sr_flank and sr_flank >= 10)

    if nbin == 0:
        out.write(f"{iid}\t{r['gene']}\t{chrom}\t{istart}\t{iend}\t{strand}\t{r['lr_cls']}\t"
                   f"{r['lr_total_informative']}\t{sr_jnc:.2f}\t"
                   f"{sr_flank if sr_flank!=sr_flank else f'{sr_flank:.3f}'}\t{high_conf}\t"
                   f"0\t0\t\t\t\t\t\tTrue\n")
        n_written += 1
        continue

    L = iend - istart + 1
    profile = []   # genomic order, bin index 0..nbin-1
    for b in range(nbin):
        raw_len = bin_raw_len.get((iid, b), 0)
        cov = bin_cov.get((iid, b), float("nan"))
        valid = (raw_len > 0) and (cov == cov)
        # bin genomic midpoint (1-based)
        bs_g = istart + (b * L) // nbin
        be_g = istart + ((b + 1) * L) // nbin - 1
        if b == nbin - 1:
            be_g = iend
        mid = (bs_g + be_g) // 2
        profile.append((valid, cov, mid))

    # strand-orient 5'->3'
    if strand == "-":
        profile = profile[::-1]

    valid_idx = [i for i, (v, c, m) in enumerate(profile) if v]
    n_valid = len(valid_idx)
    if L < MIN_RAW_LEN or n_valid < MIN_VALID_BINS:
        out.write(f"{iid}\t{r['gene']}\t{chrom}\t{istart}\t{iend}\t{strand}\t{r['lr_cls']}\t"
                   f"{r['lr_total_informative']}\t{sr_jnc:.2f}\t"
                   f"{sr_flank if sr_flank!=sr_flank else f'{sr_flank:.3f}'}\t{high_conf}\t"
                   f"{nbin}\t{n_valid}\t\t\t\t\t\tTrue\n")
        n_written += 1
        continue

    xs = list(range(n_valid))
    ys = [profile[i][1] for i in valid_idx]
    mean_cov = statistics.mean(ys)
    slope = linreg_slope(xs, ys)
    gradient_score = slope / mean_cov if mean_cov > 0 else 0.0
    sd = statistics.pstdev(ys)
    uniformity = max(0.0, 1.0 - sd / mean_cov) if mean_cov > 0 else 0.0

    cliff_score, cliff_pos = 0.0, ""
    for k in range(n_valid - 1):
        before, after = ys[k], ys[k + 1]
        denom = max(before, 1.0)
        drop = (before - after) / denom
        if drop > cliff_score:
            cliff_score = drop
            i_before = valid_idx[k]; i_after = valid_idx[k + 1]
            cliff_pos = (profile[i_before][2] + profile[i_after][2]) // 2

    out.write(f"{iid}\t{r['gene']}\t{chrom}\t{istart}\t{iend}\t{strand}\t{r['lr_cls']}\t"
               f"{r['lr_total_informative']}\t{sr_jnc:.2f}\t"
               f"{sr_flank if sr_flank!=sr_flank else f'{sr_flank:.3f}'}\t{high_conf}\t"
               f"{nbin}\t{n_valid}\t{mean_cov:.3f}\t{gradient_score:.5f}\t{cliff_score:.4f}\t"
               f"{cliff_pos}\t{uniformity:.4f}\tFalse\n")
    n_written += 1
    if n_written % 1000 == 0:
        print(f"  ... {n_written}/{len(panel)} introns", flush=True)

out.close()
os.remove(bin_bed)
os.remove(flank_bed)
print(f"done: wrote {n_written} rows -> results/shape_shortread_metrics_A549.tsv", flush=True)
