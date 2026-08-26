#!/usr/bin/env python3
"""SHAPE Part 2 (SLURM, pysam) -- long-read coverage SHAPE per ground-truth class.

Confident-class assignment from results/shape_longread_labels_A549.tsv:
  total_informative = n_spanning + n_internal_end + n_spliced   (n_other excluded: ambiguous)
  MIN_INFORMATIVE = 15   (dRNA-sparsity-adjusted analogue of CLAUDE.md's short-read informative
                          -read floor of 20; chosen after inspecting the real histogram -- see
                          results/shape_characterization_summary.md Part 1 for the full table)
  DOMINANCE_FRAC  = 0.7  (>=70% of informative reads of one kind -> that class)
  RETENTION   : n_spanning   / total_informative >= DOMINANCE_FRAC
  IPA         : n_internal_end / total_informative >= DOMINANCE_FRAC
  SPLICED_DOM : n_spliced    / total_informative >= DOMINANCE_FRAC
  MIXED       : total_informative >= MIN_INFORMATIVE, no class dominates
  (below MIN_INFORMATIVE: not classified here -- "NO_LR_EVIDENCE" bucket handled in Part 3/4)

For RETENTION, IPA, and MIXED introns, recompute per-base LONG-READ coverage DIRECTLY FROM
THE BAMs using ALL overlapping primary alignments (NOT filtered to the reads that drove the
classification) -- this is the non-circular test: does aggregate depth actually look flat for
RETENTION-confident introns and cliffed for IPA-confident introns, independent of how those
introns were labelled.

Per intron: strand-orient the depth array 5'->3', trim OVERHANG bp off each end (our own
read-selection criteria distort the raw boundaries), then:
  uniformity   = 1 - CV  (CV = std/mean of trimmed depth; higher uniformity = flatter)
  cliff_mag    = largest single-step relative drop in a 5bp-smoothed depth trace
  cliff_pos    = genomic (1-based) position of that step
  mean_depth   = mean of trimmed depth (context for how noisy a sparse-read profile is)

Introns whose trimmed length < MIN_LEN_FOR_SHAPE are marked too_short (metrics blank) --
this feeds Part 5 negative space.

Output: results/shape_longread_profiles_A549.tsv
"""
import os, sys, glob, statistics
import numpy as np
import pysam
sys.path.insert(0, os.path.dirname(__file__))
import irlib

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
BAMDIR = os.environ.get("IR_LONGREAD_ROOT", ".") + "/data/raw/sgnex"
OVERHANG = 8
MIN_INFORMATIVE = 15
DOMINANCE_FRAC = 0.7
MIN_LEN_FOR_SHAPE = 20     # trimmed bp; below this, gradient/cliff/uniformity are not fit
SMOOTH_WIN = 5

bams = sorted(glob.glob(f"{BAMDIR}/SGNex_A549_directRNA_*.bam"))
handles = [pysam.AlignmentFile(b, "rb") for b in bams]
bam_chroms = set(handles[0].references)

# ---- load Part 1 labels, assign confident classes ----
rows = []
with open(f"{RES}/shape_longread_labels_A549.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        ns, nie, nsp = int(f[ci["n_spanning"]]), int(f[ci["n_internal_end"]]), int(f[ci["n_spliced"]])
        tot = ns + nie + nsp
        if tot < MIN_INFORMATIVE:
            continue
        if ns / tot >= DOMINANCE_FRAC:
            cls = "RETENTION"
        elif nie / tot >= DOMINANCE_FRAC:
            cls = "IPA"
        elif nsp / tot >= DOMINANCE_FRAC:
            cls = "SPLICED_DOM"
        else:
            cls = "MIXED"
        if cls == "SPLICED_DOM":
            continue   # not profiled here (Part 2 asks only about retention/IPA; MIXED kept for context)
        rows.append(dict(intron_id=f[ci["intron_id"]], gene=f[ci["gene"]], chrom=f[ci["chrom"]],
                          start=int(f[ci["start"]]), end=int(f[ci["end"]]), strand=f[ci["strand"]],
                          n_spanning=ns, n_internal_end=nie, n_spliced=nsp, total_informative=tot,
                          cls=cls,
                          internal_end_median_pos=f[ci["internal_end_median_pos"]]))

print(f"confident non-SPLICED_DOM introns to profile: {len(rows)} "
      f"(RETENTION={sum(1 for r in rows if r['cls']=='RETENTION')}, "
      f"IPA={sum(1 for r in rows if r['cls']=='IPA')}, "
      f"MIXED={sum(1 for r in rows if r['cls']=='MIXED')})", flush=True)

def depth_track(bchrom, lo, hi):
    """Sum aligned-base depth over [lo,hi) (0-based half-open) from ALL primary alignments."""
    arr = np.zeros(hi - lo, dtype=np.int32)
    for h in handles:
        try:
            it = h.fetch(bchrom, lo, hi)
        except ValueError:
            continue
        for r in it:
            if r.is_unmapped or r.is_secondary or r.is_supplementary:
                continue
            for (bs, be) in r.get_blocks():
                a = bs if bs > lo else lo
                b = be if be < hi else hi
                if b > a:
                    arr[a - lo: b - lo] += 1
    return arr

def smooth(arr, w):
    if len(arr) < w:
        return arr.astype(float)
    csum = np.cumsum(np.insert(arr, 0, 0.0))
    return (csum[w:] - csum[:-w]) / w

out = open(f"{RES}/shape_longread_profiles_A549.tsv", "w")
out.write("intron_id\tgene\tcls\ttotal_informative\ttrimmed_len\tmean_depth\t"
          "uniformity\tcliff_mag\tcliff_pos\tcliff_to_internal_end_median_dist\ttoo_short\n")

n_done = 0
for r in rows:
    lo = r["start"] - 1
    hi = r["end"]
    bchrom = irlib.to_bam_chrom(r["chrom"])
    if bchrom not in bam_chroms:
        continue
    arr = depth_track(bchrom, lo, hi)
    # strand-orient 5'->3': '+' keeps order (idx0=lo); '-' reverses (idx0=hi-1)
    if r["strand"] == "-":
        arr = arr[::-1]
    # trim OVERHANG off both ends (our own read-selection criteria bias the raw boundaries)
    trimmed = arr[OVERHANG: len(arr) - OVERHANG] if len(arr) > 2 * OVERHANG else []
    tlen = len(trimmed)
    if tlen < MIN_LEN_FOR_SHAPE:
        out.write(f"{r['intron_id']}\t{r['gene']}\t{r['cls']}\t{r['total_informative']}\t"
                  f"{tlen}\t\t\t\t\t\tTrue\n")
        n_done += 1
        continue
    trimmed = np.asarray(trimmed, dtype=float)
    mean_d = float(trimmed.mean())
    uniformity = ""
    if mean_d > 0:
        cv = float(trimmed.std()) / mean_d
        uniformity = max(0.0, 1.0 - cv)
    w = min(SMOOTH_WIN, tlen)
    sm = smooth(trimmed, w)
    if len(sm) > 1:
        before, after = sm[:-1], sm[1:]
        drop = (before - after) / np.maximum(before, 1.0)
        cliff_idx = int(np.argmax(drop))
        cliff_mag = float(drop[cliff_idx])
    else:
        cliff_idx, cliff_mag = 0, 0.0
    # convert smoothed-array index back to genomic position (1-based), accounting for
    # OVERHANG trim and strand orientation of the array
    off_in_trimmed = cliff_idx + (min(SMOOTH_WIN, tlen) // 2)
    off_in_arr = OVERHANG + off_in_trimmed
    if r["strand"] == "+":
        cliff_pos = lo + off_in_arr + 1
    else:
        cliff_pos = hi - off_in_arr
    ie_med = r["internal_end_median_pos"]
    dist = ""
    if ie_med != "":
        dist = abs(cliff_pos - int(float(ie_med)))
    out.write(f"{r['intron_id']}\t{r['gene']}\t{r['cls']}\t{r['total_informative']}\t"
              f"{tlen}\t{mean_d:.3f}\t{uniformity if uniformity=='' else f'{uniformity:.4f}'}\t"
              f"{cliff_mag:.4f}\t{cliff_pos}\t{dist}\tFalse\n")
    n_done += 1
    if n_done % 200 == 0:
        print(f"  ... {n_done}/{len(rows)} introns profiled", flush=True)

out.close()
for h in handles:
    h.close()
print(f"done: profiled {n_done} introns -> results/shape_longread_profiles_A549.tsv", flush=True)
