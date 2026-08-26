#!/usr/bin/env python3
"""IR benchmark PART 2: pool IRFinder-S per-replicate BAM-mode output into one
per-line table, joined onto our gencode.v44 intron_id via exact (chrom,start,end)
match (IRFinder BED coords -> 1-based inclusive: start = Start+1, end = End).

Pooling convention (matches project-wide mean-across-replicates convention,
irshape's CoverageAdapter docstring): pool the RAW per-replicate quantities
(IntronDepth, SpliceLeft/Right/Exact, ExonToIntronReads{Left,Right}) by mean,
then RECOMPUTE IRratio from the pooled quantities -- not a mean of per-
replicate IRratios.

Usage: 107_irfinders_pool.py <line>
Reads data/external/benchmark_irfinders/sgnex_bam_manifest.tsv for that
line's replicate BAM names, results/irfinders_out/<bam_name>/IRFinder-IR-
{dir,nondir}.txt for each, and the shared intron_universe.tsv.gz for the
chrom/coord -> intron_id join.
Writes results/irfinders_pooled_<line>.tsv.
"""
import gzip
import os
import sys

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
MANIFEST = f"{ROOT}/data/external/benchmark_irfinders/sgnex_bam_manifest_chr.tsv"
UNIVERSE = f"{ROOT}/tools/irshape/irshape-ref-GRCh38-gencodeV44/intron_universe/intron_universe.tsv.gz"
OUTDIR = f"{ROOT}/results/irfinders_out"

COLS = ["Chr", "Start", "End", "GeneOrWarn", "Null", "Strand", "ExcludedBases",
        "Coverage", "IntronDepth", "Intron25", "Intron50", "Intron75",
        "ExonToIntronReadsLeft", "ExonToIntronReadsRight",
        "IntronDepthFirst50bp", "IntronDepthLast50bp",
        "SpliceLeft", "SpliceRight", "SpliceExact", "IRratio", "Warnings"]


def load_universe():
    lookup = {}
    with gzip.open(UNIVERSE, "rt") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        ci = {n: i for i, n in enumerate(header)}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            chrom, start, end = f[ci["chrom"]], int(f[ci["start"]]), int(f[ci["end"]])
            lookup[(chrom, start, end)] = f[ci["intron_id"]]
    return lookup


def find_output_file(bam_name):
    d = f"{OUTDIR}/{bam_name}"
    for fname in ("IRFinder-IR-dir.txt", "IRFinder-IR-nondir.txt"):
        p = os.path.join(d, fname)
        if os.path.exists(p) and os.path.getsize(p) > 0:
            return p
    raise FileNotFoundError(f"no non-empty IRFinder-IR-{{dir,nondir}}.txt under {d}")


def read_irfinder_output(path, universe):
    rows = {}
    with open(path) as fh:
        first = fh.readline()
        if not first.startswith("Chr\t"):
            fh.seek(0)
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) < 21 or f[0] == "Chr":
                continue
            chrom = f[0]
            start1 = int(f[1]) + 1
            end = int(f[2])
            iid = universe.get((chrom, start1, end))
            if iid is None:
                continue
            rows[iid] = dict(
                intron_depth=float(f[8]),
                exon_to_intron_left=float(f[12]),
                exon_to_intron_right=float(f[13]),
                splice_left=float(f[16]),
                splice_right=float(f[17]),
                splice_exact=float(f[18]),
            )
    return rows


def main():
    line = sys.argv[1]
    universe = load_universe()
    print(f"intron universe: {len(universe)} introns", flush=True)

    reps = []
    with open(MANIFEST) as fh:
        header = fh.readline().rstrip("\n").split("\t")
        ci = {n: i for i, n in enumerate(header)}
        for l in fh:
            f = l.rstrip("\n").split("\t")
            if f[ci["line"]] == line:
                bam_name = os.path.basename(f[ci["bam_path"]])[:-4]
                reps.append(bam_name)
    if not reps:
        sys.exit(f"no replicates found for line={line}")
    print(f"line={line}: replicates={reps}", flush=True)

    per_rep = []
    for bam_name in reps:
        p = find_output_file(bam_name)
        rep_rows = read_irfinder_output(p, universe)
        print(f"  {bam_name}: {len(rep_rows)} introns matched from {p}", flush=True)
        per_rep.append(rep_rows)

    all_iids = set()
    for r in per_rep:
        all_iids |= set(r.keys())

    out_path = f"{ROOT}/results/irfinders_pooled_{line}.tsv"
    with open(out_path, "w") as out:
        out.write("intron_id\tintron_depth\texon_to_intron_left\texon_to_intron_right\t"
                   "splice_left\tsplice_right\tsplice_exact\tIRratio\tn_reps\n")
        n_written = 0
        for iid in sorted(all_iids):
            vals = [r[iid] for r in per_rep if iid in r]
            n = len(vals)
            mean = lambda k: sum(v[k] for v in vals) / n
            ai = mean("intron_depth")
            el = mean("exon_to_intron_left")
            er = mean("exon_to_intron_right")
            sl = mean("splice_left")
            sr = mean("splice_right")
            se = mean("splice_exact")
            ae = max(sl, sr)
            irratio = ai / (ai + ae) if (ai + ae) > 0 else 0.0
            out.write(f"{iid}\t{ai:.4f}\t{el:.4f}\t{er:.4f}\t{sl:.4f}\t{sr:.4f}\t{se:.4f}\t{irratio:.6f}\t{n}\n")
            n_written += 1
    print(f"wrote {n_written} pooled introns -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
