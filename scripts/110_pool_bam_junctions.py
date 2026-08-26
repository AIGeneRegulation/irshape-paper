#!/usr/bin/env python3
"""IR benchmark PART 3: pool per-replicate BAM-derived junction counts
(109_bam_junction_counts.py output) into ONE irshape-format --junctions TSV
per line (intron_id, splice_left, splice_right, splice_exact -- mean across
replicates, matching CoverageAdapter's documented pooling convention;
missing-from-a-replicate treated as 0, since 109 only persists nonzero rows).

Usage: 110_pool_bam_junctions.py <line>
Writes data/processed/sgnex_bam_junctions/junctions_<line>_pooled.tsv
"""
import os
import sys

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
MANIFEST = f"{ROOT}/data/external/benchmark_irfinders/sgnex_bam_manifest_chr.tsv"
JDIR = f"{ROOT}/data/processed/sgnex_bam_junctions"


def read_counts(path):
    d = {}
    with open(path) as fh:
        header = fh.readline()
        for line in fh:
            f = line.rstrip("\n").split("\t")
            d[f[0]] = (int(f[1]), int(f[2]), int(f[3]))
    return d


def main():
    line = sys.argv[1]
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
    print(f"line={line}: pooling replicates {reps}", flush=True)

    per_rep = [read_counts(f"{JDIR}/{r}.tsv") for r in reps]
    n = len(per_rep)
    all_iids = set()
    for d in per_rep:
        all_iids |= set(d.keys())

    out_path = f"{JDIR}/junctions_{line}_pooled.tsv"
    with open(out_path, "w") as out:
        out.write("intron_id\tsplice_left\tsplice_right\tsplice_exact\n")
        for iid in sorted(all_iids):
            sl = sum(d.get(iid, (0, 0, 0))[0] for d in per_rep) / n
            sr = sum(d.get(iid, (0, 0, 0))[1] for d in per_rep) / n
            se = sum(d.get(iid, (0, 0, 0))[2] for d in per_rep) / n
            out.write(f"{iid}\t{sl:.4f}\t{sr:.4f}\t{se:.4f}\n")
    print(f"wrote {len(all_iids)} introns -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
