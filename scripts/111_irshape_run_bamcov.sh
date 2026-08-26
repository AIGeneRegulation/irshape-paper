#!/usr/bin/env bash
# IR benchmark PART 3: run irshape (full engine, default genome-wide scope)
# on coverage DERIVED FROM the SG-NEx short-read BAMs -- megadepth bigWigs
# (108/115) + BAM-CIGAR-derived junction counts (109/110), pooled across
# this line's 3 replicates. This is the coverage-only path: no read-level
# IR quantification happens here, irshape only ever sees per-base coverage
# + junction depths, exactly like the recount3 path. Requires the
# irshape package (pip -e installed into ir-longread env).
set -euo pipefail

ROOT=${IR_NMD_FATE_ROOT:-.}
LINE=$1
REF=$ROOT/tools/irshape/irshape-ref-GRCh38-gencodeV44
MANIFEST=$ROOT/data/external/benchmark_irfinders/sgnex_bam_manifest_chr.tsv
BAMCOV=$ROOT/data/processed/sgnex_bamcov
JNC=$ROOT/data/processed/sgnex_bam_junctions/junctions_${LINE}_pooled.tsv
OUT=$ROOT/results/irshape_bamcov_${LINE}.tsv

BIGWIGS=$(python3 - "$LINE" "$MANIFEST" "$BAMCOV" <<'PYEOF'
import sys
line, manifest, bamcov = sys.argv[1], sys.argv[2], sys.argv[3]
paths = []
with open(manifest) as fh:
    header = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(header)}
    for l in fh:
        f = l.rstrip("\n").split("\t")
        if f[ci["line"]] == line:
            import os
            name = os.path.basename(f[ci["bam_path"]])[:-4]
            paths.append(f"{bamcov}/{name}.all.bw")
print(",".join(paths))
PYEOF
)

echo "line=$LINE bigwigs=$BIGWIGS junctions=$JNC"
irshape run --ref-dir "$REF" --input recount3 \
    --bigwigs "$BIGWIGS" \
    --junctions "$JNC" \
    --out "$OUT"
echo "wrote $OUT"
wc -l "$OUT"
