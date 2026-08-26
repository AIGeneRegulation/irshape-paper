#!/usr/bin/env bash
# IR benchmark PART 4: run irshape (full engine, genome-wide) on A549's
# EXISTING recount3 whole-cell bigWigs, for direct comparison against
# results/irshape_bamcov_A549.tsv (same engine, same intron universe,
# different coverage/junction source) -- confirms the recount3 path loses
# nothing vs BAM-derived coverage.
set -euo pipefail

ROOT=${IR_NMD_FATE_ROOT:-.}
REF=$ROOT/tools/irshape/irshape-ref-GRCh38-gencodeV44
BW=$ROOT/data/raw/a549_fraction
JNC=$BW/junctions_wholecell_pooled.tsv
OUT=$ROOT/results/irshape_recount3_A549.tsv

BIGWIGS=$BW/SRR5048137.bw,$BW/SRR5048138.bw,$BW/SRR5048143.bw,$BW/SRR5048144.bw

irshape run --ref-dir "$REF" --input recount3 \
    --bigwigs "$BIGWIGS" \
    --junctions "$JNC" \
    --out "$OUT"
echo "wrote $OUT"
wc -l "$OUT"
