#!/usr/bin/env bash
# Contig-naming fix: SG-NEx BAMs ship with Ensembl-style contig names
# (1, 10, ... X, Y, MT plus chrIS spike-in) but our gencode.v44 reference
# uses UCSC names (chr1, chr2, ... chrM). Every interval lookup against
# the reference silently missed, so IRFinder-S and irshape both reported
# zero everywhere. Fix: rewrite ONLY the primary-assembly @SQ names in the
# header (1->chr1 ... 22->chr22, X->chrX, Y->chrY, MT->chrM) via
# samtools reheader (no re-alignment); leave other contigs (scaffolds,
# chrIS) untouched since they're already outside our intron universe.
# BAM (arg1 = full path to ORIGINAL bam). SLURM only (reheader + index
# stream the whole BAM body -- real compute).
set -euo pipefail

BAM=$1
LINE=$(basename "$(dirname "$BAM")")
NAME=$(basename "$BAM" .bam)
OUTDIR=${IR_NMD_FATE_ROOT:-.}/data/raw/sgnex_shortread_chr/$LINE
mkdir -p "$OUTDIR"

OUT_BAM=$OUTDIR/${NAME}.bam
HDR=$OUTDIR/${NAME}.newheader.sam

echo "rewriting header: $BAM -> $HDR"
samtools view -H "$BAM" | sed -E '
  s/^(@SQ\tSN:)MT(\t)/\1chrM\2/;
  s/^(@SQ\tSN:)([0-9]+|X|Y)(\t)/\1chr\2\3/
' > "$HDR"

echo "reheadering -> $OUT_BAM"
samtools reheader "$HDR" "$BAM" > "$OUT_BAM"

echo "indexing $OUT_BAM"
samtools index -@ "${SLURM_CPUS_PER_TASK:-4}" "$OUT_BAM"

echo "=== idxstats $OUT_BAM ==="
samtools idxstats "$OUT_BAM" | tee "$OUTDIR/${NAME}.idxstats.txt"

MAPPED_CHR=$(awk -F'\t' '$1 ~ /^chr([0-9]+|[XYM])$/ {s+=$3} END{print s+0}' "$OUTDIR/${NAME}.idxstats.txt")
echo "total mapped reads on chr-named primary contigs: $MAPPED_CHR"
if [ "$MAPPED_CHR" -le 0 ]; then
    echo "FAIL: no mapped reads on any chr-named contig after reheader" >&2
    exit 1
fi

rm -f "$HDR"
echo "done: $NAME"
