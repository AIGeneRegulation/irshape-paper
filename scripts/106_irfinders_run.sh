#!/usr/bin/env bash
# IR benchmark PART 2: IRFinder-S BAM mode on ONE SG-NEx short-read replicate
# BAM (arg1 = full path). IRFinder's BAM mode requires the BAM sorted by
# name (NOT coordinate) -- SG-NEx genome BAMs ship coordinate-sorted+indexed,
# so we name-sort into a scratch copy first. SLURM only (real compute).
set -euo pipefail

ROOT=${IR_NMD_FATE_ROOT:-.}
REFDIR=$ROOT/data/processed/irfinders_ref_GRCh38_gencodeV44
BAM=$1
NAME=$(basename "$BAM" .bam)
SCRATCH=$ROOT/data/processed/irfinders_namesorted
OUT=$ROOT/results/irfinders_out/$NAME
mkdir -p "$SCRATCH" "$OUT"

NSBAM=$SCRATCH/${NAME}.namesorted.bam
echo "name-sorting $BAM -> $NSBAM"
samtools sort -n -@ "${SLURM_CPUS_PER_TASK:-8}" -o "$NSBAM" "$BAM"

echo "IRFinder -m BAM on $NSBAM -> $OUT"
IRFinder -m BAM -r "$REFDIR" -d "$OUT" -t "${SLURM_CPUS_PER_TASK:-8}" "$NSBAM"

rm -f "$NSBAM"
echo "done: $NAME"
ls -la "$OUT"
