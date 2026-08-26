#!/usr/bin/env bash
# IR benchmark PART 3: derive per-base coverage from ONE SG-NEx short-read
# BAM (arg1 = full path) via megadepth --bigwig -- the coverage-only path,
# no read-level IR quantification. This is the SAME megadepth base-sum
# convention recount3's own bigWigs use (default settings, all primary
# alignments, no mapq/uniqueness filter), so the BAM-derived bigWig is
# directly comparable to a recount3 bigWig for the same sample. SLURM only.
set -euo pipefail

ROOT=${IR_NMD_FATE_ROOT:-.}
BAM=$1
NAME=$(basename "$BAM" .bam)
OUTDIR=$ROOT/data/processed/sgnex_bamcov
mkdir -p "$OUTDIR"

MEGADEPTH=${MEGADEPTH_BIN:-megadepth}
echo "megadepth --bigwig on $BAM"
"$MEGADEPTH" "$BAM" --bigwig --prefix "$OUTDIR/$NAME" --threads "${SLURM_CPUS_PER_TASK:-4}"
ls -la "$OUTDIR/${NAME}"*
echo "done: $NAME"
