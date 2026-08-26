#!/usr/bin/env bash
# IR benchmark PART 1: build the IRFinder-S (bioconda irfinder=1.3.1, env
# irfinders-env -- NOT the bioinfo/IRFinder/2.0.1 module) reference from the
# SAME annotation irshape uses (GRCh38 primary_assembly + gencode.v44), so
# both tools share one intron universe. SLURM only: BuildRefProcess builds
# its own STAR genome index AND computes genome-wide mappability internally
# (synthetic 70bp reads stepped every 10bp) -- real compute, no network.
set -euo pipefail

ROOT=${IR_NMD_FATE_ROOT:-.}
GENOME_FA=$ROOT/tools/irshape/irshape-ref-GRCh38-gencodeV44/genome/GRCh38.primary_assembly.genome.fa
GTF=$ROOT/tools/irshape/irshape-ref-GRCh38-gencodeV44/annotation/gencode.v44.annotation.gtf
REFDIR=$ROOT/data/processed/irfinders_ref_GRCh38_gencodeV44

# BuildRefProcess requires a NEW/clean directory containing exactly
# genome.fa + transcripts.gtf (case-sensitive names).
rm -rf "$REFDIR"
mkdir -p "$REFDIR"
ln -s "$GENOME_FA" "$REFDIR/genome.fa"
ln -s "$GTF" "$REFDIR/transcripts.gtf"

echo "IRFinder version: $(IRFinder -v 2>&1)"
echo "building IRFinder-S reference -> $REFDIR"
IRFinder -m BuildRefProcess -r "$REFDIR" -t "${SLURM_CPUS_PER_TASK:-8}"

echo "=== reference files ==="
ls -la "$REFDIR/IRFinder/" 2>&1
for f in exclude.directional.bed exclude.omnidirectional.bed introns.unique.bed ref-cover.bed ref-read-continues.ref ref-sj.ref; do
    p="$REFDIR/IRFinder/$f"
    if [ -s "$p" ]; then
        echo "OK   $f ($(wc -l < "$p") lines)"
    else
        echo "FAIL $f is empty or missing"
    fi
done
echo "IRFinder-S reference build complete."
