#!/usr/bin/env bash
# STEP 0.6-recon — LOGIN NODE, LIGHT CHECKS ONLY.
# No heavy download (no VASTDB tarball, no FASTQ, no repo clone/build). No compute.
# Purpose: scope the vast-tools + VIPER (SF-activity observational arm) heavy build --
# what raw-read access, VASTDB, and tool install actually require, and which GTEx
# tissues to target. Small flat-file/metadata fetches only (recount3 GTEx project
# metadata, 221KB gz) and read-only version/module/conda queries.

set -uo pipefail
WD=${IR_NMD_FATE_ROOT:-.}
cd "$WD"

echo "=== 1. RAW READS: local GTEx FASTQ/BAM inventory ==="
echo "-- project + sibling dirs --"
find "${IR_NMD_FATE_ROOT:-.}/.." -maxdepth 5 -iname "*gtex*fastq*" -o -iname "*gtex*.bam" 2>/dev/null
echo "(none found above => confirmed: only recount3-derived GTEx summary data exists"
echo " elsewhere on disk -- eQTL/genotype/TPM/junction .gct in splicing-embeddings/data/raw/gtex,"
echo " NOT raw reads. No GTEx FASTQ/BAM anywhere under the project root.)"
echo ""

echo "=== 1b. dbGaP token status ==="
ls -la ~/.ncbi/ 2>&1
echo "-- .ngc repository key search --"
find / -maxdepth 6 -iname "*.ngc" 2>/dev/null
echo "(no .ngc found => dbGaP repository key NOT configured; matches CLAUDE.md note.)"
echo ""

echo "=== 2. VASTDB (hg38/Hs2) on disk? ==="
find "${IR_NMD_FATE_ROOT:-.}/.." -maxdepth 6 -iname "*vastdb*" -o -iname "*vast-tools*" 2>/dev/null
echo "(none found above => not installed.)"
echo "-- upstream size/version (README fetch only, no download) --"
curl -sL "https://raw.githubusercontent.com/vastgroup/vast-tools/master/README.md" \
  | grep -A3 "Current version:   \[vastdb.hs2"
echo ""

echo "=== 3. vast-tools install path check (queries only, no build) ==="
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
echo "-- conda: vast-tools itself (expect: not packaged) --"
conda search -c bioconda "vast-tools*" 2>&1 | tail -5
echo "-- conda: bowtie 1.x (vast-tools dep) --"
conda search -c bioconda "bowtie=1.*" 2>&1 | grep -E "^bowtie" | tail -3
echo "-- module: bowtie --"
module avail 2>&1 | grep -i bowtie
echo "-- module: R --"
module avail 2>&1 | grep -i "statistics/R"
echo "-- perl --"
perl -v 2>&1 | grep "This is perl"
echo "-- conda: bioconductor-viper (R VIPER) --"
conda search -c bioconda -c conda-forge "bioconductor-viper" 2>&1 | grep "^bioconductor-viper" | tail -3
echo "-- pypi: viper-in-python (pyviper) --"
pip index versions viper-in-python 2>&1 | head -2
echo ""

echo "=== 4. TISSUE PICK: GTEx sample counts per candidate tissue (recount3 project metadata) ==="
TMPMD=/tmp/gtex.recount_project.MD.gz
curl -sL -o "$TMPMD" "https://recount-opendata.s3.amazonaws.com/recount3/release/human/data_sources/gtex/metadata/gtex.recount_project.MD.gz"
ls -la "$TMPMD"
echo "-- full tissue breakdown --"
zcat "$TMPMD" | tail -n +2 | cut -f3 | sort | uniq -c | sort -rn
echo ""
echo "-- candidate 5 (proliferation/SF-expression contrast) --"
for T in BRAIN BLOOD MUSCLE TESTIS LIVER; do
  N=$(zcat "$TMPMD" | tail -n +2 | awk -F'\t' -v t="$T" '$3==t' | wc -l)
  echo "$T : n_samples=$N"
done
rm -f "$TMPMD"
echo ""

echo "=== 5. NON-ENCORE (ENASFS) network factor coverage (already-cloned tools/viper_splicing) ==="
NETDIR="$WD/tools/viper_splicing/data/empirical_sf_networks-EX"
for f in ENASFS-metaexperiment0 ENASFS-metaexperiment1 ENASFS-metaexperiment2 ENASFS-metaexperiment3; do
  FILE="$NETDIR/${f}-delta_psi.tsv.gz"
  if [ -f "$FILE" ]; then
    N=$(zcat "$FILE" | tail -n +2 | cut -f12 | sort -u | wc -l)
    echo "$f : n_unique_regulator_genes=$N"
  fi
done
echo "-- do our 5 Stage-0 factors appear in any non-ENCORE (ENASFS) network? --"
for FACTOR in SRSF1 PCBP1 TIA1 U2AF2 UPF1; do
  HIT=$(for f in ENASFS-metaexperiment0 ENASFS-metaexperiment1 ENASFS-metaexperiment2 ENASFS-metaexperiment3; do
    FILE="$NETDIR/${f}-delta_psi.tsv.gz"
    [ -f "$FILE" ] && zcat "$FILE" | tail -n +2 | awk -F'\t' -v g="$FACTOR" -v n="$f" '$12==g{print n; exit}'
  done | paste -sd, -)
  echo "$FACTOR : ${HIT:-not found in any ENASFS network}"
done
echo ""
echo "=== DONE — recon only, nothing heavy built ==="
