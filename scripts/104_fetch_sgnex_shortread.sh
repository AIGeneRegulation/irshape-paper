#!/bin/bash
# Fetch SG-NEx short-read (Illumina PE150) genome-aligned BAMs for A549, HEYA8, Hct116.
# Pure byte transfer from open S3 (--no-sign-request equivalent via HTTP GET), login-node safe.
set -uo pipefail

BASE_URL="https://sg-nex-data.s3.amazonaws.com"
DEST_ROOT="${IR_NMD_FATE_ROOT:-.}/data/raw/sgnex_shortread"
LOG="${DEST_ROOT}/fetch.log"

declare -A FILES
FILES[A549]="replicate1_run1 replicate3_run1 replicate5_run1"
FILES[HEYA8]="replicate1_run1 replicate2_run1 replicate3_run1"
FILES[Hct116]="replicate3_run1 replicate4_run1 replicate5_run1"

echo "=== fetch started: $(date) ===" >> "$LOG"

for line in A549 HEYA8 Hct116; do
  for rep in ${FILES[$line]}; do
    name="SGNex_${line}_Illumina_${rep}"
    key="data/sequencing_data_illumina/bam/genome/${name}/${name}.bam"
    baikey="${key}.bai"
    outdir="${DEST_ROOT}/${line}"
    mkdir -p "$outdir"

    echo "--- ${name}.bam.bai ---" >> "$LOG"
    curl -sS --retry 5 --retry-delay 10 -o "${outdir}/${name}.bam.bai" "${BASE_URL}/${baikey}" >> "$LOG" 2>&1

    echo "--- ${name}.bam ---" >> "$LOG"
    curl -sS --retry 5 --retry-delay 10 -C - -o "${outdir}/${name}.bam" "${BASE_URL}/${key}" >> "$LOG" 2>&1
    echo "exit_code=$? file=${name}.bam" >> "$LOG"
  done
done

echo "=== fetch finished: $(date) ===" >> "$LOG"

echo "--- final size verification ---" >> "$LOG"
find "$DEST_ROOT" -name "*.bam" -exec ls -la {} \; >> "$LOG" 2>&1
