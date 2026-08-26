#!/usr/bin/env bash
# Stage 1 -- PART 1c: fetch per-tissue recount3 junction flat files (LOGIN NODE,
# one-shot bounded fetches -- ~5.7GB total across 5 tissues, byte transfer
# only). Flat-file route per CLAUDE.md, never the snaptron REST API in a loop.
set -euo pipefail
ROOT=${IR_NMD_FATE_ROOT:-.}
OUT=$ROOT/data/raw/stage1_gtex_junctions
mkdir -p "$OUT"

declare -A CODE2=( [BRAIN]=IN [BLOOD]=OD [MUSCLE]=LE [TESTIS]=IS [LIVER]=ER )

for tissue in "${!CODE2[@]}"; do
    code=${CODE2[$tissue]}
    base="https://recount-opendata.s3.amazonaws.com/recount3/release/human/data_sources/gtex/junctions/${code}/${tissue}/gtex.junctions.${tissue}.ALL"
    for ext in ID RR MM; do
        dest="$OUT/${tissue}_junctions.${ext}.gz"
        if [ -s "$dest" ]; then
            echo "skip (exists): $dest"
            continue
        fi
        echo "fetching $tissue.$ext <- ${base}.${ext}.gz"
        curl -sL -o "$dest" "${base}.${ext}.gz"
    done
done
echo "done."
ls -la "$OUT"
