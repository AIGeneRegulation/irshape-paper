#!/usr/bin/env bash
# Stage 1 -- PART 1b: fetch per-sample recount3 GTEx bigWigs (LOGIN NODE,
# one-shot bounded fetches, byte transfer only -- no compute).
set -euo pipefail
ROOT=${IR_NMD_FATE_ROOT:-.}
OUT=$ROOT/data/raw/stage1_gtex
mkdir -p "$OUT"
GRP=$ROOT/data/external/stage1/sample_groups.tsv

declare -A CODE2=( [BRAIN]=IN [BLOOD]=OD [MUSCLE]=LE [TESTIS]=IS [LIVER]=ER )

tail -n +2 "$GRP" | while IFS=$'\t' read -r sample_id ext tissue rail bucket2 rin rdttl; do
    code=${CODE2[$tissue]}
    url="https://recount-opendata.s3.amazonaws.com/recount3/release/human/data_sources/gtex/base_sums/${code}/${tissue}/${bucket2}/gtex.base_sums.${tissue}_${ext}.ALL.bw"
    dest="$OUT/${sample_id}.bw"
    if [ -s "$dest" ]; then
        echo "skip (exists): $sample_id"
        continue
    fi
    echo "fetching $sample_id ($tissue) <- $url"
    curl -sL -o "$dest" "$url"
done
echo "done. $(ls "$OUT"/*.bw | wc -l) bigwigs present."
