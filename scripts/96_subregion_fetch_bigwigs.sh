#!/usr/bin/env bash
# Brain/blood subregion re-run -- PART 1b: fetch per-sample recount3 GTEx
# bigWigs (LOGIN NODE, one-shot bounded fetches, byte transfer only -- no
# compute). Mirrors scripts/86_factor_ir_fetch_bigwigs.sh; reused verbatim
# except the sample list and the recount3_study column (CORTEX/BLOOD group
# labels are for downstream directory naming only -- the recount3 URL is
# bucketed by the top-level study, BRAIN or BLOOD).
set -euo pipefail
ROOT=${IR_NMD_FATE_ROOT:-.}
OUT=$ROOT/data/raw/factor_ir_gtex
mkdir -p "$OUT"
GRP=$ROOT/data/external/subregion_rerun/sample_groups.tsv

declare -A CODE2=( [BRAIN]=IN [BLOOD]=OD [MUSCLE]=LE [TESTIS]=IS [LIVER]=ER )

tail -n +2 "$GRP" | while IFS=$'\t' read -r sample_id ext group study smtsd rail bucket2 rin rdttl; do
    code=${CODE2[$study]}
    url="https://recount-opendata.s3.amazonaws.com/recount3/release/human/data_sources/gtex/base_sums/${code}/${study}/${bucket2}/gtex.base_sums.${study}_${ext}.ALL.bw"
    dest="$OUT/${sample_id}.bw"
    if [ -s "$dest" ]; then
        continue
    fi
    curl -sL -o "$dest" "$url"
done
echo "done. $(ls "$OUT"/*.bw | wc -l) bigwigs present."
