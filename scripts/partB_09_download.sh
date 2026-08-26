#!/usr/bin/env bash
# STEP 2 — LOGIN NODE, TRANSFER ONLY
# Downloads full bigWig files via wget and fetches snaptron junction rails
# as plain text via urllib. NO megadepth, NO coverage parsing, NO IRratio.
# Run interactively on the login node AFTER scripts/partB_08_metadata.sh.

set -euo pipefail
WD=${IR_NMD_FATE_ROOT:-.}
cd "$WD"

OUTDIR="data/raw/partB_diag"
mkdir -p "$OUTDIR"

BWBASE="https://recount-opendata.s3.amazonaws.com/recount3/release/human/data_sources/sra/base_sums/65/SRP013565"

# Expected sizes (from Step 1 curl -sI; used for verification)
declare -A EXPECTED_BYTES
EXPECTED_BYTES[SRR5048137]=203503250
EXPECTED_BYTES[SRR5048138]=219646769
EXPECTED_BYTES[SRR5048143]=380666685
EXPECTED_BYTES[SRR5048144]=306228924

echo "=== Step 2a: downloading bigWig files ==="
echo "Run: $(date)"

for SRR in SRR5048137 SRR5048138 SRR5048143 SRR5048144; do
    SUFFIX="${SRR: -2}"
    URL="${BWBASE}/${SUFFIX}/sra.base_sums.SRP013565_${SRR}.ALL.bw"
    OUT="${OUTDIR}/${SRR}.bw"
    if [ -f "$OUT" ]; then
        ACTUAL=$(stat -c %s "$OUT" 2>/dev/null || stat -f %z "$OUT")
        EXPECT="${EXPECTED_BYTES[$SRR]}"
        if [ "$ACTUAL" -eq "$EXPECT" ]; then
            echo "  ${SRR}.bw already present and size OK (${ACTUAL} bytes) — skip"
            continue
        else
            echo "  ${SRR}.bw present but size mismatch (${ACTUAL} vs ${EXPECT}) — re-downloading"
            rm -f "$OUT"
        fi
    fi
    echo "  Downloading ${SRR}.bw ..."
    wget -q --show-progress -O "${OUT}.tmp" "$URL"
    mv "${OUT}.tmp" "$OUT"
    ACTUAL=$(stat -c %s "$OUT" 2>/dev/null || stat -f %z "$OUT")
    EXPECT="${EXPECTED_BYTES[$SRR]}"
    if [ "$ACTUAL" -ne "$EXPECT" ]; then
        echo "  ERROR: ${SRR}.bw size mismatch — got ${ACTUAL}, expected ${EXPECT}"
        exit 1
    fi
    echo "  ${SRR}.bw  ${ACTUAL} bytes  OK"
done

echo ""
echo "=== Step 2b: fetching snaptron srav3h junction rails (urllib, plain text) ==="
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
set +eu; conda activate ir-longread; set -eu
python3 scripts/partB_09_fetch_junctions.py

echo ""
echo "=== Step 2 complete ==="
ls -lh "${OUTDIR}/"
echo ""
echo "Next: sbatch slurm/38_partB_pool_diagnostic.sh"
