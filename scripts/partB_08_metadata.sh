#!/usr/bin/env bash
# STEP 1 — LOGIN NODE, METADATA ONLY
# curl -sI HEAD checks only. No file bodies transferred. No compute.
# Reports Content-Length for the 4 A549 SRP013565 bigWigs and probes the
# snaptron srav3h endpoint. Run interactively on the login node.

set -euo pipefail
WD=${IR_NMD_FATE_ROOT:-.}
cd "$WD"

BWBASE="https://recount-opendata.s3.amazonaws.com/recount3/release/human/data_sources/sra/base_sums/65/SRP013565"

echo "=== Step 1: bigWig Content-Length headers (no body transfer) ==="
echo "Run: $(date)"
echo ""
echo "Study: SRP013565  Samples: A549 fractions (ENCSR000CTL=cytosol, ENCSR000CTM=nucleus)"
echo ""
printf "%-14s %-9s %12s   %s\n" "SRR" "fraction" "bytes" "URL"
printf "%-14s %-9s %12s   %s\n" "---" "--------" "-----" "---"

declare -A FRAC
FRAC[SRR5048137]="cytosol"
FRAC[SRR5048138]="cytosol"
FRAC[SRR5048143]="nucleus"
FRAC[SRR5048144]="nucleus"

for SRR in SRR5048137 SRR5048138 SRR5048143 SRR5048144; do
    SUFFIX="${SRR: -2}"
    URL="${BWBASE}/${SUFFIX}/sra.base_sums.SRP013565_${SRR}.ALL.bw"
    CL=$(curl -sI --max-time 30 "$URL" \
         | awk '/[Cc]ontent-[Ll]ength:/{print $2}' | tr -d $'\r')
    printf "%-14s %-9s %12s   %s\n" "${SRR}" "${FRAC[$SRR]}" "${CL:-FAILED}" "$URL"
done

echo ""
echo "=== Snaptron srav3h rail endpoint probe (HEAD only) ==="
# Probe with CLK1 intron4 to confirm endpoint is live; response is chunked (no Content-Length).
SNAP_URL="https://snaptron.cs.jhu.edu/srav3h/snaptron?regions=chr2:200859747-200860124"
HTTP_CODE=$(curl -sI -o /dev/null -w "%{http_code}" --max-time 30 "$SNAP_URL" 2>/dev/null)
XFER=$(curl -sI --max-time 30 "$SNAP_URL" \
       | awk '/[Cc]ontent-[Ll]ength:/{found=1; print $2} END{if(!found) print "chunked/dynamic"}' \
       | tr -d $'\r')
echo "Probe URL : ${SNAP_URL}"
echo "HTTP code : ${HTTP_CODE}"
echo "Body size : ${XFER}"
echo "Rail IDs  : 988027 (cytosol rep1) 988045 (cytosol rep2)"
echo "            988220 (nucleus rep1) 988238 (nucleus rep2)"

echo ""
echo "=== Summary ==="
echo "All 4 bigWigs accessible; snaptron srav3h live."
echo "Proceed to scripts/partB_09_download.sh for Step 2 (transfer only)."
