#!/usr/bin/env python3
"""Crosswalk v2 -- PARTS 1-3 (SLURM CPU, LOCAL FILES ONLY, NO NETWORK).

v1 (script 69) already matched on the cassette exon's own coordinates via
VastDB's COORD_o field (not the full up/cassette/down triplet) -- but COORD_o
is documented by VastDB as the event's "original" (outer) coordinate, which
for structurally COMPLEX events (COMPLEX column != plain "S"/"A_S") can differ
from CO_A, the specific alternative/cassette exon coordinate. This script
switches the VastDB side to CO_A explicitly (the unambiguous cassette-exon-only
field: CO_C1 = upstream flank, CO_A = the alternative/cassette exon itself,
CO_C2 = downstream flank -- see EVENT_INFO-hg38.tab.gz header), quantifies how
often COORD_o != CO_A, and re-measures crosswalk coverage.

Coordinate convention check (both catalogs, stated not assumed): VastDB
LE_o (exon length) == CO_A end - CO_A start + 1 for the events checked here
-> 1-based inclusive, matching GENCODE GTF (also 1-based inclusive, what our
own PSI pipeline parses) -- so this is NOT a 0-based-vs-1-based bug; the v1
tolerance sweep (+/-0/1/2bp barely moved the number) already pointed at this.

PART 1: parse CO_A (+ REF_CO-derived strand) from VastDB; parse the cassette
exon alone from our splice_events.csv (already available, same as v1).

PART 2: match on cassette-exon-only (chrom, start, end, strand), tolerance
+/-0/2/5bp. Since CO_A is NOT guaranteed unique per coordinate (unlike v1's
COORD_o, which had 0 collisions), this is genuinely 1-to-many-capable: resolve
ambiguity by best flanking-exon (CO_C1/CO_C2 vs our upstream_exon_end/
downstream_exon_start) overlap; report unique vs resolved vs still-ambiguous.

PART 3: recompute regulon-target coverage (of the 22,049 unique targets across
all 8 viper_splicing networks) and per-factor scorability (>=20 mapped targets)
with the new crosswalk, vs v1's 10.1% / 206 factors / median 53.

Writes:
  results/crosswalk_v2_event_map.tsv
  results/crosswalk_v2_factor_coverage.tsv
  results/crosswalk_v2_summary.md   (machine-generated numbers, parts 1-3)
"""
import csv
import gzip
import os
import sys
from collections import defaultdict

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
PSI_DIR = os.environ.get("SPLICING_EMBEDDINGS_ROOT", ".") + "/data/processed/psi"
VASTDB_EVENT_INFO = f"{ROOT}/data/external/vastdb/EVENT_INFO-hg38.tab.gz"
NET_DIR = f"{ROOT}/tools/viper_splicing/data/empirical_sf_networks-EX"
RES = f"{ROOT}/results"
os.makedirs(RES, exist_ok=True)

MIN_TARGETS = 20
TOLERANCES = (0, 2, 5)


def parse_flank_end(co_c1):
    # CO_C1 like "chr12:120209839-120209934" -> its end coord (closest to cassette)
    if not co_c1 or co_c1 in ("NA", ""):
        return None
    try:
        return int(co_c1.split(":")[1].split("-")[1])
    except (IndexError, ValueError):
        return None


def parse_flank_start(co_c2):
    if not co_c2 or co_c2 in ("NA", ""):
        return None
    try:
        return int(co_c2.split(":")[1].split("-")[0])
    except (IndexError, ValueError):
        return None


def load_vastdb_ex_events(path):
    """Stream EVENT_INFO-hg38.tab.gz, keep HsaEX events. Returns:
    - by_cass_key: (chrom,start,end,strand) -> list of (event, co_c1_end, co_c2_start, complex)
    - n_ex, n_coord_o_differs_from_co_a, complex_counts (dict)
    """
    by_cass_key = defaultdict(list)
    n_ex = 0
    n_differs = 0
    complex_counts = defaultdict(int)
    len_check_ok = 0
    len_check_bad = 0
    with gzip.open(path, "rt") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        col = {name: i for i, name in enumerate(header)}
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            event = parts[col["EVENT"]]
            if not event.startswith("HsaEX"):
                continue
            n_ex += 1
            coord_o = parts[col["COORD_o"]]
            co_a = parts[col["CO_A"]]
            co_c1 = parts[col["CO_C1"]]
            co_c2 = parts[col["CO_C2"]]
            ref_co = parts[col["REF_CO"]]
            le_o = parts[col["LE_o"]]
            complex_ = parts[col["COMPLEX"]]
            complex_counts[complex_] += 1
            if coord_o != co_a:
                n_differs += 1
            if co_a in ("NA", ""):
                continue
            try:
                chrom, se = co_a.split(":")
                start, end = se.split("-")
                start, end = int(start), int(end)
            except ValueError:
                continue
            try:
                if int(le_o) == end - start + 1:
                    len_check_ok += 1
                else:
                    len_check_bad += 1
            except ValueError:
                pass
            strand = ref_co.rsplit(":", 1)[-1] if ref_co else None
            c1_end = parse_flank_end(co_c1)
            c2_start = parse_flank_start(co_c2)
            by_cass_key[(chrom, start, end, strand)].append((event, c1_end, c2_start, complex_))
    return by_cass_key, n_ex, n_differs, dict(complex_counts), len_check_ok, len_check_bad


def load_our_events(path):
    """Returns dict (chrom, start, end, strand) -> list of (event_id, upstream_exon_end,
    downstream_exon_start) -- a list, not overwriting, since the same cassette exon can
    legitimately appear in >1 of our events with different flanks."""
    out = defaultdict(list)
    with open(path, newline="") as fh:
        r = csv.DictReader(fh)
        for row in r:
            key = (row["chrom"], int(row["cassette_exon_start"]), int(row["cassette_exon_end"]), row["strand"])
            out[key].append((row["event_id"], int(row["upstream_exon_end"]), int(row["downstream_exon_start"])))
    return out


def resolve(our_flank, candidates):
    """our_flank = (upstream_exon_end, downstream_exon_start).
    candidates = list of (event, c1_end, c2_start, complex).
    Returns (event_id or None, status) where status in {"unique","resolved","ambiguous"}."""
    if len(candidates) == 1:
        return candidates[0][0], "unique"
    up, down = our_flank
    scored = []
    for event, c1_end, c2_start, _ in candidates:
        score = 0
        if c1_end is not None and c1_end == up:
            score += 1
        if c2_start is not None and c2_start == down:
            score += 1
        scored.append((score, event))
    scored.sort(key=lambda x: -x[0])
    if scored[0][0] == 2 and (len(scored) == 1 or scored[1][0] < 2):
        return scored[0][1], "resolved"
    if scored[0][0] >= 1 and (len(scored) == 1 or scored[1][0] < scored[0][0]):
        return scored[0][1], "resolved"
    return None, "ambiguous"


def build_crosswalk(vastdb_idx, our_idx, tol):
    """Returns dict our_event_id -> vastdb_event_id, plus counts."""
    mapping = {}
    n_unique = n_resolved = n_ambiguous = n_nomatch = 0
    for (chrom, start, end, strand), our_rows in our_idx.items():
        # gather all vastdb candidates within tolerance (union across the +/- window)
        candidates = []
        seen_events = set()
        for ds in range(-tol, tol + 1):
            for de in range(-tol, tol + 1):
                key = (chrom, start + ds, end + de, strand)
                for c in vastdb_idx.get(key, []):
                    if c[0] not in seen_events:
                        candidates.append(c)
                        seen_events.add(c[0])
        if not candidates:
            n_nomatch += len(our_rows)
            continue
        for our_event, up, down in our_rows:
            ev, status = resolve((up, down), candidates)
            if ev is None:
                n_ambiguous += 1
                continue
            mapping[our_event] = ev
            if status == "unique":
                n_unique += 1
            else:
                n_resolved += 1
    return mapping, n_unique, n_resolved, n_ambiguous, n_nomatch


def load_regulon_targets(path):
    out = {}
    with gzip.open(path, "rt") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        col = {name: i for i, name in enumerate(header)}
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            gene = parts[col["GENE"]]
            target = parts[col["target"]]
            out.setdefault(gene, set()).add(target)
    return out


def main():
    print("=== Loading VastDB hg38 HsaEX cassette-exon (CO_A) coordinates ===")
    vastdb_idx, n_ex, n_differs, complex_counts, len_ok, len_bad = load_vastdb_ex_events(VASTDB_EVENT_INFO)
    n_keys = len(vastdb_idx)
    n_collision_keys = sum(1 for v in vastdb_idx.values() if len(v) > 1)
    n_collision_events = sum(len(v) for v in vastdb_idx.values() if len(v) > 1)
    print(f"HsaEX events: {n_ex}")
    print(f"COORD_o != CO_A: {n_differs} ({100*n_differs/n_ex:.1f}%)")
    print(f"length sanity (LE_o == end-start+1): ok={len_ok} bad={len_bad}")
    print(f"unique CO_A coordinate keys: {n_keys}, of which {n_collision_keys} keys have "
          f">1 event ({n_collision_events} events total in colliding keys) -- "
          f"i.e. genuinely 1-to-many, unlike v1's COORD_o-keyed 0-collision index")
    print("COMPLEX category counts (top 10):",
          sorted(complex_counts.items(), key=lambda x: -x[1])[:10])

    print("\n=== Loading our PSI cassette-exon events ===")
    our_idx = load_our_events(f"{PSI_DIR}/splice_events.csv")
    n_our_events = sum(len(v) for v in our_idx.values())
    n_our_keys = len(our_idx)
    print(f"our events: {n_our_events}, unique cassette-only keys: {n_our_keys} "
          f"({n_our_events - n_our_keys} share a cassette-only key with another of our events)")

    print("\n=== PART 2: crosswalk at each tolerance ===")
    results_by_tol = {}
    for tol in TOLERANCES:
        mapping, n_unique, n_resolved, n_ambiguous, n_nomatch = build_crosswalk(vastdb_idx, our_idx, tol)
        results_by_tol[tol] = mapping
        n_matched = len(mapping)
        print(f"tolerance +/-{tol}bp: matched={n_matched} unique={n_unique} "
              f"resolved(tiebreak)={n_resolved} ambiguous(unresolved)={n_ambiguous} "
              f"no_candidate={n_nomatch} | event match rate = "
              f"{100*n_matched/n_our_events:.1f}% (v1 was 34.3-35.0%)")

    best_tol = max(TOLERANCES)
    final_mapping = results_by_tol[best_tol]
    with open(f"{RES}/crosswalk_v2_event_map.tsv", "w") as out:
        out.write("our_event_id\tvastdb_event_id\n")
        for our_id, vid in final_mapping.items():
            out.write(f"{our_id}\t{vid}\n")
    print(f"Wrote {RES}/crosswalk_v2_event_map.tsv ({len(final_mapping)} rows, tol=+/-{best_tol}bp)")

    print("\n=== PART 3: per-factor regulon coverage with v2 crosswalk ===")
    confident_vastdb_ids = set(final_mapping.values())
    network_files = sorted(f for f in os.listdir(NET_DIR) if f.endswith("-delta_psi.tsv.gz"))
    rows = []
    all_targets_union = set()
    all_mapped_union = set()
    factor_best = {}
    for fname in network_files:
        net = fname.replace("-delta_psi.tsv.gz", "")
        targets_by_factor = load_regulon_targets(f"{NET_DIR}/{fname}")
        for factor, targets in targets_by_factor.items():
            n_targets = len(targets)
            mapped = {t for t in targets if t in confident_vastdb_ids}
            n_mapped = len(mapped)
            rows.append((net, factor, n_targets, n_mapped))
            all_targets_union |= targets
            all_mapped_union |= mapped
            factor_best[factor] = max(factor_best.get(factor, 0), n_mapped)

    with open(f"{RES}/crosswalk_v2_factor_coverage.tsv", "w") as out:
        out.write("network\tfactor\tn_targets\tn_mapped\tfrac_mapped\n")
        for net, factor, n_targets, n_mapped in sorted(rows, key=lambda r: (-r[3], r[0], r[1])):
            frac = n_mapped / n_targets if n_targets else 0.0
            out.write(f"{net}\t{factor}\t{n_targets}\t{n_mapped}\t{frac:.3f}\n")

    n_factors_total = len(factor_best)
    n_scorable = sum(1 for v in factor_best.values() if v >= MIN_TARGETS)
    overall_rate = len(all_mapped_union) / len(all_targets_union) if all_targets_union else 0.0
    vals = sorted(factor_best.values())
    median_mapped = vals[len(vals) // 2] if vals else 0

    with open(f"{RES}/crosswalk_v2_summary.md", "w") as md:
        md.write("# Crosswalk v2 -- Parts 1-3 (machine-generated numbers)\n\n")
        md.write("## Part 1 -- VastDB field choice\n\n")
        md.write(f"- HsaEX events: {n_ex}\n")
        md.write(f"- COORD_o != CO_A: {n_differs} ({100*n_differs/n_ex:.1f}%)\n")
        md.write(f"- length sanity (LE_o == CO_A end-start+1): ok={len_ok}, bad={len_bad} "
                 "-> 1-based inclusive, same convention as GENCODE GTF (ours)\n")
        md.write(f"- CO_A coordinate keys: {n_keys} unique, {n_collision_keys} keys shared "
                 f"by >1 event ({n_collision_events} events) -- genuine 1-to-many\n\n")
        md.write("## Part 2 -- match rate\n\n")
        md.write(f"- our events: {n_our_events} ({n_our_keys} unique cassette-only keys)\n\n")
        md.write("| tol (bp) | matched | unique | resolved (tiebreak) | ambiguous | no candidate | match rate |\n")
        md.write("|---|---|---|---|---|---|---|\n")
        for tol in TOLERANCES:
            mapping, n_unique, n_resolved, n_ambiguous, n_nomatch = build_crosswalk(vastdb_idx, our_idx, tol)
            md.write(f"| +/-{tol} | {len(mapping)} | {n_unique} | {n_resolved} | {n_ambiguous} | "
                     f"{n_nomatch} | {100*len(mapping)/n_our_events:.1f}% |\n")
        md.write(f"\n(v1 comparable number: 34.3-35.0% event match rate)\n\n")
        md.write("## Part 3 -- regulon-target coverage & scorable factors\n\n")
        md.write(f"- Regulon-target match rate (tol +/-{best_tol}bp): {len(all_mapped_union)} / "
                 f"{len(all_targets_union)} = {100*overall_rate:.1f}% (v1: 10.1%)\n")
        md.write(f"- Factors with >= {MIN_TARGETS} mapped targets (best network): {n_scorable} / "
                 f"{n_factors_total} (v1: 206/243)\n")
        md.write(f"- Median mapped targets/factor: {median_mapped} (v1: 53)\n")

    print(f"\nOverall regulon-target match rate: {100*overall_rate:.1f}% (v1: 10.1%)")
    print(f"Scorable factors: {n_scorable}/{n_factors_total} (v1: 206/243)")
    print(f"Median mapped targets/factor: {median_mapped} (v1: 53)")
    print(f"Wrote {RES}/crosswalk_v2_summary.md, {RES}/crosswalk_v2_factor_coverage.tsv")


if __name__ == "__main__":
    sys.exit(main())
