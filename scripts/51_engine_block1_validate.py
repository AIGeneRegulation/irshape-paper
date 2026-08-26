#!/usr/bin/env python3
"""Engine Block 1, step 4 (SLURM CPU, LOCAL FILES ONLY, NO NETWORK) --
validation.

1. Regression check: irshape's IRratio_classic vs A549 long-read PIR, 3 pools
   (whole-cell/cytosol/nucleus) x {all, high-conf} x {best_perf, classic mask
   policy}, mirroring scripts/07_pool_diagnostic.py's historical setup
   exactly (same intron set from results/partB_longread_pir.tsv, same
   informative-reads>=20 AND flank-coverage>=10 high-conf gate) but computed
   through the irshape engine. cytosol/best_perf/high-conf is the regression
   anchor against CLAUDE.md's established rho~0.44 -- flagged if it drifts,
   not silently forced to match (Ai is now a median over a slightly
   different mask than the historical run used).
2. CLK1 intron 4 status under both mask policies (should be high-IR under
   best_perf; classic is expected to degrade it, per Part A history).
3. Genome-wide length_tier / shape_method ROUTING counts
   (results/intron_universe.tsv) -- routing only; shape_method itself stays
   null in the output schema until Block 2.

Writes results/engine_block1_validation.md.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
import irlib  # noqa: E402
from irshape import classic as classic_mod  # noqa: E402
from irshape import reference as ref_mod  # noqa: E402
from irshape import routing as routing_mod  # noqa: E402
from irshape.reference import length_tier  # noqa: E402
from irshape.adapters.recount3_adapter import Recount3Adapter, pool_junction_counts  # noqa: E402

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
PROC = f"{ROOT}/data/processed"
RAWDIR = f"{ROOT}/data/raw/a549_fraction"
CLK1_I4 = "200859747-200860124"
INFORM_MIN = 20
FLANK_MIN = 10
ANCHOR_RHO = 0.442
DRIFT_TOL = 0.08

POOLS = {
    "whole-cell": irlib.A549["cytosol"]["srr"] + irlib.A549["nucleus"]["srr"],
    "cytosol": irlib.A549["cytosol"]["srr"],
    "nucleus": irlib.A549["nucleus"]["srr"],
}
POOL_RAILS = {
    "whole-cell": irlib.A549["cytosol"]["rail"] + irlib.A549["nucleus"]["rail"],
    "cytosol": irlib.A549["cytosol"]["rail"],
    "nucleus": irlib.A549["nucleus"]["rail"],
}
ALL_RAILS = POOL_RAILS["whole-cell"]


def load_validation_genes():
    genes = set()
    with open(f"{RES}/partB_longread_pir.tsv") as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        gi = hdr.index("gene")
        for line in fh:
            genes.add(line.rstrip("\n").split("\t")[gi])
    return genes


def progress(msg):
    print(msg, flush=True)


genes = load_validation_genes()
bundle = ref_mod.build_reference(
    gtf=irlib.GTF, genome_build="GRCh38", annotation_version="gencode_v44",
    cache_dir=f"{PROC}/irshape_ref", want_genes=genes,
)
print(f"reference: {len(bundle.introns)} introns", flush=True)

per_rail = {}
with open(f"{PROC}/engine_block1_junctions_A549.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        iid = f[0]
        per_rail[iid] = {role: {r: int(f[ci[f"splice_{role}_{r}"]]) for r in ALL_RAILS}
                          for role in ("left", "right", "exact")}

pir, inform = {}, {}
with open(f"{RES}/partB_longread_pir.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        iid = f[ci["intron"]]
        pir[iid] = float(f[ci["PIR"]])
        inform[iid] = int(f[ci["retained"]]) + int(f[ci["spliced"]])


def flank_cov_all(adapter):
    out = {}
    for iid, ref in bundle.introns.items():
        vals = []
        for fl in (ref.flank_left, ref.flank_right):
            if fl is None:
                continue
            chrom, s, e = fl
            vals.append(adapter.per_base_values(chrom, s, e))
        allv = np.concatenate(vals) if vals else np.array([])
        with np.errstate(invalid="ignore"):
            out[iid] = float(np.nanmean(allv)) if len(allv) else float("nan")
    return out


pool_tables, pool_flank = {}, {}
for pool, srrs in POOLS.items():
    junctions = {iid: pool_junction_counts(per_rail, iid, POOL_RAILS[pool]) for iid in bundle.introns}
    bigwigs = [f"{RAWDIR}/{srr}.bw" for srr in srrs]
    adapter = Recount3Adapter(bigwigs, junctions)
    table = classic_mod.compute_table(bundle, adapter, progress=lambda m, p=pool: progress(f"[{p}] {m}"))
    pool_flank[pool] = flank_cov_all(adapter)
    adapter.close()
    pool_tables[pool] = table
    print(f"pool {pool}: computed {len(table)} rows", flush=True)


def spearman_report(pool, policy, high_conf):
    table = pool_tables[pool]
    sub = table[table["mask_policy"] == policy]
    xs, ys, iids = [], [], []
    for row in sub.itertuples(index=False):
        iid = row.intron_id
        if iid not in pir:
            continue
        ir = row.IRratio_classic
        if pd.isna(ir):
            continue
        if high_conf:
            flank = pool_flank[pool].get(iid, float("nan"))
            if not (inform.get(iid, 0) >= INFORM_MIN and flank == flank and flank >= FLANK_MIN):
                continue
        xs.append(float(ir))
        ys.append(pir[iid])
        iids.append(iid)
    if len(xs) < 5:
        return float("nan"), len(xs), None
    rho, _p = spearmanr(np.array(xs), np.array(ys))
    clk1 = None
    x = np.array(xs)
    y = np.array(ys)
    for k, iid in enumerate(iids):
        if iid.startswith("CLK1") and CLK1_I4 in iid:
            clk1 = (xs[k], (np.sum(x <= xs[k]) / len(x)) * 100, ys[k], (np.sum(y <= ys[k]) / len(y)) * 100)
            break
    return rho, len(xs), clk1


matrix = {}
for pool in POOLS:
    for policy in ("best_perf", "classic"):
        for hc in (False, True):
            matrix[(pool, policy, hc)] = spearman_report(pool, policy, hc)

anchor = matrix[("cytosol", "best_perf", True)]

clk1_id = None
for iid in bundle.introns:
    if iid.startswith("CLK1") and CLK1_I4 in iid:
        clk1_id = iid
        break


def clk1_row(pool, policy):
    table = pool_tables[pool]
    sub = table[(table["mask_policy"] == policy) & (table["intron_id"] == clk1_id)]
    if len(sub) == 0:
        return None
    return sub.iloc[0]


tier_counts = {t: 0 for t in ("sub_read", "awkward_mid", "long")}
route_counts = {}
n_universe = 0
with open(f"{RES}/intron_universe.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    ci = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        L = int(f[ci["end"]]) - int(f[ci["start"]]) + 1
        t = length_tier(L)
        tier_counts[t] += 1
        route = routing_mod.route_shape_method(t)
        route_counts[route] = route_counts.get(route, 0) + 1
        n_universe += 1


def cell(t):
    rho, n, _ = t
    return f"rho={rho:.3f} (n={n})" if rho == rho else f"n/a (n={n})"


with open(f"{RES}/engine_block1_validation.md", "w") as o:
    o.write("# Engine Block 1 validation (A549)\n\n")
    o.write("## 1. Regression check: IRratio_classic vs A549 long-read PIR\n\n")
    o.write("Mirrors `scripts/07_pool_diagnostic.py` exactly (same intron set from "
            "`results/partB_longread_pir.tsv`, same informative-reads>=20 AND "
            "flank-coverage>=10 high-conf gate, same PIR source) but computed through the "
            "irshape engine instead of the historical ad hoc script, for BOTH mask "
            "policies.\n\n")
    o.write("| pool | mask_policy | all common introns | high-conf subset |\n|---|---|---|---|\n")
    for pool in ["whole-cell", "cytosol", "nucleus"]:
        for policy in ["best_perf", "classic"]:
            a = matrix[(pool, policy, False)]
            h = matrix[(pool, policy, True)]
            o.write(f"| {pool} | {policy} | {cell(a)} | {cell(h)} |\n")
    rho_a, n_a, _ = anchor
    drift = abs(rho_a - ANCHOR_RHO) if rho_a == rho_a else None
    o.write(f"\n**Regression anchor: cytosol / best_perf / high-conf** -> "
            f"rho={rho_a:.3f} (n={n_a}) vs CLAUDE.md's established rho~{ANCHOR_RHO} "
            f"(historical `results/partB_pool_diagnostic.md`, computed under the prior "
            f"'corrected'/P1 mask + megadepth MEAN-based Ai). ")
    if drift is None:
        o.write("**FLAG: anchor rho could not be computed (n<5).**\n\n")
    elif drift <= DRIFT_TOL:
        o.write(f"Drift = {drift:.3f} (<= tolerance {DRIFT_TOL}) -- **regression holds.**\n\n")
    else:
        o.write(f"**Drift = {drift:.3f} (> tolerance {DRIFT_TOL}) -- FLAGGED, not silently "
                f"accepted.** Expected source: `intron_abundance_Ai` is now a per-base MEDIAN "
                f"(CLAUDE.md's 'robust intron depth') over the `best_perf` mask, vs. the "
                f"historical per-interval MEAN (megadepth) under the prior 'corrected'/P1 mask "
                f"(a slightly different, more conservative masked-position set than "
                f"`best_perf`'s same-gene-overlap unmasking) -- see SCHEMA.md 'Mask policies' "
                f"for why `best_perf` is not numerically identical to the historical mask.\n\n")

    o.write("## 2. CLK1 intron 4 control\n\n")
    o.write(f"intron_id: `{clk1_id}`\n\n")
    o.write("| pool | mask_policy | IRratio_classic | percentile (within pool+policy, all-common) |\n"
            "|---|---|---|---|\n")
    for pool in ["whole-cell", "cytosol", "nucleus"]:
        for policy in ["best_perf", "classic"]:
            row = clk1_row(pool, policy)
            _, _n, clk1c = matrix[(pool, policy, False)]
            pct = clk1c[1] if clk1c else float("nan")
            val = row["IRratio_classic"] if row is not None else float("nan")
            valstr = f"{float(val):.3f}" if (row is not None and pd.notna(val)) else "NaN/absent"
            pctstr = f"{pct:.1f}" if pct == pct else "n/a"
            o.write(f"| {pool} | {policy} | {valstr} | {pctstr} |\n")
    o.write("\nExpectation (from `results/mask_characterization_summary.md` / Part A history): "
            "CLK1 intron 4 should score high-IR under `best_perf` (and the historical corrected "
            "mask); `classic` (same-gene-masked) is expected to be degraded or unmeasurable, "
            "since CLK1 intron 4's signal is known to be destroyed by masking same-gene "
            "alt-isoform exons.\n\n")

    o.write("## 3. Length-tier / shape_method routing (genome-wide, `intron_universe.tsv`)\n\n")
    o.write(f"n = {n_universe} introns (protein-coding universe). `shape_method` itself is "
            "null in this block's output table (SHAPE layer not implemented until Block 2) -- "
            "this is the ROUTING decision only, reported here per the Block-1 task.\n\n")
    o.write("| length_tier | n | shape_method (routed) |\n|---|---|---|\n")
    for t in ("sub_read", "awkward_mid", "long"):
        o.write(f"| {t} | {tier_counts[t]} | {routing_mod.route_shape_method(t)} |\n")
    o.write("\n| shape_method | n introns routed |\n|---|---|\n")
    for m, n in route_counts.items():
        o.write(f"| {m} | {n} |\n")

print("wrote results/engine_block1_validation.md", flush=True)
