#!/usr/bin/env python3
"""Between-tissue panel -- POOLED SF-activity prep (SLURM CPU, LOCAL FILES
ONLY, NO NETWORK). Same procedure as scripts/99_subregion_activity_prep.py,
but pooling ALL 500 samples (100 per tissue x 5 tissues) into ONE signature
centered on the GLOBAL (pooled) mean PSI, instead of five separate
per-group-mean-centered signatures. This puts NES on one common scale across
tissues for the between-tissue panel. Does NOT touch the per-tissue
subregion_rerun/<GROUP>/ outputs used by the within-tissue correlation.

Regulon: identical to 99_subregion_activity_prep.py (group-independent by
construction -- verified byte-identical across all 5 existing per-tissue
activity_regulon.tsv files).

Writes:
  results/subregion_rerun/POOLED/activity_signature.tsv
  results/subregion_rerun/POOLED/activity_regulon.tsv
"""
import csv
import gzip
import os

import pandas as pd

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
PSI_DIR = os.environ.get("SPLICING_EMBEDDINGS_ROOT", ".") + "/data/processed/psi"
NET_DIR = f"{ROOT}/tools/viper_splicing/data/empirical_sf_networks-EX"
RES = f"{ROOT}/results"
GRPTSV = f"{ROOT}/data/external/subregion_rerun/sample_groups.tsv"

OUT = f"{RES}/subregion_rerun/POOLED"
os.makedirs(OUT, exist_ok=True)
MIN_TARGETS = 20


def load_samples():
    samples = []
    groups = {}
    with open(GRPTSV) as fh:
        r = csv.DictReader(fh, delimiter="\t")
        for row in r:
            samples.append(row["sample_id"])
            groups[row["sample_id"]] = row["group"]
    return samples, groups


def load_crosswalk():
    m = {}
    with open(f"{RES}/crosswalk_v2_event_map.tsv") as fh:
        r = csv.DictReader(fh, delimiter="\t")
        for row in r:
            m[row["our_event_id"]] = row["vastdb_event_id"]
    return m


def build_combined_regulon(crosswalk):
    best_net = {}
    with open(f"{RES}/crosswalk_v2_factor_coverage.tsv") as fh:
        r = csv.DictReader(fh, delimiter="\t")
        for row in r:
            factor = row["factor"]
            n_mapped = int(row["n_mapped"])
            if n_mapped < MIN_TARGETS:
                continue
            if factor not in best_net or n_mapped > best_net[factor][1]:
                best_net[factor] = (row["network"], n_mapped)
    print(f"scorable factors (>= {MIN_TARGETS} mapped targets): {len(best_net)}")

    mapped_vastdb_ids = set(crosswalk.values())
    net_to_factors = {}
    for factor, (net, _) in best_net.items():
        net_to_factors.setdefault(net, set()).add(factor)

    edges = []
    for net, factors in net_to_factors.items():
        path = f"{NET_DIR}/{net}-delta_psi.tsv.gz"
        with gzip.open(path, "rt") as fh:
            header = fh.readline().rstrip("\n").split("\t")
            col = {name: i for i, name in enumerate(header)}
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                gene = parts[col["GENE"]]
                if gene not in factors:
                    continue
                target = parts[col["target"]]
                if target not in mapped_vastdb_ids:
                    continue
                tfmode = parts[col["tfmode"]]
                likelihood = parts[col["likelihood"]]
                edges.append((gene, target, tfmode, likelihood))
    return edges


def main():
    samples, groups = load_samples()
    print(f"POOLED: {len(samples)} samples across {len(set(groups.values()))} tissues")
    from collections import Counter
    print("per-tissue counts:", dict(Counter(groups.values())))

    crosswalk = load_crosswalk()
    df = pd.read_parquet(f"{PSI_DIR}/psi_matrix.parquet", columns=samples)
    df = df[df.index.isin(crosswalk)]
    n_after_crosswalk = len(df)
    min_present = int(0.75 * len(samples))
    n_present = df[samples].notna().sum(axis=1)
    df = df[n_present >= min_present]
    df[samples] = df[samples].apply(lambda row: row.fillna(row.median()), axis=1)
    print(f"events after crosswalk filter: {n_after_crosswalk}, after >= "
          f"{min_present}/{len(samples)} present (median-imputed): {len(df)}")

    df["vastdb_event_id"] = df.index.map(crosswalk)
    n_before_dedup = len(df)
    df = df.drop_duplicates(subset="vastdb_event_id", keep="first")
    print(f"dropped {n_before_dedup - len(df)} non-unique vastdb_event_id matches; {len(df)} remain 1:1")

    # POOLED-mean-centered signature (global mean across all 500 samples,
    # NOT per-tissue) -- this is the change that puts NES on one common scale.
    ref_mean = df[samples].mean(axis=1)
    sig = df[samples].subtract(ref_mean, axis=0)
    sig.insert(0, "EVENT", df["vastdb_event_id"].values)
    sig.to_csv(f"{OUT}/activity_signature.tsv", sep="\t", index=False)
    print(f"Wrote {OUT}/activity_signature.tsv ({len(sig)} events x {len(samples)} samples)")

    edges = build_combined_regulon(crosswalk)
    factors_in_regulon = {e[0] for e in edges}
    with open(f"{OUT}/activity_regulon.tsv", "w") as fh:
        fh.write("regulator\ttarget\ttfmode\tlikelihood\n")
        for gene, target, tfmode, likelihood in edges:
            fh.write(f"{gene}\t{target}\t{tfmode}\t{likelihood}\n")
    print(f"Wrote {OUT}/activity_regulon.tsv ({len(edges)} edges, {len(factors_in_regulon)} factors)")


if __name__ == "__main__":
    main()
