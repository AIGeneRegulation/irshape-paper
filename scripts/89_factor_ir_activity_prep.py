#!/usr/bin/env python3
"""Factor-IR attribution -- PART 1e: SF-activity prep, PER TISSUE (SLURM CPU,
LOCAL FILES ONLY, NO NETWORK).

For ONE tissue (argv[1]), builds the VIPER input using that tissue's OWN 60
samples only, with a signature centered on THAT TISSUE's own mean PSI (not a
global cross-tissue mean) -- this is the correct design for a WITHIN-tissue,
across-individual association test: a global-mean-centered signature would
have each sample's deviation dominated by "which tissue is this," swamping
genuine within-tissue individual variation in activity.

Regulon: ALL 208 v2-crosswalk-scorable factors (>=20 mapped targets in their
best network, per crosswalk_v2_factor_coverage.tsv), not just the 138 that
also had a mapped target inside the smaller Stage-1 event pool -- this task
asks for "all 208 scorable factors" explicitly.

Writes:
  results/factor_ir/<tissue>/activity_signature.tsv
  results/factor_ir/<tissue>/activity_regulon.tsv
"""
import csv
import gzip
import os
import sys

import pandas as pd

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
PSI_DIR = os.environ.get("SPLICING_EMBEDDINGS_ROOT", ".") + "/data/processed/psi"
NET_DIR = f"{ROOT}/tools/viper_splicing/data/empirical_sf_networks-EX"
RES = f"{ROOT}/results"
GRPTSV = f"{ROOT}/data/external/factor_ir/sample_groups.tsv"

TISSUE = sys.argv[1]
OUT = f"{RES}/factor_ir/{TISSUE}"
os.makedirs(OUT, exist_ok=True)
MIN_TARGETS = 20


def load_samples():
    samples = []
    with open(GRPTSV) as fh:
        r = csv.DictReader(fh, delimiter="\t")
        for row in r:
            if row["tissue"] == TISSUE:
                samples.append(row["sample_id"])
    return samples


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
    samples = load_samples()
    print(f"tissue={TISSUE}: {len(samples)} samples")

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

    # tissue-own-mean-centered signature (NOT global mean -- see docstring)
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
    sys.exit(main())
