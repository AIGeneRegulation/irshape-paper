#!/usr/bin/env python3
"""Crosswalk v2 -- PART 4 prep step (SLURM CPU, LOCAL FILES ONLY, NO NETWORK).

Same as script 70 (v1 smoke-test prep) but reads the v2 (CO_A-based) crosswalk
(results/crosswalk_v2_event_map.tsv, results/crosswalk_v2_factor_coverage.tsv
from script 72) instead of v1's, writing to a separate output dir so v1's smoke
test outputs are untouched. Same 20 Brain-Cortex vs 20 Whole-Blood sample pick,
same >=30/40-present + median-impute completeness rule, same
best-network-per-factor combined regulon construction -- only the crosswalk
input differs, to isolate the effect of v2 on the smoke test.

Writes:
  results/crosswalk_smoke_test_v2/signature.tsv
  results/crosswalk_smoke_test_v2/sample_groups.tsv
  results/crosswalk_smoke_test_v2/combined_regulon.tsv
"""
import csv
import gzip
import os
import sys

import pandas as pd
import pyarrow.parquet as pq

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
PSI_DIR = os.environ.get("SPLICING_EMBEDDINGS_ROOT", ".") + "/data/processed/psi"
ATTRS = os.environ.get("SPLICING_EMBEDDINGS_ROOT", ".") + "/data/raw/gtex/GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt"
NET_DIR = f"{ROOT}/tools/viper_splicing/data/empirical_sf_networks-EX"
RES = f"{ROOT}/results"
OUT = f"{RES}/crosswalk_smoke_test_v2"
os.makedirs(OUT, exist_ok=True)

N_PER_TISSUE = 20
TISSUE_A = "Brain - Cortex"
TISSUE_B = "Whole Blood"


def pick_samples(psi_columns):
    attrs = pd.read_csv(ATTRS, sep="\t", usecols=["SAMPID", "SMTSD"], low_memory=False)
    attrs = attrs[attrs["SAMPID"].isin(psi_columns)]
    a = attrs.loc[attrs["SMTSD"] == TISSUE_A, "SAMPID"].tolist()[:N_PER_TISSUE]
    b = attrs.loc[attrs["SMTSD"] == TISSUE_B, "SAMPID"].tolist()[:N_PER_TISSUE]
    assert len(a) == N_PER_TISSUE
    assert len(b) == N_PER_TISSUE
    return a, b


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
            if factor not in best_net or n_mapped > best_net[factor][1]:
                best_net[factor] = (row["network"], n_mapped)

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
    print("=== Loading PSI matrix column names ===")
    pf = pq.ParquetFile(f"{PSI_DIR}/psi_matrix.parquet")
    sample_cols = [c for c in pf.schema_arrow.names if c != "event_id"]

    brain, blood = pick_samples(sample_cols)
    print(f"picked {len(brain)} {TISSUE_A} + {len(blood)} {TISSUE_B} samples")
    chosen = brain + blood

    print("=== Loading v2 crosswalk (script 72 output) ===")
    crosswalk = load_crosswalk()
    print(f"crosswalked events available (v2): {len(crosswalk)}")

    print("=== Subsetting PSI matrix to chosen samples + crosswalked events ===")
    df = pd.read_parquet(f"{PSI_DIR}/psi_matrix.parquet", columns=chosen)
    df = df[df.index.isin(crosswalk)]
    n_after_crosswalk = len(df)
    min_present = int(0.75 * len(chosen))
    n_present = df[chosen].notna().sum(axis=1)
    df = df[n_present >= min_present]
    n_after_completeness = len(df)
    df[chosen] = df[chosen].apply(lambda row: row.fillna(row.median()), axis=1)
    print(f"events after crosswalk filter: {n_after_crosswalk}, after >= {min_present}/"
          f"{len(chosen)} present (median-imputed): {n_after_completeness}")

    df["vastdb_event_id"] = df.index.map(crosswalk)
    n_before_dedup = len(df)
    df = df.drop_duplicates(subset="vastdb_event_id", keep="first")
    print(f"dropped {n_before_dedup - len(df)} non-unique vastdb_event_id matches; "
          f"{len(df)} remain 1:1")

    ref_mean = df[blood].mean(axis=1)
    sig = df[chosen].subtract(ref_mean, axis=0)
    sig.insert(0, "EVENT", df["vastdb_event_id"].values)
    sig.to_csv(f"{OUT}/signature.tsv", sep="\t", index=False)
    print(f"Wrote {OUT}/signature.tsv ({len(sig)} events x {len(chosen)} samples)")

    with open(f"{OUT}/sample_groups.tsv", "w") as fh:
        fh.write("sample_id\ttissue\n")
        for s in brain:
            fh.write(f"{s}\t{TISSUE_A}\n")
        for s in blood:
            fh.write(f"{s}\t{TISSUE_B}\n")
    print(f"Wrote {OUT}/sample_groups.tsv")

    print("=== Building combined (best-network-per-factor) regulon ===")
    edges = build_combined_regulon(crosswalk)
    factors_in_regulon = {e[0] for e in edges}
    with open(f"{OUT}/combined_regulon.tsv", "w") as fh:
        fh.write("regulator\ttarget\ttfmode\tlikelihood\n")
        for gene, target, tfmode, likelihood in edges:
            fh.write(f"{gene}\t{target}\t{tfmode}\t{likelihood}\n")
    print(f"Wrote {OUT}/combined_regulon.tsv ({len(edges)} edges, {len(factors_in_regulon)} factors)")


if __name__ == "__main__":
    sys.exit(main())
