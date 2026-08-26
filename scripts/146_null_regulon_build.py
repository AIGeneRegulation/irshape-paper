#!/usr/bin/env python3
"""Null-regulon control -- PART 1: build 200 null regulons, PER TISSUE
(SLURM CPU, LOCAL FILES ONLY, NO NETWORK). argv[1] = tissue.

WHY: the existing permutation test (scripts/141_targets_permutation.py)
shuffles a factor's REAL activity vector across donors. That destroys the
donor-level structure along with the biology, so it cannot answer whether
ANY size-matched regulon -- real donor structure intact -- acquires
thousands of downstream IR targets. This script builds the null regulons
needed to ask that question directly: same VIPER machinery, same donor
structure, fake gene sets.

Design (template-based stratified resampling), matched on all three axes
the task requires simultaneously:
  (a) regulon size: each null regulon N copies the size of one randomly
      drawn REAL, VIPER-scorable (mapped size >= 20) factor in this tissue
      ("template"), so the null size distribution IS the real per-tissue
      empirical size distribution (by construction, not just similar).
  (b) target-gene expression level in this tissue: each of the template's
      real target events is replaced by a randomly drawn event from the
      SAME expression decile (host-gene median GTEx TPM in this tissue),
      so the null regulon's target-expression distribution tracks its
      template's, event-for-event.
  (c) event coverage: the pool to draw null targets from is restricted to
      events that are (i) in results/crosswalk_v2_event_map.tsv (passed
      the VastDB coordinate crosswalk) AND (ii) present in this tissue's
      own activity_signature.tsv (the "measurable" definition already
      enforced when that signature was built: crosswalk-passed cassette
      exon events with PSI present in >=75% of this tissue's samples,
      scripts/99_subregion_activity_prep.py) AND (iii) have a resolvable
      host-gene GTEx median TPM in this tissue (>=98% of the measurable
      pool in every tissue tested; the <2% without a resolvable gene are
      excluded from the null-target pool, logged below).
  tfmode/likelihood on each null edge are copied from the template edge
  they replace (not redrawn), so the null regulon also reproduces the
  real regulon's tfmode-sign-balance and likelihood-weight distribution --
  those are known VIPER-activity-magnitude confounders and are matched
  for free by this design.

Writes (to results/trans_biology/null_regulons/):
  activity_regulon_null_<TISSUE>.tsv    (regulator=NULL_0001.., target,
                                          tfmode, likelihood) -- same
                                          4-column schema as
                                          activity_regulon.tsv, ready for
                                          VIPER via scripts/147.
  null_regulon_diagnostics_<TISSUE>.tsv (one row per null regulon: size,
                                          template factor, median host-gene
                                          TPM of the null vs the template)
  real_regulon_diagnostics_<TISSUE>.tsv (one row per real, VIPER-scorable
                                          factor in this tissue: size,
                                          median host-gene TPM) -- for the
                                          matching-diagnostics report.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
OUT_TB = f"{RES}/trans_biology"
SUBREGION = f"{RES}/subregion_rerun"
OUT = f"{OUT_TB}/null_regulons"
os.makedirs(OUT, exist_ok=True)

PSI_EVENTS_CSV = os.environ.get("SPLICING_EMBEDDINGS_ROOT", ".") + "/data/processed/psi/splice_events.csv"
CROSSWALK_V2 = f"{RES}/crosswalk_v2_event_map.tsv"
TPM_TABLE = f"{OUT_TB}/gtex_tissue_median_tpm.tsv"

N_NULL = 200
MIN_TARGETS = 20  # VIPER minsize, matches script 90/100's viper(..., minsize=20)
N_BINS = 10  # expression deciles for stratified target matching
TISSUES = ["CORTEX", "BLOOD", "MUSCLE", "TESTIS", "LIVER"]

TPM_COL = {
    "CORTEX": "median_tpm_CORTEX", "BLOOD": "median_tpm_BLOOD",
    "MUSCLE": "median_tpm_MUSCLE", "TESTIS": "median_tpm_TESTIS",
    "LIVER": "median_tpm_LIVER",
}
SEED_BASE = 20250000


def load_expression_pool(tissue):
    """our_event_id<->vastdb_event_id crosswalk (v2, the one actually used
    to build this tissue's activity_signature.tsv) joined to host gene_id
    (splice_events.csv) joined to that gene's median GTEx TPM in this
    tissue. Dedup on vastdb_event_id keep='first', identical to the dedup
    scripts/99_subregion_activity_prep.py applies when building the
    signature, so this pool's identity matches the signature 1:1."""
    cw = pd.read_csv(CROSSWALK_V2, sep="\t").drop_duplicates("vastdb_event_id", keep="first")
    ev = pd.read_csv(PSI_EVENTS_CSV, usecols=["event_id", "gene_id"])
    cw = cw.merge(ev, left_on="our_event_id", right_on="event_id", how="left")
    tpm = pd.read_csv(TPM_TABLE, sep="\t")
    tpm["gene_id_bare"] = tpm["gene_id"].str.split(".").str[0]
    tpm = tpm.drop_duplicates("gene_id_bare")
    col = TPM_COL[tissue]
    cw = cw.merge(tpm[["gene_id_bare", col]], left_on="gene_id", right_on="gene_id_bare", how="left")
    cw = cw.rename(columns={col: "tpm"})
    return cw[["vastdb_event_id", "gene_id", "tpm"]]


def main():
    tissue = sys.argv[1]
    print(f"=== [{tissue}] null regulon build ===", flush=True)
    rng = np.random.default_rng(SEED_BASE + TISSUES.index(tissue))

    reg = pd.read_csv(f"{SUBREGION}/{tissue}/activity_regulon.tsv", sep="\t")
    sig_events = pd.read_csv(f"{SUBREGION}/{tissue}/activity_signature.tsv", sep="\t",
                              usecols=["EVENT"])["EVENT"]
    measurable = set(sig_events)
    print(f"[{tissue}] measurable (crosswalk-passed + present) events: {len(measurable)}", flush=True)

    reg_mapped = reg[reg["target"].isin(measurable)].copy()
    sizes = reg_mapped.groupby("regulator").size()
    real_factors = sizes[sizes >= MIN_TARGETS].index.tolist()
    print(f"[{tissue}] VIPER-scorable real factors (mapped size >= {MIN_TARGETS}): {len(real_factors)}",
          flush=True)

    expr = load_expression_pool(tissue)
    expr = expr[expr["vastdb_event_id"].isin(measurable)]
    n_no_expr = expr["tpm"].isna().sum()
    print(f"[{tissue}] measurable events with resolvable host-gene TPM: "
          f"{expr['tpm'].notna().sum()}/{len(expr)} ({n_no_expr} excluded from null-target pool)", flush=True)
    pool = expr.dropna(subset=["tpm"]).reset_index(drop=True)

    # decile bin by TPM rank (rank-based to tolerate the many tied/zero-TPM genes)
    pool["bin"] = pd.qcut(pool["tpm"].rank(method="first"), N_BINS, labels=False)
    event_to_bin = dict(zip(pool["vastdb_event_id"], pool["bin"]))
    event_to_tpm = dict(zip(pool["vastdb_event_id"], pool["tpm"]))
    bin_to_events = pool.groupby("bin")["vastdb_event_id"].apply(list).to_dict()
    all_pool_events = pool["vastdb_event_id"].tolist()
    print(f"[{tissue}] null-target pool size: {len(pool)} events across {N_BINS} TPM deciles", flush=True)

    # --- real regulon diagnostics (size + median target-host-gene TPM) ---
    real_rows = []
    for factor in real_factors:
        targets = reg_mapped.loc[reg_mapped["regulator"] == factor, "target"].tolist()
        tpms = [event_to_tpm[t] for t in targets if t in event_to_tpm]
        real_rows.append({
            "factor": factor, "tissue": tissue, "n_targets": len(targets),
            "n_targets_with_tpm": len(tpms),
            "median_target_tpm": float(np.median(tpms)) if tpms else np.nan,
        })
    real_diag = pd.DataFrame(real_rows)
    real_diag.to_csv(f"{OUT}/real_regulon_diagnostics_{tissue}.tsv", sep="\t", index=False)
    print(f"[{tissue}] wrote real_regulon_diagnostics_{tissue}.tsv ({len(real_diag)} factors)", flush=True)

    # --- build N_NULL null regulons ---
    edges_out = []
    null_rows = []
    fallback_count = 0
    for i in range(1, N_NULL + 1):
        null_id = f"NULL_{i:04d}"
        template_factor = rng.choice(real_factors)
        template_edges = reg_mapped[reg_mapped["regulator"] == template_factor]

        chosen = set()
        null_edges = []
        for _, row in template_edges.iterrows():
            t_event = row["target"]
            b = event_to_bin.get(t_event)
            candidates = bin_to_events.get(b, []) if b is not None else all_pool_events
            candidates = [e for e in candidates if e not in chosen]
            if not candidates:
                candidates = [e for e in all_pool_events if e not in chosen]
                fallback_count += 1
            draw = candidates[rng.integers(len(candidates))]
            chosen.add(draw)
            null_edges.append((null_id, draw, row["tfmode"], row["likelihood"]))

        edges_out.extend(null_edges)
        drawn_tpms = [event_to_tpm[e] for _, e, _, _ in null_edges]
        template_tpms = [event_to_tpm[t] for t in template_edges["target"] if t in event_to_tpm]
        null_rows.append({
            "null_id": null_id, "tissue": tissue, "template_factor": template_factor,
            "n_targets": len(null_edges),
            "median_target_tpm": float(np.median(drawn_tpms)) if drawn_tpms else np.nan,
            "median_template_tpm": float(np.median(template_tpms)) if template_tpms else np.nan,
            "frac_overlap_with_template": len(chosen & set(template_edges["target"])) / len(null_edges),
        })

    null_reg_df = pd.DataFrame(edges_out, columns=["regulator", "target", "tfmode", "likelihood"])
    null_reg_df.to_csv(f"{OUT}/activity_regulon_null_{tissue}.tsv", sep="\t", index=False)
    print(f"[{tissue}] wrote activity_regulon_null_{tissue}.tsv "
          f"({len(null_reg_df)} edges, {null_reg_df['regulator'].nunique()} null regulons, "
          f"{fallback_count} bin-exhausted fallback draws)", flush=True)

    null_diag = pd.DataFrame(null_rows)
    null_diag.to_csv(f"{OUT}/null_regulon_diagnostics_{tissue}.tsv", sep="\t", index=False)
    print(f"[{tissue}] wrote null_regulon_diagnostics_{tissue}.tsv ({len(null_diag)} null regulons)", flush=True)

    # quick matching sanity print
    print(f"[{tissue}] size match: real median={sizes.loc[real_factors].median():.1f} "
          f"null median={null_diag['n_targets'].median():.1f}", flush=True)
    print(f"[{tissue}] expression match: real median_target_tpm median="
          f"{real_diag['median_target_tpm'].median():.3f} "
          f"null median_target_tpm median={null_diag['median_target_tpm'].median():.3f}", flush=True)
    print(f"[{tissue}] DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
