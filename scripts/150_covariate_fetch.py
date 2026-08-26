#!/usr/bin/env python3
"""Covariate adjustment -- PART 1: fetch the covariates that are NEW on top
of the existing pipeline's prolif_score + rin (results/subregion_rerun/
covariates.tsv). SLURM CPU, LOCAL FILES ONLY, NO NETWORK. No argv (loops
over all 5 tissues in one job -- these are small flat-file joins, not a
reason for a job array).

Adds, per sample (GTEx SAMPID / our sample_id), from the already-local GTEx
v8 annotation flat files (no API calls):
  - SMTSISCH (ischemic time, minutes) from GTEx_Analysis_v8_Annotations_
    SampleAttributesDS.txt, keyed on SAMPID == sample_id.
  - SEX (1=male, 2=female) and AGE (GTEx public age is decade-bucketed,
    e.g. "60-69" -- recoded to the bucket midpoint, e.g. 65.0) from
    GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt, keyed on SUBJID
    == the first two hyphen-fields of sample_id (e.g. GTEX-1117F).

Joined onto the existing rin / prolif_score / log10_depth from
results/subregion_rerun/covariates.tsv (same 100 donors x 5 tissues used by
scripts/141 and scripts/146-149).

Writes: results/trans_biology/covariates_extended_<TISSUE>.tsv
  (sample_id, tissue, rin, prolif_score, log10_depth, ischemic_time,
   age_mid, sex)
"""
import os

import pandas as pd

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
SUBREGION = f"{ROOT}/results/subregion_rerun"
OUT = f"{ROOT}/results/trans_biology"
os.makedirs(OUT, exist_ok=True)
GTEX_RAW = os.environ.get("SPLICING_EMBEDDINGS_ROOT", ".") + "/data/raw/gtex"

TISSUES = ["CORTEX", "BLOOD", "MUSCLE", "TESTIS", "LIVER"]


def age_bucket_to_mid(bucket):
    lo, hi = bucket.split("-")
    return (int(lo) + int(hi)) / 2.0


def main():
    cov = pd.read_csv(f"{SUBREGION}/covariates.tsv", sep="\t")
    cov = cov.dropna(subset=["sample_id"])
    print(f"loaded base covariates: {len(cov)} rows, {cov['group'].value_counts().to_dict()}", flush=True)

    attr = pd.read_csv(f"{GTEX_RAW}/GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt",
                        sep="\t", usecols=["SAMPID", "SMTSISCH"], low_memory=False)
    subj = pd.read_csv(f"{GTEX_RAW}/GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt",
                        sep="\t", usecols=["SUBJID", "SEX", "AGE"])

    cov["subjid"] = cov["sample_id"].str.split("-").str[:2].str.join("-")

    n_before = len(cov)
    cov = cov.merge(attr, left_on="sample_id", right_on="SAMPID", how="left")
    n_ischemic_missing = cov["SMTSISCH"].isna().sum()
    cov = cov.merge(subj, left_on="subjid", right_on="SUBJID", how="left")
    n_age_missing = cov["AGE"].isna().sum()
    assert len(cov) == n_before, "join changed row count -- duplicate SAMPID/SUBJID"

    cov["age_mid"] = cov["AGE"].apply(age_bucket_to_mid)
    cov = cov.rename(columns={"SMTSISCH": "ischemic_time", "SEX": "sex", "group": "tissue"})
    cov = cov[["sample_id", "tissue", "rin", "prolif_score", "log10_depth",
               "ischemic_time", "age_mid", "sex"]]

    print(f"ischemic_time missing: {n_ischemic_missing}/{n_before}; "
          f"age/sex missing: {n_age_missing}/{n_before}", flush=True)
    assert n_ischemic_missing == 0 and n_age_missing == 0, "unexpected missing GTEx phenotype join"

    for tissue in TISSUES:
        sub = cov[cov["tissue"] == tissue].reset_index(drop=True)
        out_path = f"{OUT}/covariates_extended_{tissue}.tsv"
        sub.to_csv(out_path, sep="\t", index=False)
        print(f"[{tissue}] wrote {out_path} ({len(sub)} donors) -- "
              f"ischemic_time median={sub['ischemic_time'].median():.0f}min "
              f"age_mid median={sub['age_mid'].median():.0f} "
              f"sex counts={sub['sex'].value_counts().to_dict()}", flush=True)

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
