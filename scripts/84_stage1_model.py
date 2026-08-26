#!/usr/bin/env python3
"""Stage 1 -- PARTS 2, 3, 4 (SLURM CPU, LOCAL FILES ONLY, NO NETWORK).

PART 2 (proliferation baseline, run BEFORE any activity model): how much
IRratio_corrected variance is explained by the proliferation proxy alone
(univariate), and incrementally over a cis-only baseline.

PART 3 (whole-tissue holdout predictive test): for each of the 5 tissues held
out in turn (leave-one-tissue-out, train on the other 4), compare:
  (a) cis-only
  (b) cis + proliferation + technical
  (c) cis + proliferation + technical + SF-activity (top-10 PCs of the
      138-factor activity matrix, PCA FIT ON TRAINING SAMPLES ONLY to avoid
      leakage, then projected onto the held-out tissue)
Ridge regression (alpha=1.0, standardized numeric features) pooled across all
(intron,sample) rows. Reports pooled held-out R^2 for a/b/c, and the
per-intron distribution of R^2_c - R^2_b on held-out data (introns with
>=6/8 held-out samples).

PART 4 (attribution): using ALL 40 samples (no train/test), regress out
cis+proliferation+technical (one pooled fit) to get per-(intron,sample)
residuals, then correlate each intron's residual (across its available
samples) against each of the 138 raw factor activities. Reports, for introns
in the "improved" set from Part 3 (per-intron median delta R^2 > 0 across the
folds it appears in), which single factor best explains the residual, and
aggregates a top-factors table.

Writes: results/stage1/part2_proliferation_baseline.md,
        results/stage1/part3_loto_predictive_test.md + per_intron_delta_r2.tsv,
        results/stage1/part4_attribution.md + top_factors.tsv
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
OUT = f"{RES}/stage1"
N_PCS = 10
TISSUES = ["BRAIN", "BLOOD", "MUSCLE", "TESTIS", "LIVER"]


def load_master():
    df = pd.read_parquet(f"{OUT}/master_table.parquet")
    n0 = len(df)
    df = df.dropna(subset=["IRratio_corrected", "gc_content", "mappability_score"]).copy()
    print(f"dropped {n0 - len(df)} rows with NaN IRratio_corrected/gc_content/mappability_score "
          f"(engine leaves these blank for a small subset of shape-unfittable/edge-case introns "
          f"even after the high-confidence filter); {len(df)} remain")
    df["log_length"] = np.log10(df["length"])
    return df


def cis_transformer():
    num = ["log_length", "gc_content", "mappability_score"]
    cat = ["length_tier", "host_biotype", "minor_intron_U12", "polyA_site_present", "alt3ss_present"]
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ]), num + cat


def part2(df):
    print("=== PART 2: proliferation baseline ===")
    y = df["IRratio_corrected"].values

    # (i) univariate: prolif alone
    X_uni = df[["prolif_score"]].values
    m_uni = LinearRegression().fit(X_uni, y)
    r2_uni = r2_score(y, m_uni.predict(X_uni))

    # (ii) incremental over cis-only
    ct, cis_feats = cis_transformer()
    cis_pipe = Pipeline([("ct", ct), ("lr", LinearRegression())])
    cis_pipe.fit(df[cis_feats], y)
    r2_cis = r2_score(y, cis_pipe.predict(df[cis_feats]))

    ct2, _ = cis_transformer()
    cisprolif_pipe = Pipeline([("ct", ColumnTransformer([
        ("num", StandardScaler(), ["log_length", "gc_content", "mappability_score",
                                    "prolif_score", "log10_depth", "rin"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         ["length_tier", "host_biotype", "minor_intron_U12", "polyA_site_present", "alt3ss_present"]),
    ])), ("lr", LinearRegression())])
    feats2 = ["log_length", "gc_content", "mappability_score", "prolif_score", "log10_depth", "rin",
              "length_tier", "host_biotype", "minor_intron_U12", "polyA_site_present", "alt3ss_present"]
    cisprolif_pipe.fit(df[feats2], y)
    r2_cisprolif = r2_score(y, cisprolif_pipe.predict(df[feats2]))

    with open(f"{OUT}/part2_proliferation_baseline.md", "w") as md:
        md.write("# Part 2 -- proliferation baseline (fit BEFORE any activity model)\n\n")
        md.write(f"- n rows (intron x sample, high-confidence, all tissues pooled): {len(df)}\n")
        md.write(f"- **R^2, proliferation proxy ALONE (univariate, no cis, no other covariates): "
                 f"{r2_uni:.4f}**\n")
        md.write(f"- R^2, cis-only baseline (length, GC, mappability, length_tier, host_biotype, "
                 f"minor_intron_U12, polyA_site_present, alt3ss_present): {r2_cis:.4f}\n")
        md.write(f"- R^2, cis + proliferation + technical (RIN, log10 depth): {r2_cisprolif:.4f}\n")
        md.write(f"- **incremental R^2 from adding proliferation+technical over cis-only: "
                 f"{r2_cisprolif - r2_cis:.4f}**\n\n")
        md.write("This is the bar the SF-activity model (Part 3) must beat on held-out tissues.\n")
    print(f"R^2 prolif-alone={r2_uni:.4f}, cis-only={r2_cis:.4f}, cis+prolif={r2_cisprolif:.4f}, "
          f"incremental={r2_cisprolif - r2_cis:.4f}")
    return feats2


def fit_predict(df_train, df_test, feats, factor_cols=None, pca=None):
    ct = ColumnTransformer([
        ("num", StandardScaler(), [f for f in feats if f not in
         ["length_tier", "host_biotype", "minor_intron_U12", "polyA_site_present", "alt3ss_present"]]),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         [f for f in feats if f in
          ["length_tier", "host_biotype", "minor_intron_U12", "polyA_site_present", "alt3ss_present"]]),
    ])
    Xtr = df_train[feats]
    Xte = df_test[feats]
    if factor_cols is not None:
        pcs_tr = pca.transform(df_train[factor_cols].values)[:, :N_PCS]
        pcs_te = pca.transform(df_test[factor_cols].values)[:, :N_PCS]
        pc_names = [f"activity_pc{i}" for i in range(N_PCS)]
        Xtr = pd.concat([Xtr.reset_index(drop=True),
                          pd.DataFrame(pcs_tr, columns=pc_names)], axis=1)
        Xte = pd.concat([Xte.reset_index(drop=True),
                          pd.DataFrame(pcs_te, columns=pc_names)], axis=1)
        ct = ColumnTransformer([
            ("num", StandardScaler(), [f for f in feats if f not in
             ["length_tier", "host_biotype", "minor_intron_U12", "polyA_site_present", "alt3ss_present"]] + pc_names),
            ("cat", OneHotEncoder(handle_unknown="ignore"),
             [f for f in feats if f in
              ["length_tier", "host_biotype", "minor_intron_U12", "polyA_site_present", "alt3ss_present"]]),
        ])
    pipe = Pipeline([("ct", ct), ("ridge", Ridge(alpha=1.0))])
    pipe.fit(Xtr, df_train["IRratio_corrected"].values)
    pred = pipe.predict(Xte)
    return pred


def part3(df, feats_b):
    print("\n=== PART 3: leave-one-tissue-out predictive test ===")
    factor_cols = [c for c in df.columns if c not in
                   ["intron_id", "IRratio_corrected", "retention_confidence", "sample_id", "tissue",
                    "length", "log_length", "length_tier", "gc_content", "mappability_score",
                    "host_biotype", "minor_intron_U12", "polyA_site_present", "alt3ss_present",
                    "mki67_tpm", "pcna_tpm", "prolif_score", "log10_depth", "rin"]]
    print(f"activity factor columns: {len(factor_cols)}")

    feats_a = [f for f in feats_b if f not in ["prolif_score", "log10_depth", "rin"]]

    all_test_rows = []
    fold_summ = []
    for held_out in TISSUES:
        train = df[df["tissue"] != held_out]
        test = df[df["tissue"] == held_out]

        train_sample_act = train.drop_duplicates("sample_id")[factor_cols].values
        pca = PCA(n_components=N_PCS).fit(train_sample_act)
        var_explained = pca.explained_variance_ratio_.sum()

        pred_a = fit_predict(train, test, feats_a)
        pred_b = fit_predict(train, test, feats_b)
        pred_c = fit_predict(train, test, feats_b, factor_cols=factor_cols, pca=pca)

        r2_a = r2_score(test["IRratio_corrected"], pred_a)
        r2_b = r2_score(test["IRratio_corrected"], pred_b)
        r2_c = r2_score(test["IRratio_corrected"], pred_c)
        fold_summ.append((held_out, len(test), var_explained, r2_a, r2_b, r2_c))
        print(f"held out {held_out}: n_test={len(test)} pca_var_expl(10pc)={var_explained:.2f} "
              f"R2_a(cis)={r2_a:.4f} R2_b(cis+prolif)={r2_b:.4f} R2_c(+activity)={r2_c:.4f} "
              f"delta(c-b)={r2_c-r2_b:.4f}")

        t = test[["intron_id", "sample_id", "tissue", "IRratio_corrected"]].copy()
        t["pred_a"] = pred_a
        t["pred_b"] = pred_b
        t["pred_c"] = pred_c
        t["held_out_fold"] = held_out
        all_test_rows.append(t)

    all_test = pd.concat(all_test_rows, ignore_index=True)
    overall_r2_a = r2_score(all_test["IRratio_corrected"], all_test["pred_a"])
    overall_r2_b = r2_score(all_test["IRratio_corrected"], all_test["pred_b"])
    overall_r2_c = r2_score(all_test["IRratio_corrected"], all_test["pred_c"])
    print(f"\nOVERALL (all 5 folds concatenated): R2_a={overall_r2_a:.4f} R2_b={overall_r2_b:.4f} "
          f"R2_c={overall_r2_c:.4f} delta(c-b)={overall_r2_c-overall_r2_b:.4f}")

    # per-intron R^2 on held-out data, per fold, for introns with >=6/8 held-out samples
    per_intron_rows = []
    for held_out, sub in all_test.groupby("held_out_fold"):
        n_per_intron = sub.groupby("intron_id").size()
        ok_introns = n_per_intron[n_per_intron >= 6].index
        for iid in ok_introns:
            g = sub[sub["intron_id"] == iid]
            if g["IRratio_corrected"].std() == 0:
                continue
            r2_b_i = r2_score(g["IRratio_corrected"], g["pred_b"])
            r2_c_i = r2_score(g["IRratio_corrected"], g["pred_c"])
            per_intron_rows.append((iid, held_out, len(g), r2_b_i, r2_c_i, r2_c_i - r2_b_i))
    per_intron = pd.DataFrame(per_intron_rows, columns=["intron_id", "held_out_fold", "n",
                                                          "r2_b", "r2_c", "delta_r2"])
    per_intron.to_csv(f"{OUT}/per_intron_delta_r2.tsv", sep="\t", index=False)

    with open(f"{OUT}/part3_loto_predictive_test.md", "w") as md:
        md.write("# Part 3 -- leave-one-tissue-out predictive test\n\n")
        md.write("Ridge (alpha=1.0), pooled across (intron,sample) rows. Activity entered as "
                 f"top-{N_PCS} PCs of the 138-factor activity matrix, PCA fit on TRAINING "
                 "samples only (no leakage).\n\n")
        md.write("| held-out tissue | n test rows | activity PCA var. explained (10 PCs) | "
                 "R2 cis-only | R2 cis+prolif | R2 cis+prolif+activity | delta (c-b) |\n")
        md.write("|---|---|---|---|---|---|---|\n")
        for held_out, n, ve, r2a, r2b, r2c in fold_summ:
            md.write(f"| {held_out} | {n} | {ve:.2f} | {r2a:.4f} | {r2b:.4f} | {r2c:.4f} | "
                     f"{r2c-r2b:+.4f} |\n")
        md.write(f"\n**OVERALL (all 5 held-out folds concatenated): R2 cis-only={overall_r2_a:.4f}, "
                 f"cis+prolif={overall_r2_b:.4f}, cis+prolif+activity={overall_r2_c:.4f}, "
                 f"delta={overall_r2_c-overall_r2_b:+.4f}**\n\n")
        md.write(f"## Per-intron delta R^2 (c - b) on held-out data (introns with >=6/8 "
                 f"held-out samples, n={len(per_intron)} intron x fold observations)\n\n")
        md.write(per_intron["delta_r2"].describe().to_frame().to_markdown())
        md.write(f"\n\nfraction with delta_r2 > 0: {(per_intron['delta_r2'] > 0).mean():.3f}\n")
        md.write(f"fraction with delta_r2 > 0.05: {(per_intron['delta_r2'] > 0.05).mean():.3f}\n")
    print(f"Wrote {OUT}/part3_loto_predictive_test.md, {OUT}/per_intron_delta_r2.tsv")
    return all_test, per_intron, factor_cols


def part4(df, all_test, per_intron, feats_b, factor_cols):
    print("\n=== PART 4: attribution ===")
    # pooled cis+prolif fit on ALL 40 samples -> residuals
    ct = ColumnTransformer([
        ("num", StandardScaler(), ["log_length", "gc_content", "mappability_score",
                                    "prolif_score", "log10_depth", "rin"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         ["length_tier", "host_biotype", "minor_intron_U12", "polyA_site_present", "alt3ss_present"]),
    ])
    pipe = Pipeline([("ct", ct), ("lr", LinearRegression())])
    pipe.fit(df[feats_b], df["IRratio_corrected"].values)
    df = df.copy()
    df["residual"] = df["IRratio_corrected"].values - pipe.predict(df[feats_b])

    pivot_resid = df.pivot_table(index="sample_id", columns="intron_id", values="residual")
    activity_by_sample = df.drop_duplicates("sample_id").set_index("sample_id")[factor_cols]
    activity_by_sample = activity_by_sample.reindex(pivot_resid.index)

    n_obs = pivot_resid.notna().sum(axis=0)
    keep_introns = n_obs[n_obs >= 20].index
    pivot_resid = pivot_resid[keep_introns]
    print(f"introns with >=20/40 samples for attribution correlation: {len(keep_introns)}")

    corr_rows = []
    for factor in factor_cols:
        c = pivot_resid.corrwith(activity_by_sample[factor], method="pearson")
        for iid, r in c.items():
            if pd.notna(r):
                corr_rows.append((iid, factor, r))
    corr_df = pd.DataFrame(corr_rows, columns=["intron_id", "factor", "r"])
    corr_df["abs_r"] = corr_df["r"].abs()

    best_per_intron = corr_df.sort_values("abs_r", ascending=False).drop_duplicates("intron_id")

    improved = per_intron.groupby("intron_id")["delta_r2"].median()
    improved_introns = set(improved[improved > 0].index)
    print(f"introns with median held-out delta_r2 > 0 (Part 3): {len(improved_introns)}")

    best_improved = best_per_intron[best_per_intron["intron_id"].isin(improved_introns)]
    top_factors_improved = (best_improved.groupby("factor").size()
                             .sort_values(ascending=False).rename("n_introns_top_hit"))
    top_factors_all = (best_per_intron.groupby("factor").size()
                        .sort_values(ascending=False).rename("n_introns_top_hit"))

    top_factors_improved.to_frame().to_csv(f"{OUT}/top_factors.tsv", sep="\t")
    corr_df.to_csv(f"{OUT}/attribution_correlations.tsv", sep="\t", index=False)

    with open(f"{OUT}/part4_attribution.md", "w") as md:
        md.write("# Part 4 -- attribution: which factors carry the signal\n\n")
        md.write(f"- introns with >=20/40 samples usable for residual-vs-activity correlation: "
                 f"{len(keep_introns)}\n")
        md.write(f"- introns with median held-out delta R^2 (Part 3, c vs b) > 0: "
                 f"{len(improved_introns)}\n\n")
        md.write("## Top factors -- best single-factor |correlation| hit, restricted to the "
                 "'improved' intron set\n\n")
        md.write(top_factors_improved.head(20).to_frame().to_markdown())
        md.write("\n\n## Top factors -- best single-factor |correlation| hit, ALL attribution-eligible introns (for comparison)\n\n")
        md.write(top_factors_all.head(20).to_frame().to_markdown())
        md.write("\n\n## Sanity check: known neural/tissue-specific SFs, if present\n\n")
        known = ["RBFOX2", "RBFOX1", "NOVA1", "NOVA2", "PTBP1", "PTBP2", "MBNL1", "MBNL2",
                 "QKI", "CELF1", "CELF2", "ESRP1", "ESRP2"]
        present = [f for f in known if f in factor_cols]
        for f in present:
            sub = corr_df[corr_df["factor"] == f]
            n_strong = (sub["abs_r"] > 0.5).sum()
            md.write(f"- {f}: median |r|={sub['abs_r'].median():.3f}, "
                     f"n introns with |r|>0.5: {n_strong}/{len(sub)}\n")
    print(f"Wrote {OUT}/part4_attribution.md, {OUT}/top_factors.tsv, {OUT}/attribution_correlations.tsv")


def main():
    df = load_master()
    print(f"master table: {len(df)} rows, {df['intron_id'].nunique()} introns, "
          f"{df['sample_id'].nunique()} samples")
    feats_b = part2(df)
    all_test, per_intron, factor_cols = part3(df, feats_b)
    part4(df, all_test, per_intron, feats_b, factor_cols)


if __name__ == "__main__":
    sys.exit(main())
