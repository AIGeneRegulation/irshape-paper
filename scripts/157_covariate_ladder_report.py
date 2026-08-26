#!/usr/bin/env python3
import os
"""Covariate ladder -- FINAL report. Aggregates the 4-level (L0-L3) x 5-tissue
x {real,null} rerun (scripts/156) into the requested deliverables, and
separately quantifies how much of each factor's (pre-residualization)
activity, and of mean retention, is explained by pc1-pc5 alone -- the
overcorrection-vs-confound diagnostic. SLURM CPU, LOCAL FILES ONLY, NO
NETWORK. No argv.

Writes:
  results/trans_biology/covariate_ladder.tsv
  results/trans_biology/covariate_ladder_pc_variance.tsv
  results/trans_biology/covariate_ladder_summary.md
  results/trans_biology/covariate_ladder_figure.pdf/.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
SUBREGION = f"{ROOT}/results/subregion_rerun"
OUT = f"{ROOT}/results/trans_biology"
NULLDIR = f"{OUT}/null_regulons"

TISSUES = ["CORTEX", "BLOOD", "MUSCLE", "TESTIS", "LIVER"]
LEVELS = [0, 1, 2, 3]
LEVEL_LABEL = {
    0: "L0: prolif_score, rin (published baseline)",
    1: "L1: L0 + ischemic_time, log10_depth",
    2: "L2: L1 + age_mid, sex, composition proxy",
    3: "L3: L2 + pc1-pc5 (full set, = scripts/153)",
}
PRIMARY_FDR = 0.01
NAMED_FACTORS = [("TIAL1", "TESTIS"), ("ILF2", "BLOOD"), ("SRRM4", "CORTEX"),
                  ("SRRM3", "CORTEX"), ("NOVA1", "CORTEX")]
MIN_SAMPLES_PER_INTRON = 50
PC_COVARS = [f"pc{k}" for k in range(1, 6)]

NON_FACTOR_COLS = ["intron_id", "IRratio_corrected", "retention_confidence", "sample_id", "group",
                   "length", "length_tier", "gc_content", "mappability_score", "host_biotype",
                   "minor_intron_U12", "polyA_site_present", "alt3ss_present", "intron_abundance_Ai",
                   "prolif_score", "log10_depth", "rin"]

COLOR_REAL = "#2a78d6"
COLOR_NULL_P95 = "#898781"
COLOR_HIGHLIGHT = "#eb6834"
COLOR_GRID = "#e1e0d9"
COLOR_AXIS = "#c3c2b7"
COLOR_TEXT_PRIMARY = "#0b0b0b"
COLOR_TEXT_SECONDARY = "#52514e"


def load_ladder():
    parts = []
    for level in LEVELS:
        for t in TISSUES:
            real = pd.read_csv(f"{OUT}/targets_permutation_summary_L{level}_{t}.tsv", sep="\t")
            real["kind"] = "real"
            null = pd.read_csv(f"{NULLDIR}/null_targets_permutation_summary_L{level}_{t}.tsv", sep="\t")
            null["kind"] = "null"
            for d in (real, null):
                d["level"] = level
                parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["n_targets"] = df["n_targets"].fillna(0)
    return df


def level_tissue_stats(df, level, tissue, fdr):
    real = df[(df["level"] == level) & (df["tissue"] == tissue) & (df["kind"] == "real") &
              (df["fdr_level"] == fdr)]
    null = df[(df["level"] == level) & (df["tissue"] == tissue) & (df["kind"] == "null") &
              (df["fdr_level"] == fdr)]
    null_p95 = null["n_targets"].quantile(0.95)
    frac_above = (real["n_targets"] > null_p95).mean() if len(real) else float("nan")
    return {
        "n_real": len(real), "n_real_with_target": int((real["n_targets"] > 0).sum()),
        "n_null": len(null),
        "null_median": null["n_targets"].median(), "null_p95": null_p95,
        "null_p99": null["n_targets"].quantile(0.99),
        "real_median": real["n_targets"].median(),
        "frac_real_above_null_p95": frac_above,
    }


def pc_variance_explained(tissue):
    """R^2 of raw (pre-residualization) activity / mean retention regressed on pc1-pc5 alone."""
    comp_pcs = pd.read_csv(f"{OUT}/composition_pcs_{tissue}.tsv", sep="\t").set_index("sample_id")
    pcs = comp_pcs[PC_COVARS]
    donors = pcs.index

    df = pd.read_parquet(f"{SUBREGION}/{tissue}/master_table.parquet")
    pivot_ir = df.pivot_table(index="sample_id", columns="intron_id", values="IRratio_corrected")
    n_obs = pivot_ir.notna().sum(axis=0)
    keep_introns = n_obs[n_obs >= MIN_SAMPLES_PER_INTRON].index
    mean_retention = pivot_ir[keep_introns].reindex(donors).mean(axis=1)

    factor_cols = [c for c in df.columns if c not in NON_FACTOR_COLS]
    real_activity = df.drop_duplicates("sample_id").set_index("sample_id")[factor_cols].reindex(donors)

    null_act = pd.read_csv(f"{NULLDIR}/activity_matrix_null_{tissue}.tsv", sep="\t").set_index("factor").T
    null_act.index.name = "sample_id"
    null_activity = null_act.reindex(donors)

    X = np.column_stack([np.ones(len(donors)), pcs.values])

    def r2_of(y):
        y = y.values.astype(float)
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        pred = X @ coef
        ss_res = ((y - pred) ** 2).sum(axis=0)
        ss_tot = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(ss_tot > 0, 1 - ss_res / ss_tot, np.nan)

    r2_retention = float(r2_of(mean_retention))
    r2_real = pd.Series(r2_of(real_activity), index=factor_cols)
    r2_null = pd.Series(r2_of(null_activity), index=null_activity.columns)
    return r2_retention, r2_real, r2_null


def main():
    ladder = load_ladder()
    ladder.to_csv(f"{OUT}/covariate_ladder.tsv", sep="\t", index=False)
    print(f"wrote {OUT}/covariate_ladder.tsv ({len(ladder)} rows)", flush=True)

    md = ["# Covariate ladder -- where do the activity-retention correlations collapse?\n"]
    md.append("Same residualize-then-permute procedure as `scripts/153` "
               "(`scripts/156_covariate_ladder.py`), rerun at 4 nested covariate levels:\n")
    for level in LEVELS:
        md.append(f"- {LEVEL_LABEL[level]}")
    md.append("")

    md.append(f"## Per-level, per-tissue summary (FDR={PRIMARY_FDR:.0%})\n")
    md.append("| level | tissue | real factors with any targets | real median targets | "
               "null median | null p95 | null p99 | frac real > null p95 |")
    md.append("|---|---|---|---|---|---|---|---|")
    stats_table = {}
    for level in LEVELS:
        for t in TISSUES:
            s = level_tissue_stats(ladder, level, t, PRIMARY_FDR)
            stats_table[(level, t)] = s
            md.append(f"| L{level} | {t} | {s['n_real_with_target']}/{s['n_real']} | "
                       f"{s['real_median']:.0f} | {s['null_median']:.0f} | {s['null_p95']:.0f} | "
                       f"{s['null_p99']:.0f} | {s['frac_real_above_null_p95']:.2f} |")
    md.append("")

    md.append("## Named real factors -- target counts across the ladder (FDR=1%)\n")
    md.append("| factor | tissue | " + " | ".join(f"L{lv}" for lv in LEVELS) + " |")
    md.append("|---|---|" + "---|" * len(LEVELS))
    named_rows = []
    for factor, tissue in NAMED_FACTORS:
        vals = []
        for level in LEVELS:
            row = ladder[(ladder["level"] == level) & (ladder["kind"] == "real") &
                         (ladder["tissue"] == tissue) & (ladder["factor"] == factor) &
                         (ladder["fdr_level"] == PRIMARY_FDR)]
            v = int(row["n_targets"].iloc[0]) if len(row) else None
            vals.append(v)
            named_rows.append({"factor": factor, "tissue": tissue, "level": level,
                                "n_targets": v})
        md.append(f"| {factor} | {tissue} | " +
                   " | ".join("NA" if v is None else str(v) for v in vals) + " |")
    md.append("")
    pd.DataFrame(named_rows).to_csv(f"{OUT}/covariate_ladder_named_factors.tsv", sep="\t", index=False)

    md.append("## L0 sanity check vs published baseline\n")
    md.append("L0 (prolif_score+rin) here ALSO residualizes activity on those two covariates "
               "(scripts/141/148 never residualized activity at all), so small deviations from "
               "`targets_permutation_summary.tsv` are expected; large deviations would indicate "
               "the ladder is wired incorrectly.\n")
    md.append("| factor | tissue | published (no activity resid.) | L0 (this ladder) |")
    md.append("|---|---|---|---|")
    published = pd.read_csv(f"{OUT}/targets_permutation_summary.tsv", sep="\t")
    for factor, tissue in NAMED_FACTORS:
        pub_row = published[(published["tissue"] == tissue) & (published["factor"] == factor) &
                             (published["fdr_level"] == PRIMARY_FDR)]
        l0_row = ladder[(ladder["level"] == 0) & (ladder["kind"] == "real") &
                        (ladder["tissue"] == tissue) & (ladder["factor"] == factor) &
                        (ladder["fdr_level"] == PRIMARY_FDR)]
        pub_v = int(pub_row["n_targets"].iloc[0]) if len(pub_row) else None
        l0_v = int(l0_row["n_targets"].iloc[0]) if len(l0_row) else None
        md.append(f"| {factor} | {tissue} | {pub_v} | {l0_v} |")
    md.append("")

    md.append("## PC1-5 variance-explained diagnostic (raw, pre-residualization activity/retention)\n")
    md.append("R^2 of a plain OLS regression of the RAW (pre-adjustment) value on pc1-pc5 alone. "
               "High R^2 for both real-factor activity and mean retention supports the "
               "over-correction interpretation (the PCs capture the same expression-derived "
               "splicing signal VIPER activity is inferred from); low R^2 would point to L3's "
               "collapse being driven by something else.\n")
    md.append("| tissue | R2(mean retention, pc1-5) | median R2(real activity) | p95 R2(real activity) "
               "| median R2(null activity) |")
    md.append("|---|---|---|---|---|")
    pcvar_rows = []
    for t in TISSUES:
        r2_ret, r2_real, r2_null = pc_variance_explained(t)
        md.append(f"| {t} | {r2_ret:.3f} | {r2_real.median():.3f} | {r2_real.quantile(0.95):.3f} | "
                   f"{r2_null.median():.3f} |")
        for factor, val in r2_real.items():
            pcvar_rows.append({"tissue": t, "kind": "real", "factor": factor, "r2_pc1_5": val})
        for factor, val in r2_null.items():
            pcvar_rows.append({"tissue": t, "kind": "null", "factor": factor, "r2_pc1_5": val})
        pcvar_rows.append({"tissue": t, "kind": "retention", "factor": "mean_retention",
                            "r2_pc1_5": r2_ret})
    md.append("")
    md.append("### Named factors specifically\n")
    md.append("| factor | tissue | R2(activity, pc1-5) |")
    md.append("|---|---|---|")
    pcvar_df = pd.DataFrame(pcvar_rows)
    pcvar_df.to_csv(f"{OUT}/covariate_ladder_pc_variance.tsv", sep="\t", index=False)
    for factor, tissue in NAMED_FACTORS:
        row = pcvar_df[(pcvar_df["tissue"] == tissue) & (pcvar_df["kind"] == "real") &
                        (pcvar_df["factor"] == factor)]
        v = row["r2_pc1_5"].iloc[0] if len(row) else None
        md.append(f"| {factor} | {tissue} | {'NA' if v is None else f'{v:.3f}'} |")
    md.append("")

    md.append("## Headline finding\n")
    collapse_level = {}
    for t in TISSUES:
        collapse_level[t] = None
        for level in LEVELS:
            s = stats_table[(level, t)]
            if s["real_median"] == 0 or s["frac_real_above_null_p95"] < 0.5:
                collapse_level[t] = level
                break
    md.append("Level at which real-factor separation from the null p95 first breaks down, per "
               "tissue (median real-factor target count hits 0, or fewer than half of real "
               "factors clear the null p95):\n")
    md.append("| tissue | collapse level | interpretation |")
    md.append("|---|---|---|")
    for t in TISSUES:
        lv = collapse_level[t]
        if lv is None:
            interp = "survives all 4 levels"
        elif lv <= 1:
            interp = "confounded by handling/technical covariates (RIN/prolif already known; " \
                     "ischemic time/depth explain the rest)"
        elif lv == 2:
            interp = "confounded by demographic/compositional covariates"
        else:
            interp = "survives L0-L2; only collapses when expression PCs are added -- " \
                     "consistent with PCs absorbing the same expression-derived signal VIPER " \
                     "activity is inferred from (over-correction), not a technical/compositional confound"
        md.append(f"| {t} | {'none' if lv is None else f'L{lv}'} | {interp} |")
    md.append("")

    with open(f"{OUT}/covariate_ladder_summary.md", "w") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"wrote {OUT}/covariate_ladder_summary.md", flush=True)

    make_figure(ladder, stats_table)


def log10p1(x):
    return np.log10(np.asarray(x, dtype=float) + 1.0)


def y_log_formatter():
    def fmt(val, pos):
        raw = 10 ** val - 1
        if raw < 1:
            return "0"
        if raw >= 1000:
            return f"{raw / 1000:.0f}k" if raw % 1000 == 0 else f"{raw:.0f}"
        return f"{raw:.0f}"
    return mticker.FuncFormatter(fmt)


def make_figure(ladder, stats_table):
    sub = ladder[ladder["fdr_level"] == PRIMARY_FDR]
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.2), dpi=200, sharey=True)
    fig.patch.set_facecolor("#fcfcfb")
    x = np.arange(len(LEVELS))

    for ax, t in zip(axes, TISSUES):
        ax.set_facecolor("#fcfcfb")
        real_median = [stats_table[(lv, t)]["real_median"] for lv in LEVELS]
        null_p95 = [stats_table[(lv, t)]["null_p95"] for lv in LEVELS]
        ax.plot(x, log10p1(real_median), color=COLOR_REAL, marker="o", lw=1.8,
                label="real factors (median)")
        ax.plot(x, log10p1(null_p95), color=COLOR_NULL_P95, marker="o", lw=1.8, linestyle="--",
                label="null p95")
        for factor, tissue in NAMED_FACTORS:
            if tissue != t:
                continue
            vals = []
            for level in LEVELS:
                row = sub[(sub["level"] == level) & (sub["kind"] == "real") &
                          (sub["tissue"] == t) & (sub["factor"] == factor)]
                vals.append(row["n_targets"].iloc[0] if len(row) else np.nan)
            ax.plot(x, log10p1(vals), marker="s", lw=1.3, color=COLOR_HIGHLIGHT, alpha=0.85,
                    label=factor)
        ax.set_xticks(x)
        ax.set_xticklabels([f"L{lv}" for lv in LEVELS], color=COLOR_TEXT_PRIMARY, fontsize=9)
        ax.yaxis.set_major_formatter(y_log_formatter())
        ax.set_yticks(log10p1([0, 1, 10, 100, 1000, 10000, 100000]))
        ax.grid(axis="y", color=COLOR_GRID, lw=0.7, zorder=0)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        for spine in ["left", "bottom"]:
            ax.spines[spine].set_color(COLOR_AXIS)
        ax.tick_params(colors=COLOR_TEXT_SECONDARY)
        ax.set_title(t, loc="left", fontsize=10.5, fontweight="bold", color=COLOR_TEXT_PRIMARY)
        ax.legend(loc="lower left", frameon=False, fontsize=6.5, labelcolor=COLOR_TEXT_SECONDARY)

    axes[0].set_ylabel("Targets at 1% FDR (log scale)", color=COLOR_TEXT_PRIMARY, fontsize=10)
    fig.tight_layout(w_pad=1.5)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/covariate_ladder_figure.{ext}", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"wrote {OUT}/covariate_ladder_figure.pdf and .png", flush=True)


if __name__ == "__main__":
    main()
