#!/usr/bin/env python3
"""Null-regulon control -- PART 4: combine real vs null (200 size/expression/
event-coverage-matched regulons per tissue) target-count and threshold
distributions, compute the requested comparison statistics, and render the
two-panel figure. SLURM CPU, LOCAL FILES ONLY, NO NETWORK. No argv.

Primary FDR level for all headline numbers: 1% (fdr_level == 0.01), matching
the WHY numbers in the task (TIAL1 31,701/testis, ILF2 21,698/blood, SRRM4
4,072/cortex, NOVA1 1,553/cortex all come from targets_permutation_summary.tsv
at fdr_level==0.01).

Writes:
  results/trans_biology/null_regulon_control.tsv         (long-form combined
      table: kind in {real, null}, tissue, factor/null_id, fdr_level,
      r_threshold, n_targets, n_donors, n_introns_tested)
  results/trans_biology/null_regulon_control_summary.md   (narrative report)
  results/trans_biology/null_regulon_control_panelA.pdf/.png
  results/trans_biology/null_regulon_control_panelB.pdf/.png
  results/trans_biology/null_regulon_control_figure.pdf/.png (combined 2-panel)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
OUT_TB = f"{ROOT}/results/trans_biology"
NULLDIR = f"{OUT_TB}/null_regulons"

TISSUES = ["CORTEX", "BLOOD", "MUSCLE", "TESTIS", "LIVER"]
PRIMARY_FDR = 0.01
NAMED_FACTORS = [("TIAL1", "TESTIS"), ("ILF2", "BLOOD"), ("SRRM4", "CORTEX"), ("NOVA1", "CORTEX")]

# dataviz skill reference palette (categorical slot 1 = blue, slot 2 = orange); null = muted ink gray
COLOR_REAL = "#2a78d6"
COLOR_NULL = "#898781"
COLOR_NULL_FILL = "#c3c2b7"
COLOR_HIGHLIGHT = "#eb6834"
COLOR_GRID = "#e1e0d9"
COLOR_AXIS = "#c3c2b7"
COLOR_TEXT_PRIMARY = "#0b0b0b"
COLOR_TEXT_SECONDARY = "#52514e"


def load_real():
    df = pd.read_csv(f"{OUT_TB}/targets_permutation_summary.tsv", sep="\t")
    df["kind"] = "real"
    return df


def load_null():
    parts = []
    for t in TISSUES:
        p = f"{NULLDIR}/null_targets_permutation_summary_{t}.tsv"
        d = pd.read_csv(p, sep="\t")
        d = d.rename(columns={"factor": "null_id"})
        d["kind"] = "null"
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df = df.rename(columns={"null_id": "factor"})
    return df


def main():
    real = load_real()
    null = load_null()
    combined = pd.concat([real, null], ignore_index=True)
    combined = combined[["kind", "tissue", "factor", "fdr_level", "r_threshold", "n_targets",
                          "n_null_expected", "n_introns_tested", "n_donors"]]
    combined.to_csv(f"{OUT_TB}/null_regulon_control.tsv", sep="\t", index=False)
    print(f"wrote {OUT_TB}/null_regulon_control.tsv ({len(combined)} rows)", flush=True)

    real1 = real[real["fdr_level"] == PRIMARY_FDR].copy()
    null1 = null[null["fdr_level"] == PRIMARY_FDR].copy()

    md = []
    md.append("# Null-regulon control -- report\n")
    md.append(f"200 null regulons per tissue, matched to the real per-tissue VIPER regulons on "
               f"(a) mapped target-count size, (b) host-gene expression (GTEx median TPM) of the "
               f"target events, and (c) drawn only from crosswalk-passed, measurable cassette-exon "
               f"events -- see `scripts/146_null_regulon_build.py` for the exact matching procedure. "
               f"Identical VIPER (minsize=20) and identical residualization + donor-permutation "
               f"1%-FDR threshold-grid pipeline as the real analysis "
               f"(`scripts/141_targets_permutation.py`), applied to the null regulons' activity "
               f"instead of the real factors'. All numbers below are at the 1% FDR level "
               f"(fdr_level=0.01) unless stated otherwise.\n")

    md.append("## Per-tissue null vs real target-count distribution (n_targets, FDR=1%)\n")
    md.append("| tissue | n_null | n_real | null median | null IQR | null p95 | null p99 | "
               "null max | real median | real max | frac real > null p95 |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")

    tissue_stats = {}
    for t in TISSUES:
        n_t = null1[null1["tissue"] == t]["n_targets"]
        r_t = real1[real1["tissue"] == t]["n_targets"]
        p95 = n_t.quantile(0.95)
        p99 = n_t.quantile(0.99)
        stats = {
            "n_null": len(n_t), "n_real": len(r_t),
            "null_median": n_t.median(), "null_q25": n_t.quantile(0.25), "null_q75": n_t.quantile(0.75),
            "null_p95": p95, "null_p99": p99, "null_max": n_t.max(),
            "real_median": r_t.median(), "real_max": r_t.max(),
            "frac_real_above_null_p95": (r_t > p95).mean() if len(r_t) else np.nan,
        }
        tissue_stats[t] = stats
        md.append(f"| {t} | {stats['n_null']} | {stats['n_real']} | {stats['null_median']:.0f} | "
                   f"[{stats['null_q25']:.0f}, {stats['null_q75']:.0f}] | {stats['null_p95']:.0f} | "
                   f"{stats['null_p99']:.0f} | {stats['null_max']:.0f} | {stats['real_median']:.0f} | "
                   f"{stats['real_max']:.0f} | {stats['frac_real_above_null_p95']:.1%} |")
    md.append("")

    md.append("## Named factors vs their tissue's null distribution (FDR=1%)\n")
    md.append("| factor | tissue | n_targets | null median (tissue) | fold over null median | "
               "null percentile | above null p95? | above null p99? |")
    md.append("|---|---|---|---|---|---|---|---|")
    named_rows = []
    for factor, tissue in NAMED_FACTORS:
        row = real1[(real1["factor"] == factor) & (real1["tissue"] == tissue)]
        n_t = null1[null1["tissue"] == tissue]["n_targets"].values
        if len(row) == 0:
            md.append(f"| {factor} | {tissue} | NOT FOUND at FDR=1% | | | | | |")
            continue
        n_targets = row["n_targets"].iloc[0]
        null_median = tissue_stats[tissue]["null_median"]
        fold = n_targets / null_median if null_median > 0 else np.inf
        percentile = 100.0 * (n_t <= n_targets).mean()
        above_p95 = n_targets > tissue_stats[tissue]["null_p95"]
        above_p99 = n_targets > tissue_stats[tissue]["null_p99"]
        named_rows.append({"factor": factor, "tissue": tissue, "n_targets": n_targets,
                            "null_median": null_median, "fold_over_null_median": fold,
                            "null_percentile": percentile, "above_null_p95": above_p95,
                            "above_null_p99": above_p99})
        md.append(f"| {factor} | {tissue} | {n_targets} | {null_median:.0f} | {fold:.1f}x | "
                   f"{percentile:.1f}th | {above_p95} | {above_p99} |")
    md.append("")
    pd.DataFrame(named_rows).to_csv(f"{OUT_TB}/null_regulon_control_named_factors.tsv", sep="\t", index=False)

    md.append("## Correlation threshold chosen to hit 1% FDR: null vs real, per tissue\n")
    md.append("| tissue | null r_thr median [IQR] (defined only) | frac null undefined (0 targets) | "
               "real r_thr median [IQR] (defined only) | frac real undefined (0 targets) |")
    md.append("|---|---|---|---|---|")
    for t in TISSUES:
        n_t = null1[null1["tissue"] == t]
        r_t = real1[real1["tissue"] == t]
        n_def = n_t["r_threshold"].dropna()
        r_def = r_t["r_threshold"].dropna()
        md.append(f"| {t} | {n_def.median():.2f} [{n_def.quantile(0.25):.2f}, {n_def.quantile(0.75):.2f}] | "
                   f"{n_t['r_threshold'].isna().mean():.1%} | "
                   f"{r_def.median():.2f} [{r_def.quantile(0.25):.2f}, {r_def.quantile(0.75):.2f}] | "
                   f"{r_t['r_threshold'].isna().mean():.1%} |")
    md.append("")

    # --- honest headline statement ---
    any_null_above_thousands = any(tissue_stats[t]["null_p99"] >= 1000 for t in TISSUES)
    frac_real_above_p95_overall = np.mean([tissue_stats[t]["frac_real_above_null_p95"] for t in TISSUES])
    md.append("## Headline finding\n")
    if any_null_above_thousands:
        worst = max(TISSUES, key=lambda t: tissue_stats[t]["null_p99"])
        md.append(f"**Null regulons -- matched on size, target-gene expression, and event coverage, "
                   f"with real donor structure intact -- can themselves acquire thousands of \"targets\" "
                   f"under this pipeline** (worst case: {worst} null p99 = "
                   f"{tissue_stats[worst]['null_p99']:.0f}). This is reported plainly: it means the "
                   f"donor-shuffle permutation test in `141_targets_permutation.py` is not, by itself, "
                   f"sufficient evidence that a factor's huge target count reflects real biology -- "
                   f"see the per-factor percentiles above for whether TIAL1/ILF2/SRRM4/NOVA1 specifically "
                   f"exceed what random regulons of the same size/expression/coverage achieve.\n")
    else:
        md.append(f"Null regulons -- matched on size, target-gene expression, and event coverage, with "
                   f"real donor structure intact -- do NOT reach the thousands-of-targets scale seen for "
                   f"TIAL1/ILF2/SRRM4/NOVA1 in any tissue (highest null p99 = "
                   f"{max(tissue_stats[t]['null_p99'] for t in TISSUES):.0f}). On average "
                   f"{frac_real_above_p95_overall:.1%} of real factors per tissue exceed their tissue's "
                   f"null 95th percentile, so a real factor clearing that bar is evidence the target "
                   f"count is not merely a property of regulon size/expression/coverage under this "
                   f"pipeline. The named factors' standing relative to their null distributions is in "
                   f"the table above.\n")

    with open(f"{OUT_TB}/null_regulon_control_summary.md", "w") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"wrote {OUT_TB}/null_regulon_control_summary.md", flush=True)

    make_figure(real1, null1, tissue_stats, named_rows)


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


def make_figure(real1, null1, tissue_stats, named_rows):
    named_lookup = {(r["factor"], r["tissue"]): r for r in named_rows}

    fig, (axA, axB) = plt.subplots(2, 1, figsize=(9, 9), dpi=200)
    fig.patch.set_facecolor("#fcfcfb")

    x_positions = np.arange(len(TISSUES))
    rng = np.random.default_rng(0)

    # ================= Panel A: target count (log) =================
    axA.set_facecolor("#fcfcfb")
    violin_data = [log10p1(null1[null1["tissue"] == t]["n_targets"].values) for t in TISSUES]
    vp = axA.violinplot(violin_data, positions=x_positions, widths=0.6, showmedians=False,
                         showextrema=False)
    for body in vp["bodies"]:
        body.set_facecolor(COLOR_NULL_FILL)
        body.set_edgecolor(COLOR_NULL)
        body.set_alpha(0.55)

    for i, t in enumerate(TISSUES):
        med = log10p1([tissue_stats[t]["null_median"]])[0]
        p95 = log10p1([tissue_stats[t]["null_p95"]])[0]
        axA.plot([i - 0.32, i + 0.32], [med, med], color=COLOR_NULL, lw=1.6, zorder=3)
        axA.plot([i - 0.32, i + 0.32], [p95, p95], color=COLOR_NULL, lw=1.2, ls="--", zorder=3)

        r_t = real1[real1["tissue"] == t]
        if len(r_t) == 0:
            continue
        jitter = rng.uniform(-0.18, 0.18, size=len(r_t))
        y = log10p1(r_t["n_targets"].values)
        axA.scatter(i + jitter, y, s=16, color=COLOR_REAL, alpha=0.45, edgecolors="none", zorder=2)

        p99 = tissue_stats[t]["null_p99"]
        to_label = r_t[r_t["n_targets"] > p99]
        for _, row in to_label.iterrows():
            yy = log10p1([row["n_targets"]])[0]
            axA.annotate(row["factor"], xy=(i, yy), xytext=(i + 0.30, yy),
                         fontsize=7.5, color=COLOR_HIGHLIGHT, va="center", ha="left",
                         fontweight="bold")
            axA.scatter([i], [yy], s=26, color=COLOR_HIGHLIGHT, zorder=4, edgecolors="none")

    axA.set_xticks(x_positions)
    axA.set_xticklabels(TISSUES, color=COLOR_TEXT_PRIMARY, fontsize=10)
    axA.set_ylabel("Targets at 1% FDR (log scale)", color=COLOR_TEXT_PRIMARY, fontsize=10)
    axA.yaxis.set_major_formatter(y_log_formatter())
    max_y = log10p1([max(tissue_stats[t]["real_max"] for t in TISSUES) * 1.3])[0]
    axA.set_ylim(-0.1, max_y)
    axA.set_yticks(log10p1([0, 1, 10, 100, 1000, 10000, 100000]))
    axA.grid(axis="y", color=COLOR_GRID, lw=0.7, zorder=0)
    for spine in ["top", "right"]:
        axA.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        axA.spines[spine].set_color(COLOR_AXIS)
    axA.tick_params(colors=COLOR_TEXT_SECONDARY)
    axA.set_title("A", loc="left", fontsize=12, fontweight="bold", color=COLOR_TEXT_PRIMARY)

    n_null_total = sum(tissue_stats[t]["n_null"] for t in TISSUES)
    n_real_str = ", ".join(f"{t}={tissue_stats[t]['n_real']}" for t in TISSUES)
    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=COLOR_REAL, alpha=0.6,
                   markersize=7, label=f"Real factors (n per tissue: {n_real_str})"),
        matplotlib.patches.Patch(facecolor=COLOR_NULL_FILL, edgecolor=COLOR_NULL, alpha=0.55,
                                  label=f"Null regulons (n={200} per tissue, {n_null_total} total)"),
        plt.Line2D([0], [0], color=COLOR_NULL, lw=1.6, label="Null median"),
        plt.Line2D([0], [0], color=COLOR_NULL, lw=1.2, ls="--", label="Null 95th percentile"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=COLOR_HIGHLIGHT,
                   markersize=7, label="Factor above null 99th percentile"),
    ]
    axA.legend(handles=legend_handles, loc="upper left", frameon=False, fontsize=7.5,
               labelcolor=COLOR_TEXT_SECONDARY)

    # ================= Panel B: correlation threshold at 1% FDR =================
    axB.set_facecolor("#fcfcfb")
    violin_data_b = [null1[(null1["tissue"] == t)]["r_threshold"].dropna().values for t in TISSUES]
    vpb = axB.violinplot([v if len(v) else np.array([np.nan]) for v in violin_data_b],
                          positions=x_positions, widths=0.6, showmedians=False, showextrema=False)
    for body in vpb["bodies"]:
        body.set_facecolor(COLOR_NULL_FILL)
        body.set_edgecolor(COLOR_NULL)
        body.set_alpha(0.55)

    for i, t in enumerate(TISSUES):
        r_t = real1[real1["tissue"] == t]
        rr = r_t["r_threshold"].dropna().values
        if len(rr):
            jitter = rng.uniform(-0.18, 0.18, size=len(rr))
            axB.scatter(i + jitter, rr, s=16, color=COLOR_REAL, alpha=0.45, edgecolors="none", zorder=2)
        for factor, tissue in NAMED_FACTORS:
            if tissue != t:
                continue
            row = r_t[r_t["factor"] == factor]
            if len(row) and pd.notna(row["r_threshold"].iloc[0]):
                axB.scatter([i], [row["r_threshold"].iloc[0]], s=26, color=COLOR_HIGHLIGHT,
                            zorder=4, edgecolors="none")
                axB.annotate(factor, xy=(i, row["r_threshold"].iloc[0]),
                             xytext=(i + 0.30, row["r_threshold"].iloc[0]),
                             fontsize=7.5, color=COLOR_HIGHLIGHT, va="center", ha="left",
                             fontweight="bold")

    axB.set_xticks(x_positions)
    axB.set_xticklabels(TISSUES, color=COLOR_TEXT_PRIMARY, fontsize=10)
    axB.set_ylabel("|r| threshold chosen at 1% FDR", color=COLOR_TEXT_PRIMARY, fontsize=10)
    axB.grid(axis="y", color=COLOR_GRID, lw=0.7, zorder=0)
    for spine in ["top", "right"]:
        axB.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        axB.spines[spine].set_color(COLOR_AXIS)
    axB.tick_params(colors=COLOR_TEXT_SECONDARY)
    axB.set_title("B", loc="left", fontsize=12, fontweight="bold", color=COLOR_TEXT_PRIMARY)
    legend_handles_b = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=COLOR_REAL, alpha=0.6,
                   markersize=7, label="Real factors"),
        matplotlib.patches.Patch(facecolor=COLOR_NULL_FILL, edgecolor=COLOR_NULL, alpha=0.55,
                                  label="Null regulons"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=COLOR_HIGHLIGHT,
                   markersize=7, label="TIAL1/ILF2/SRRM4/NOVA1"),
    ]
    axB.legend(handles=legend_handles_b, loc="upper left", frameon=False, fontsize=7.5,
               labelcolor=COLOR_TEXT_SECONDARY)

    fig.tight_layout(h_pad=3.0)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT_TB}/null_regulon_control_figure.{ext}", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"wrote {OUT_TB}/null_regulon_control_figure.pdf and .png", flush=True)


if __name__ == "__main__":
    main()
