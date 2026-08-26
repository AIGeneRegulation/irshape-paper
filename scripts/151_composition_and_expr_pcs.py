#!/usr/bin/env python3
"""Covariate adjustment -- PART 2: cell-type composition proxy + expression
PCs, per tissue. SLURM CPU, LOCAL FILES ONLY, NO NETWORK. No argv (streams
the GTEx v8 gene TPM matrix ONCE for the union of all 500 donors instead of
once per tissue).

COMPOSITION METHOD -- stated plainly, not oversold: no xCell, CIBERSORTx, or
any other calibrated bulk-deconvolution tool is installed anywhere on this
cluster (checked: not in any conda env, no R installation exposes GSVA/
GSEABase/xCell/immunedeconv/MuSiC; conda-installing the Bioconductor xCell
dependency chain was judged too slow/uncertain for this session given the
mandate against sitting in an open session waiting on installs). What is
computed instead is a standard, transparent marker-gene composite z-score
per canonical cell type (log2(TPM+1) of each marker gene, z-scored across
this tissue's 100 donors, averaged within the panel) -- a relative
composition PROXY suitable as a regression covariate, NOT a calibrated cell
fraction. Marker panels are small, canonical, commonly-cited sets per
tissue (see MARKERS below). This is reported as a substitution, honestly,
in the summary -- see task step 2.

  BLOOD:  T cell, B cell, NK, Monocyte, Neutrophil, Erythroid, Platelet
  CORTEX: Neuron, Astrocyte, Oligodendrocyte, Microglia, Endothelial, OPC
  MUSCLE: Myofiber, Satellite, Immune infiltration, Adipocyte, Endothelial
  LIVER:  Hepatocyte, Kupffer, Stellate, Endothelial (LSEC), Cholangiocyte
  TESTIS: NOT ESTIMATED -- no spermatogenic-stage-aware reference is
          available locally (would need a testis single-cell atlas with
          stage-resolved markers, e.g. spermatogonia -> spermatocyte ->
          round/elongating spermatid, which is not present in this
          project's local data). Reported as not done, per task
          instruction, rather than substituting an inappropriate
          (non-stage-aware) generic reference.

EXPRESSION PCs: log2(TPM+1) restricted to this tissue's 100 donors, genes
with mean TPM > 0.1, top 2000 by variance, StandardScaler + PCA, first 5
PCs retained (5 chosen, within the task's requested 5-10 range, to keep the
covariate:donor ratio conservative at n=100 donors once composition scores
and the base covariates are also included in step 3's regression).

Writes: results/trans_biology/composition_pcs_<TISSUE>.tsv
  (sample_id, comp_<celltype>... [absent for TESTIS], pc1..pc5)
results/trans_biology/composition_marker_coverage.tsv
  (tissue, celltype, n_markers_expected, n_markers_found, markers_found)
"""
import os

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
SUBREGION = f"{ROOT}/results/subregion_rerun"
OUT = f"{ROOT}/results/trans_biology"
GTEX_RAW = os.environ.get("SPLICING_EMBEDDINGS_ROOT", ".") + "/data/raw/gtex"
TPM_GCT = f"{GTEX_RAW}/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_tpm.gct.gz"

TISSUES = ["CORTEX", "BLOOD", "MUSCLE", "TESTIS", "LIVER"]
N_TOP_VAR_GENES = 2000
N_PCS = 5

MARKERS = {
    "BLOOD": {
        "Tcell": ["CD3D", "CD3E", "CD3G", "CD2"],
        "Bcell": ["CD19", "MS4A1", "CD79A", "CD79B"],
        "NK": ["NCAM1", "NKG7", "KLRD1", "GNLY"],
        "Monocyte": ["CD14", "LYZ", "FCN1", "CSF1R"],
        "Neutrophil": ["FCGR3B", "CSF3R", "FPR1", "S100A8"],
        "Erythroid": ["HBB", "HBA1", "HBA2", "ALAS2"],
        "Platelet": ["PPBP", "PF4", "ITGA2B"],
    },
    "CORTEX": {
        "Neuron": ["RBFOX3", "SYT1", "SNAP25", "MAP2"],
        "Astrocyte": ["GFAP", "AQP4", "SLC1A3", "ALDH1L1"],
        "Oligodendrocyte": ["MBP", "PLP1", "MOG", "MOBP"],
        "Microglia": ["AIF1", "CSF1R", "P2RY12", "CX3CR1"],
        "Endothelial": ["PECAM1", "CLDN5", "VWF", "FLT1"],
        "OPC": ["PDGFRA", "CSPG4", "OLIG1", "OLIG2"],
    },
    "MUSCLE": {
        "Myofiber": ["MYH1", "ACTN2", "TTN", "DES"],
        "Satellite": ["PAX7", "MYF5", "CD34"],
        "ImmuneInfilt": ["PTPRC", "CD68", "CD3D"],
        "Adipocyte": ["ADIPOQ", "FABP4", "PLIN1"],
        "Endothelial": ["PECAM1", "VWF", "CLDN5"],
    },
    "LIVER": {
        "Hepatocyte": ["ALB", "APOA1", "TTR", "HNF4A"],
        "Kupffer": ["CD68", "MARCO", "CLEC4F", "CSF1R"],
        "Stellate": ["PDGFRB", "DES", "ACTA2", "COL1A1"],
        "Endothelial_LSEC": ["PECAM1", "STAB2", "CLEC4G"],
        "Cholangiocyte": ["KRT19", "KRT7", "SOX9"],
    },
}


def main():
    tissue_samples = {}
    for tissue in TISSUES:
        cov = pd.read_csv(f"{OUT}/covariates_extended_{tissue}.tsv", sep="\t")
        tissue_samples[tissue] = cov["sample_id"].tolist()
    all_samples = sorted({s for v in tissue_samples.values() for s in v})
    print(f"streaming TPM matrix for union of {len(all_samples)} donors across {len(TISSUES)} tissues",
          flush=True)

    import gzip
    with gzip.open(TPM_GCT, "rt") as fh:
        fh.readline()
        fh.readline()
        header = fh.readline().rstrip("\n").split("\t")
        col_idx = {c: i for i, c in enumerate(header)}
        missing = [s for s in all_samples if s not in col_idx]
        assert not missing, f"{len(missing)} samples not found in TPM matrix header, e.g. {missing[:5]}"
        want_idx = [col_idx[s] for s in all_samples]

        symbols = []
        rows = []
        n_lines = 0
        for line in fh:
            f = line.rstrip("\n").split("\t")
            symbols.append(f[1])
            rows.append([float(f[i]) for i in want_idx])
            n_lines += 1
            if n_lines % 10000 == 0:
                print(f"  ... {n_lines} genes parsed", flush=True)
    print(f"parsed {n_lines} genes x {len(all_samples)} donors", flush=True)

    tpm = pd.DataFrame(rows, index=symbols, columns=all_samples)
    tpm = tpm.groupby(level=0).mean()  # collapse duplicate gene symbols
    print(f"TPM matrix after symbol dedup: {tpm.shape}", flush=True)

    coverage_rows = []
    for tissue in TISSUES:
        samples = tissue_samples[tissue]
        sub = tpm[samples]
        log_tpm = np.log2(sub + 1)

        out_cols = {}
        if tissue in MARKERS:
            for celltype, genes in MARKERS[tissue].items():
                found = [g for g in genes if g in log_tpm.index]
                coverage_rows.append({
                    "tissue": tissue, "celltype": celltype,
                    "n_markers_expected": len(genes), "n_markers_found": len(found),
                    "markers_found": ",".join(found),
                })
                if not found:
                    print(f"[{tissue}] WARNING: 0/{len(genes)} markers found for {celltype}, skipping",
                          flush=True)
                    continue
                z = log_tpm.loc[found].sub(log_tpm.loc[found].mean(axis=1), axis=0)
                z = z.div(log_tpm.loc[found].std(axis=1), axis=0)
                out_cols[f"comp_{celltype}"] = z.mean(axis=0)
            print(f"[{tissue}] composition scores computed: {list(out_cols.keys())}", flush=True)
        else:
            print(f"[{tissue}] composition NOT ESTIMATED (no local stage-aware reference)", flush=True)

        # expression PCs
        gene_mean = sub.mean(axis=1)
        expressed = log_tpm.loc[gene_mean[gene_mean > 0.1].index]
        top_var_genes = expressed.var(axis=1).sort_values(ascending=False).head(N_TOP_VAR_GENES).index
        X = expressed.loc[top_var_genes].T.values  # donors x genes
        Xz = StandardScaler().fit_transform(X)
        pca = PCA(n_components=N_PCS, random_state=0)
        pcs = pca.fit_transform(Xz)
        print(f"[{tissue}] expression PCA on {len(top_var_genes)} top-variance genes: "
              f"explained_variance_ratio={np.round(pca.explained_variance_ratio_, 3).tolist()}", flush=True)

        out = pd.DataFrame(out_cols, index=samples) if out_cols else pd.DataFrame(index=samples)
        for k in range(N_PCS):
            out[f"pc{k + 1}"] = pcs[:, k]
        out.index.name = "sample_id"
        out = out.reset_index()
        out_path = f"{OUT}/composition_pcs_{tissue}.tsv"
        out.to_csv(out_path, sep="\t", index=False)
        print(f"[{tissue}] wrote {out_path} ({out.shape[1] - 1} covariate columns)", flush=True)

    pd.DataFrame(coverage_rows).to_csv(f"{OUT}/composition_marker_coverage.tsv", sep="\t", index=False)
    print(f"wrote {OUT}/composition_marker_coverage.tsv", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
