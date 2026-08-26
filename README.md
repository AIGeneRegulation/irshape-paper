# irshape-paper

Analysis code that produces every figure panel and table in the manuscript
*"IRshape: a corrected, coverage-shape-aware intron retention engine"* and
its supplement. This is the analysis pipeline, not the measurement engine —
the engine itself (`irshape`, the pip-installable CLI/package these scripts
call) lives in a separate repository:
`https://github.com/<ORG>/irshape` (Zenodo-archived container + reference
bundle: DOI `10.5281/zenodo.PLACEHOLDER`).

**This is the single most important file in this repository.** Everything
below maps a manuscript figure/table to the exact script(s) that produced it
and the inputs those scripts need.

## Setup

Five conda environments are used across the pipeline, pinned exactly as
installed for this project (`envs/*.yml`):

| env file | used for |
|---|---|
| `envs/ir-longread.yml` | STAR/samtools/pysam/pyBigWig — junction/coverage parsing, engine runs |
| `envs/recount-env.yml` | megadepth 1.2.0 — BAM/bigWig coverage streaming |
| `envs/splicing-env.yml` | pandas/numpy/scikit-learn/scanpy — statistics, modeling, report assembly |
| `envs/viper-env.yml` | R + Bioconductor VIPER 1.44.0 — regulon activity inference |
| `envs/irfinders-env.yml` | IRFinder-S — external benchmark comparison tool only |

```
conda env create -f envs/ir-longread.yml
conda env create -f envs/splicing-env.yml
conda env create -f envs/viper-env.yml
conda env create -f envs/recount-env.yml
conda env create -f envs/irfinders-env.yml
```

Every script reads its project root(s) from environment variables instead of
a hardcoded path — set these before running anything:

| variable | points at | used by |
|---|---|---|
| `IR_NMD_FATE_ROOT` | this project's `data/`/`results/` tree (default `.`) | almost every script |
| `IR_LONGREAD_ROOT` | a directory holding `data/annotations/` (GENCODE v44 GTF + GRCh38 FASTA), `data/raw/sgnex/` (SG-NEx long-read BAMs), `data/encode_eclip/K562/`, `data/go/` | shape/rescue/engine scripts, eCLIP + GO enrichment |
| `SPLICING_EMBEDDINGS_ROOT` | a directory holding `data/raw/gtex/` (GTEx v8 gene-TPM matrix + sample attributes) and `data/processed/psi/` | GTEx TPM and null-regulon scripts |
| `MEGADEPTH_BIN` | path to the `megadepth` binary (default: `megadepth` on `$PATH`) | coverage-streaming scripts |
| `CONDA_ROOT` / `CONDA_SH` | your conda install, for scripts that `source .../etc/profile.d/conda.sh` internally | a few `.sh` launchers |

irshape itself needs no network access at run time; several scripts here do
a one-shot, bounded fetch of public data first (SG-NEx BAMs, recount3
bigWigs/junctions) — see the per-script docstrings for exactly what each
fetch step pulls and from where.

## Figure-to-script map

Each row: figure/table → the script(s) that produced its **input data**
(read `results/make_figures.py` in this repo for the plotting code itself,
which reads the local `.tsv`/`.md` files these scripts write) → what those
scripts need and where it comes from.

**P** = public source (no redistribution needed, refetch it yourself).
**Z** = local intermediate result, deposited on Zenodo (`zenodo_results/`,
see manifest there) so a figure can be regenerated without rerunning the
whole pipeline. **R** = reference data (GENCODE/genome/mappability/PolyASite),
deposited alongside the container (`zenodo_container/`).

**A note on figure numbers below:** the "Figure 2/3/4/6/7" headers in this
map were written against the pipeline's own script order, before the
submitted manuscript's final figure numbering was fixed. They have **not**
all been checked against the submitted figure set yet. The one exception is
**Figure 3D** (below, under "Trans-regulatory biology"), which has been
confirmed against the current manuscript. Treat every other header here as
provisional until similarly confirmed.

### Figure 2 — shape metrics validated against long-read ground truth

| panel | script chain | inputs |
|---|---|---|
| 2B (metric distributions), 2D (uniformity ROC), 2E (cliff ROC) | `48_engine_reference_build.py` → `49_engine_junctions_flatparse.py` → `50_engine_block1_run.py` → `52_engine_gc_mappability_reference.py` → `53_engine_junctions_flatparse_longtier.py` → `54_engine_block2_shape_run.py`; labels: `33_shape_longread_labels.py` → `38_shape_longread_labels_multiline.py` → `39_shape_pool_labels.py` | SG-NEx long-read BAMs (P), A549/HEYA8/HCT116 recount3 bigWigs+junctions (P), GENCODE v44 GTF + GRCh38 FASTA (P) → `engine_block2_longtier.tsv` (Z), `shape_longread_labels_pooled.tsv` (Z) |
| 2F (AUC stability sweep) | `40_shape_shortread_sweep.py` (reads the same engine/label tables above) | `shape_auc_pooled_sweep.tsv` (Z) |

### Figure 3 — masking correction, calibration limits

| panel | script chain | inputs |
|---|---|---|
| 3B (mask decomposition) | `45_mask_decomposition.py` | GENCODE v44 GTF (P) → `mask_decomposition.tsv` (Z) |
| 3D (IPA rate by length) | `41_rescue_length_ipa.py` (via `42_rescue_subreadlen.py`/`43_rescue_twopoint.py`) | `rescue_length_ipa.tsv` (Z) |
| 3A (IPA precision sweep) | `57_ipa_calibration.py` | `ipa_calibration.md` (Z) |

### Figure 4 + Table 1 — benchmark vs. IRFinder-S

| panel | script chain | inputs |
|---|---|---|
| 4C (rho parity), 4D (precision/recall), Table 1 | `105_irfinders_build_ref.sh` → `106_irfinders_run.sh` → `107_irfinders_pool.py` → `114_score_benchmark.py` → `115_write_benchmark_report.py` | SG-NEx BAMs (P), IRFinder-S (external tool, `irfinders-env`) → `benchmark_irfinders_scores.tsv` (Z) |
| 4B (concordance scatter) | `108_bam_coverage_megadepth.sh` → `109_bam_junction_counts.py` → `110_pool_bam_junctions.py` → `111_irshape_run_bamcov.sh` / `112_a549_recount3_junctions.py` → `113_irshape_run_recount3_A549.sh` | `irshape_bamcov_<line>.tsv`, `irfinders_pooled_<line>.tsv` (Z) — **note:** this panel was not produced in the last `make_figures.py` run (label-column auto-detection didn't match); check `shape_longread_labels_pooled.tsv`'s class-label column name before rerunning |

### Figure 6 — cross-tissue prediction (VIPER activity improves held-out R²)

| panel | script chain | inputs |
|---|---|---|
| 6B (per-tissue Δ R²), 6C (per-observation Δ R² distribution), 6E (top factors) | `75_stage1_select_samples.py` → `76_stage1_fetch_bigwigs.sh` → `77_stage1_fetch_junctions.sh` → `78_stage1_junctions_parse.py` → `79_stage1_activity_prep.py` → `80_stage1_viper_activity.R` → `81_stage1_covariates.py` → `83_stage1_assemble_master.py` → `84_stage1_model.py` | GTEx v8 recount3 bigWigs+junctions (P), `72_vastdb_crosswalk_v2.py`-built event crosswalk → `stage1/part3_loto_predictive_test.md`, `stage1/top_factors.tsv`, `stage1/per_intron_delta_r2.tsv` (Z) |

### Figure 7 — within-tissue attenuation

| panel | script chain | inputs |
|---|---|---|
| 7B (before/after attenuation) | before: `85_factor_ir_select_samples.py` → … → `94_factor_ir_report.py`; after: `95_subregion_select_samples.py` → … → `103_subregion_report.py` (+ `110`-`112` for the 3-tissue/5-tissue combine) | GTEx v8 recount3 (P) → `factor_ir/factor_tissue_association.tsv`, `subregion_rerun/factor_group_association.tsv` (Z) — **note:** this panel did not render in the last `make_figures.py` run; the `group`/`tissue` column-name auto-detection in `fig7()` needs a check against the current `factor_group_association.tsv` header before rerunning |

### Trans-regulatory biology (regulon resource + validation) — `results/trans_biology/summary.md`

| analysis | script chain | inputs |
|---|---|---|
| 1. Factor→IR regulon resource | `129_trans_biology_corr.py` → `131_trans_biology_regulons.py` | `factor_intron_r_<TISSUE>.parquet` (Z, large: 100MB-450MB/tissue) → `regulon_table.tsv` (Z) |
| 2a. K562 knockdown validation | `132_trans_biology_kd_eclip_validation.py` | K562 KD RNA-seq (ENCODE, P) → `validation_kd.tsv` (Z) |
| 2b. eCLIP validation | `132_trans_biology_kd_eclip_validation.py` | K562/HepG2 eCLIP peaks (ENCODE, P) → `validation_eclip.tsv` (Z) |
| 3. GO-BP functional coherence | `130_trans_biology_gtex_tpm.py` → `133_trans_biology_go_enrichment.py` (+ `134_export_go_enrichment_inputs.py`) | GTEx v8 TPM (P), GO-BP mapping (P) → `go_enrichment_fixed.tsv` (Z, 94MB) |
| 4. Tissue relevance | `134_trans_biology_tissue_relevance.py` | GTEx v8 tissue-enriched gene sets (P) → `tissue_relevance_matrix.tsv` (Z) |
| final report assembly | `135_trans_biology_report.py` | all of the above → `results/trans_biology/summary.md` |

### Figure 3D — cross-tissue factor retrieval

**Confirmed against the submitted manuscript's current figure numbering**
(the headers above and below this one still reflect the pre-renumbering
pipeline structure — see the note at the top of this section).

| panel | script | inputs |
|---|---|---|
| 3D (cross-tissue factor retrieval) | `161_trans_biology_factor_retrieval.py` | `trans_biology/tissue_replication_2stage.tsv` (**not currently deposited anywhere — see below**) → `results/figures/fig_retrieval.{pdf,png}` |

**This is a different statistic from the Supplement's "Split-half
reproducibility ceiling" / "cross-tissue overlap" entries below**
(`143`-`145`, `target_overlap_lib.py`, `crosstissue_recompute.tsv`): those
compute, for one factor F, the overlap between F's OWN target set in tissue
A and F's OWN target set in tissue B (a same-factor pairwise comparison).
`161` computes retrieval: for each (tissue T, tissue Tp, factor F), F's
target set defined in T is scored for overlap-excess ("fold") against
**every** factor's target set in Tp, F's own match is ranked against all
other factors' matches, and the reported statistic is where the true F
lands in that ranking (rank 1 = best match among all candidates). Verified
by reading `161`'s logic line-by-line: `rank=(oth>me).sum()+(oth==me).sum()/2+1`
is a standard rank-with-ties-averaged statistic over `oth` (every
*other* factor's fold score in the same T→Tp comparison), not a two-set
overlap fraction — this is genuinely cross-factor ranking, not the 143-145
statistic under a new name.

Numbers the script reproduces, and how they check out against the
manuscript's cited values: `NMED = r.n.median()` is the median number of
candidate factors considered per comparison (~67, matching "median rank 12
of 67"); the chance curve is `k/NMED*100`, so chance-at-k=1 = 1/67 ≈ 1.5%
and chance-at-k=5 = 5/67 ≈ 7.5% — both match the manuscript's stated
expected rates exactly, and the corresponding *observed* top-1/top-5 rates
the script prints (`100*(r['rank']<=k).mean()`) are the quantities the
manuscript reports as 6.6%/26.2%. `len(r)` (832 comparisons) and
`r.F.nunique()` (109 factors) are printed directly and match. **Two of the
manuscript's cited numbers are not computed anywhere in this script:** the
"upper half in 77.3%" figure would need `(r['rank'] <= r['n']/2).mean()`,
which the script never computes; and "P = 7e-59" implies a significance
test (e.g. Wilcoxon/binomial on `rank` vs. chance) that this script does
not run at all — no `scipy` import, no p-value logic anywhere in it. Either
that test lives in a step upstream of this script (not included in what was
copied over) or it still needs to be written.

**Input file `tissue_replication_2stage.tsv` does not exist anywhere on
this cluster** (searched the full `ir-nmd-fate`, `ir-longread-project`, and
this paper repo — no match, and no script anywhere produces it under this
or any similar name). It is not in `zenodo_results/` and its size is
unknown until it's retrieved from wherever it was generated (the original
script's own path, `/Users/william/Documents/CNRS/Projects/IR_Meta/`,
suggests it was built outside this cluster entirely). **This panel is not
reproducible from this repository or its Zenodo deposits until that file
(and, per the point above, whatever computed the P-value) is added.**

### Supplement — robustness/control analyses

| result | script chain | inputs |
|---|---|---|
| Permutation/FDR target calling | `136_factor_subset_permtest.py`, `141_targets_permutation.py` → `142_combine_permutation.py` | `targets_permutation.tsv` (Z, **997MB — largest single table**), `permutation_null_quantiles.tsv` (Z) |
| Split-half reproducibility ceiling | `143_splithalf_reproducibility.py` → `144_crosstissue_recompute.py` → `145_splithalf_report.py` | `splithalf_reproducibility.tsv` (Z) — **same-factor overlap only; not the Figure 3D retrieval statistic** (see `161_trans_biology_factor_retrieval.py` above) |
| Null-regulon control | `146_null_regulon_build.py` → `147_null_regulon_viper_activity.R` → `148_null_regulon_targets_permutation.py` → `149_null_regulon_control_report.py` | `null_regulon_control.tsv`, `null_regulon_control_figure.png`/`.pdf` (Z) |
| Covariate ladder (L0-L3) | `150_covariate_fetch.py` → `151_composition_and_expr_pcs.py` → `152_step1_covariate_corr.py` → `153_residualize_and_rerun.py` → `156_covariate_ladder.py` → `157_covariate_ladder_report.py` | GTEx v8 phenotype covariates (P) → `covariate_ladder.tsv`, `covariate_ladder_figure.png`/`.pdf` (Z) |
| KD replicate check | `158_kd_replicate_junctions_flatparse.py` → (engine run) → `160_kd_replicate_deltas.py` | K562 KD replicates (ENCODE, P) → `kd_replicate_deltas.tsv` (Z) |

### Methods provenance — proxy fidelity (Phase 1a) and engine block-by-block validation

| result | script chain | inputs |
|---|---|---|
| Short-read vs long-read IR proxy fidelity (ρ≈0.44, cited throughout Methods) | `01_snaptron_ir_poc.py` → `02_partA_fraction_label.py` → `03_longread_pir.py` → `04_shortread_irratio.py` → `05_correlate.py` (`06`/`07` = coverage pooling/diagnostics) | SG-NEx long-read BAMs + recount3-SRA fractionation data (P) |
| Fate integration (K562 NMD labels) | `24_fraction_junctions_parse.py` → `25_nmd_k562_junctions_parse.py` → `26_nmd_k562_compute.py` → `27_nmd_k562_label.py` → `28_fate_integrate_v3.py` | K562 UPF1/UPF2 knockdown RNA-seq (ENCODE, P) |
| Engine Block 1 (classic masking) | `48_engine_reference_build.py` → `49_engine_junctions_flatparse.py` → `50_engine_block1_run.py` → `51_engine_block1_validate.py` | → `engine_block1_baseline_A549.tsv` (Z) |
| Engine Block 2/2b/2c (shape, corrected mask) | `52`-`61` (see `SCHEMA.md` in the tool repo for the exact block semantics) | → `engine_block2*.tsv` (Z, ~96MB each) |
| Engine Block 3 (two-point, awkward_mid tier) | `62_engine_gc_mappability_reference_awkwardmid.py` → `63_engine_junctions_flatparse_awkwardmid.py` → `64_engine_block3_twopoint_run.py` → `65_engine_block3_validate.py` | → `engine_block3_twopoint.tsv` (Z, 43MB) |
| Perturbation-specificity probe (stage0, K562 KDs) | `66_stage0_junctions_flatparse.py` → `67_stage0_delta_ir.py` | K562 SRSF1/PCBP1/TIA1/U2AF2/UPF1 knockdown RNA-seq (ENCODE, P) → `stage0_perturbation_probe.md` |
| VASTDB event crosswalk (v2, used everywhere downstream) | `72_vastdb_crosswalk_v2.py` → `73_viper_smoke_prep_v2.py` → `74_viper_smoke_test_v2.R` | VastDB event annotation (P) |

`irlib.py` and `target_overlap_lib.py` are shared library modules imported
by most scripts above (sample/rail definitions, cross-tissue overlap
statistics) — not runnable standalone.

## What's excluded, and why

Superseded/dead-end variants are **not** included, to avoid ambiguity about
which version produced the manuscript's numbers:

- v1 fate-integration and NMD scripts (`11`-`15`, `17`-`21`) — superseded by
  the K562-specific v3 chain (`24`-`28`) actually used downstream.
- v1 VASTDB crosswalk (`69`-`71`) — superseded by v2 (`72`-`74`); see
  `results/crosswalk_v2.md` for the v1→v2 comparison that justified the switch.
- `23_portability_v2.py` — a diagnostic not reflected in any manuscript figure.
- `154_null_bimodality_diagnostic.py`, `155_covariate_adjustment_report.py` —
  an earlier (non-ladder) covariate-adjustment pass superseded by the
  covariate ladder (`156`/`157`); `153_residualize_and_rerun.py` is kept
  because the ladder's L3 level is explicitly the same procedure.
- `29`-`32` (PTC/P-site metaprofile scripts) — not referenced by
  `make_figures.py` or the verified sections of `manuscript_methods_extract.md`;
  add back if a PTC/NMD-specific figure exists that isn't reflected here.

## Data provenance summary

**Public, refetch yourself (no redistribution):** SG-NEx Nanopore direct-RNA
and Illumina short-read BAMs (A549/HEYA8/HCT116); recount3/snaptron bigWigs
and junction flat-files (GTEx v8, open-access summary level only — no
dbGaP-controlled data used anywhere in this pipeline); GENCODE v44 GTF +
GRCh38 primary assembly FASTA; UCSC/Hoffman-lab Umap k100 mappability track;
PolyASite 2.0 atlas; ENCODE K562 knockdown RNA-seq and eCLIP peak sets;
GTEx v8 open-access phenotype/covariate fields (RIN, ischemic time, age,
sex); GO Biological Process annotation; VastDB event annotation.

**Local intermediates, deposited on Zenodo** (`zenodo_results/`, see its
`manifest.tsv`): every `engine_block*.tsv`, `shape_longread_labels_*.tsv`,
`mask_*.tsv`, `rescue_*.tsv`, `benchmark_irfinders_*.tsv`, `stage1/*`,
`factor_ir/*`, `subregion_rerun/*`, `trans_biology/*` result table. Several
are large (`targets_permutation.tsv` 997MB, `factor_intron_r_TESTIS.parquet`
445MB, `go_enrichment_fixed.tsv` 94MB, `attribution_correlations.tsv`
490MB) — none of these are in this GitHub repository; get them from Zenodo
(DOI `10.5281/zenodo.PLACEHOLDER`) to regenerate figures without rerunning
the pipeline.

**Not yet available anywhere:** `trans_biology/tissue_replication_2stage.tsv`,
the sole input to Figure 3D's `161_trans_biology_factor_retrieval.py` —
absent from this repository, from `zenodo_results/`, and from every other
location searched on this project's cluster. This is currently the one
figure in the manuscript that cannot be regenerated from what's deposited;
see the Figure 3D entry above for detail.

**Reference bundle, deposited alongside the engine's container image**
(`zenodo_container/`, DOI `10.5281/zenodo.PLACEHOLDER`): the GRCh38/GENCODE
v44 GTF, genome FASTA, mappability, and PolyASite sources plus the exact
`irshape build-reference` recipe to regenerate the mask/GC caches from
them — the caches themselves are not deposited (they're a deterministic,
fast-to-rebuild function of the four public inputs; see that deposit's own
README for the full rationale and rebuild instructions).
