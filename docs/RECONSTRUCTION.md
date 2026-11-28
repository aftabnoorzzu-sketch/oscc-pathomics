# Manuscript-to-code traceability and assumptions

Source: *Revised Manuscript Clean (20261128).docx*, Morphology-Based Tumor-Immune
Spatial Pathomics for Prognostic Assessment in Oral Squamous Cell Carcinoma.

| Manuscript section | Implemented component | Status |
|---|---|---|
| 3.1 | patient eligibility, stratified patient-level development/test split | protocol implemented; original IDs/split not provided |
| 3.2–3.3 | OpenSlide SVS pyramid, physical tiling, Otsu, >=60% tissue, color + Z-score normalization | stated operations; tile size, stain method and QC procedure reconstructed |
| 3.3 | HoVer-Net+, classification fine-tuning 50 epochs, Adam 1e-4, cross-entropy, watershed and 30-pixel cutoff | actual upstream architecture adapter; checkpoint and annotations not provided |
| 3.4 | ResNet-50 ImageNet stages 2–4, common projection, learned scale attention, 1024-D pooled result | topology reconstructed; stage selection and attention formula not specified |
| 3.5 | WSI-level graph, 4 morphology categories, area/eccentricity/coordinates, distance <100 µm, inverse weights | stated graph rule; GNN hidden sizes, normalization and 2-layer mean aggregation inferred |
| 3.5 | mean graph readout per tile; density + co-localization; attention MIL across all slides | gated MIL and 4 density + 10 pair channels inferred |
| 3.6 | Cox partial likelihood, development-only fitting and locked median, C-index, KM/log-rank | protocol implemented; Breslow tie handling and training optimizer settings inferred |
| 4.1 | conditional cell-level classification agreement, class AUCs/confusion | evaluates reference nuclei; full instance detection/label assignment protocol not supplied |
| 4.2 | graph signatures + exploratory Cox | formulas inferred and reported per SD; not original HR scale |
| 4.3 | full/tumor-only/global-density baseline comparison | baseline details inferred, evaluated on same test patients |
| 4.4 | age + TNM + grade + risk Cox, calibration, nomogram | treatment of missing covariates/encoding, Cox penalty, grouped calibration approach inferred |
| 4.5 | graph/tile subsampling sensitivity, alternative thresholds | prespecify settings; no independent survival cohort |

## Key implementation decisions

- **Resolution:** tile size 256 pixels and 0.5 µm/pixel; actual recorded slide
  mpp is required. 256 is not recoverable from this paper. No silent fallback.
- **Color:** development-only pooled LAB reference (sample up to 512 tiles);
  per-tile Reinhard-style normalization and development-fitted RGB Z scores.
  Manual QC flags are mandatory; tiles may be explicitly rejected.
- **Nuclei:** use TIAToolbox HoVerNetPlus pinned v2.1.3. The public OED
  initialization has background/other/epithelial classes only. It is not the
  original OSCC classifier and cannot directly provide the paper's morphology
  categories. The type branch can be resized and fine-tuned from annotated
  development slides. Valid-field window stitching uses reflected tile borders.
  No original annotations or checkpoint supplied. H&E cell-type labels,
  particularly CD8/Treg/B-like labels, are not immunophenotypes.
- **CNN fusion:** layer2/3/4 (512/1024/2048 channels); adaptive average pooling
  to a 4×4 common grid, then 1×1 projection to 1024 channels, learned three-scale
  softmax at each location, global average pooling. Online mode updates CNN;
  cached mode freezes backbone and stores stage maps. These are alternatives.
- **Spatial model:** strict 100 µm radius (not 100 pixels); graph built once
  per slide. Inverse distance with epsilon 0.001 µm for coincident centroids.
  Self-loops used only for message passing. Two weighted mean aggregation layers,
  mean pool per tile. Continuous inputs standardized with development data;
  category one-hots unchanged. Densities per mm² of tissue; interaction strengths
  per mm². Empty tiles have zero graph embedding; density remains zero before
  scaling. Connected components are isolated by adjacency.
- **MIL:** gated attention with softmax over all eligible tiles per patient.
  Log-risk linear head; loss is full-development negative Cox partial likelihood
  with Breslow ties. Adam LR 1e-4, 50 epochs, weight decay 1e-4 and seed 42 for
  prognosis are assumed, not paper-recovered. All parameters fixed before test
  prediction. No early stopping on test data. Exact two-pass gradients depend on
  deterministic inference and fixed running BN statistics.
- **Baseline variants:** tumor-only uses CNN tiles with at least one
  neoplastic nucleus; no cell-composition inputs. Density baseline pools only
  tissue-area-weighted four-category density, not image or graph features.
  This definition is a plausible reconstruction, not recovered source.
- **Cohort:** paper says stratified 182/45, not actual case identifiers.
  The reconstructed split uses seed 42, 20% rounded and event stratification.
  It does not guarantee historical membership. Use provided original split if
  available. Match paper counts only through verified selection.
- **Risk and inference:** threshold computed from actual dev risk; tie high.
  No hard-coded 1.24 or manuscript C-index/HR; absolute risk scale is not
  identifiable from Cox partial likelihood without conventions.
- **Clinical Cox:** complete-cases for clinical comparisons only, age scaled
  with dev mean/SD, categorical stage/grade one-hot with dev reference.
  Risk remains in original units. Penalizer 0.01 default (configurable);
  unadjusted risk-group Cox is unpenalized. Patient bootstrap for C-index CIs.
- **Calibration:** development grouped correction by bootstrap refitting the
  combined Cox model, 1000 resamples, conditional on fixed neural risk.
  Predefined quantile bins; nonestimable groups/horizons are missing. The full
  upstream learned model is not bootstrap-refitted. Extrapolating a last KM
  value beyond observed follow-up is avoided. Report valid replicate counts.
- **Nomogram:** coefficient-derived points/ranges; valid categorical choices
  only, baseline survival from development, horizons 3 and 5 years.
- **Robustness:** predetermined radius changes with locked scaler and
  threshold; tile subsampling measures bag-density sensitivity with original
  graph context. Sensitivity to nuclear segmentation may be assessed by
  regenerating the cell table using a prespecified altered minimum size and
  rebuilding graphs, never choosing a setting based on test performance.

## Scientific limitation

Only the paper is available; original code, cohort ledger/split, model weights,
cell annotations, and exact implementation hyperparameters are unavailable.
Therefore this package is not proof of the reported C-index, HR, class AUC or
calibration. Re-run the actual data, audit all assumptions, and update the
manuscript as needed before declaring reproducibility. Do not describe this
reconstruction as the original code used to produce the paper.
