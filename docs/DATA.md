# Data contract

All CSVs are UTF-8 with headers. Use stable de-identified case/slide/tile identifiers.
Do not publish individual clinical records or images without checking their terms.

## Inputs

| File | Required columns | Meaning |
|---|---|---|
| cases.csv | patient_id, oral_cavity, time_days, event, age, stage, grade | one row per source case, curated eligibility (0/1); OS in days from diagnosis; 1 death / 0 censored; age years; clinical stage/grade strings |
| slides.csv | patient_id, slide_id, path, diagnostic, usable | one per slide, local SVS path; confirmed diagnostic and quality flags |
| split.csv (optional) | patient_id, split | exact eligible case IDs, development or test |
| annotations.csv | patient_id, image, type_mask, instance_mask | 256×256 RGB image path; .npy integer type mask (0..classes-1, -100 ignore), instance mask (0 bg, positive instance IDs), latter required only for cell agreement |
| cells.csv | patient_id, slide_id, tile_id, cell_id, category, x_um, y_um, area_um2, eccentricity | one detected nucleus per row; four-category label; absolute slide physical coordinates, area in µm², eccentricity [0,1] |
| rejected_tiles.csv (optional) | tile_id | QC-rejected retained tile IDs |

For the patient cohort, missing survival or nonpositive times are excluded;
missing clinical covariates are allowed for image modeling and excluded only
in complete-case clinical Cox comparison. File paths in preprocessing outputs
are absolute paths; regenerate or update them after moving data. Preserve
case/slide/annotation manifests and their checksums. Do not use the test set to
choose the eligibility, labeling, normalization or model thresholds.

Morphology vocabulary is exact: `neoplastic`, `lymphocyte`, `macrophage`,
`other`. The label map is specific to the source checkpoint. The
example map is not an assertion about any existing checkpoint. `skip` is an
explicit non-nuclear/background mapping, not a fifth category.

## Derived artifacts

- `work/cohort/patients.csv`: eligible case rows and split; `cohort_counts.json`
  and `split.csv` audit selection.
- `work/preprocess/tiles.csv`: patient, slide, split, image path, tile ID,
  origin in µm, actual resized physical pixel dimensions, size and tissue fraction.
- `normalization.json`: development-fitted LAB reference and per-RGB Z scores.
- `work/graphs/<slide_id>.npz`: node features, directed representation of
  undirected edges, raw weights, tile index, density, interaction channels,
  tile IDs and tissue area.
- `scalers.json`: development-only continuous node/density/interaction scaler.
- `work/features/<slide_id>.npz`: stage 2/3/4 feature maps in exact tile order.
  Cached float16 features are converted to float32 during training.
- `runs/<variant>/model.pt`: actual checkpoint and config; `locked_threshold.json`,
  `history.csv`, `risk_scores.csv`, `attention.csv`.
- `runs/survival/`: metrics, Cox summaries, KM, risk tables, calibration,
  nomogram points and survival mapping. Results are generated from inputs;
  paper-reported numbers are not seeded into the pipeline.

## Notes for GDC retrieval

The optional metadata command uses the GDC REST API to collect candidates and
make a DX file manifest. Current GDC release contents can differ from the
manuscript's data snapshot. The helper leaves `oral_cavity` and `usable`
unresolved. A raw primary site of "head and neck" is not sufficient to identify
oral-cavity OSCC. Review codes/diagnoses for oral-tongue versus tongue base,
floor of mouth, gingiva, buccal mucosa and other oral cavity sites; exclude
non-oral sites according to a documented rule. Do not force counts to agree.

The helper tentatively extracts unique age/stage/grade and survival from
demographic status/diagnoses. These require audit against the historical
clinical definition and source records. Confirm the data vintage and that
survival starts at initial pathological diagnosis. Manual DX/staining QC is
not replaceable from paper text alone.
