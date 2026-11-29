# OSCC Spatial Pathomics

**Morphology-Based Tumor-Immune Spatial Pathomics for Prognostic Assessment in Oral Squamous Cell Carcinoma**

This repository contains the official research implementation for the manuscript by Muhammad Aftab and Aqsa Shafiq. It provides the full pipeline for H&E image preprocessing, HoVer-Net+ nuclear segmentation, spatial cell-graph construction, multi-instance learning, and survival prediction.

**Note:** Patient identifiers, clinical data, and trained model weights are not redistributed here to comply with data privacy policies..

> Research use only. H&E morphology categories are not confirmed immunophenotypes.
> Do not use this software for patient-care decisions.

## Overview

```mermaid
flowchart LR
  A[TCGA-HNSC diagnostic WSI] --> B[Otsu + 20x tiles + development-fitted normalization]
  B --> C[HoVer-Net+ nuclei and morphology]
  B --> D[ImageNet ResNet-50 stages 2/3/4]
  C --> E[Slide radius graph 100 µm]
  E --> F[Graph readout + densities and colocalization]
  D --> G[Multi-scale fusion + 1024-D patch vector]
  F --> H[Tile representation]
  G --> H
  H --> I[Patient attention MIL]
  I --> J[Cox log-risk]
  J --> K[Locked development median + internal evaluation]
```

The four downstream morphology categories are **neoplastic epithelial**, **lymphocyte**,
**macrophage/histiocyte-like**, and **other**. All slides of one patient belong to
one bag. The graph is constructed in physical slide coordinates; edges span tile
boundaries and have inverse-distance weights. The test cohort never contributes to
training, normalization, threshold selection or clinical model fitting.

## Setup

Python 3.11/3.12 is recommended. A CUDA GPU is recommended for WSI workloads.
For a CPU-only environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

For a CUDA installation, use the appropriate official PyTorch wheel for
torch 2.6 / torchvision 0.21 and then install requirements. On Windows activate
with `.venv\Scripts\activate`. For upstream HoVer-Net+ only:

```bash
python -m pip install -r requirements.txt -r requirements-hovernet.txt
```

The optional adapter is pinned to TIAToolbox 2.1.3. If that dependency cannot be
installed, export four-category nuclei from a verified upstream workflow in the
schema in `templates/cells.csv`; all downstream code works without TIAToolbox.

## Quick start: synthetic smoke test

Run these immediately without study images, study weights or clinical records:

```bash
python -m unittest discover -s tests -v
python -m scripts.smoke --out work/synthetic_smoke
```

This generates clearly artificial records, executes graph construction, randomly
initialized ResNet stage extraction, model training for all three variants,
held-out prediction and survival analyses. Its scores are **not scientific evidence**.
No synthetic cohort, weights or generated performance results are shipped.

## Real data workflow

### 1. Obtain and curate the source cohort

The manuscript's survival source is [TCGA-HNSC via GDC](https://portal.gdc.cancer.gov/).
The Mendeley and Multi-OSCC datasets are morphology/image resources only; they lack
overall survival and must **not** be entered as independent survival cohorts.

Optional metadata helper (requires internet):

```bash
python -m scripts.gdc_metadata --out work/gdc --download-root data/gdc
# Download the candidate DX images, after reviewing the manifest:
gdc-client download -m work/gdc/gdc_dx_manifest.tsv -d data/gdc
```

Review the generated case ledger and slides manually: select oral-cavity primaries
using site and histology; verify survival from diagnosis; inspect all diagnostic
slides for severe artifacts, staining/scanning problems and usability. Resolve
ambiguous diagnoses and demographic records. Create `data/cases.csv` and
`data/slides.csv` using provided templates. See [data schemas](docs/DATA.md).

```bash
python -m oscc.cohort --cases data/cases.csv --slides data/slides.csv --out work/cohort --seed 42
```

For exact historical replication, add `--fixed-split data/original_split.csv`
and `--check-paper-counts`. Without the historical manifest, the seed-42 stratified
80:20 split is a new split. Count checking never fabricates or forces cases to meet
reported numbers. The manuscript describes 528 → 251 → 249 → 227 patients,
with 182 development (81 deaths) and 45 test (20 deaths).

### 2. WSI preprocessing

```bash
python -m oscc.tiling --slides work/cohort/slides.csv --out work/preprocess --config configs/default.json
```

OpenSlide reads SVS pyramid levels using physical mpp metadata; 256×256
non-overlapping tiles at about 0.5 µm/pixel (20×) are retained at >=60% tissue.
Review tile artifacts and supply `--reject-tiles data/rejected_tiles.csv` when
needed; normalization is fitted on retained development tiles only. The tile
size and Reinhard-style LAB color normalization are reconstruction choices.

### 3. HoVer-Net+ nuclear morphology

The upstream OED model provides the architectural implementation and initial
weights, not the study-specific morphology classifier. Original fine-tuned
weights or development annotations are necessary for meaningful four-category
inference. Do **not** map a generic inflammatory label to macrophage or a
lymphocyte subtype without an appropriate trained head.

```bash
python -m scripts.fetch_hovernet --out work/weights
```

Use the exact checkpoint-specific class vocabulary. The following command is an
example for seven output types (background + six reference morphology labels)
and five layer classes, starting from the upstream 3-type OED checkpoint:

```bash
python -m oscc.nuclei finetune --weights work/weights/hovernetplus-oed.pth --source-num-types 3 --num-types 7 --num-layers 5 --annotations data/development_annotations.csv --patients work/cohort/patients.csv --normalization work/preprocess/normalization.json --out work/weights/oscc_finetuned.pth --device cuda
```

Train the type decoder 50 epochs, Adam 1e-4, cross-entropy. The annotations must
contain development patients only and pixel-aligned integer target masks; the
nuclear and layer branches remain frozen. If using already fine-tuned weights,
skip that step. Replace the example label map with the genuine checkpoint map.

```bash
python -m oscc.nuclei segment --weights work/weights/oscc_finetuned.pth --num-types 7 --num-layers 5 --tiles work/preprocess/tiles.csv --normalization work/preprocess/normalization.json --label-map configs/label_map_EXAMPLE.json --out work/cells.csv --device cuda
```

This uses upstream horizontal/vertical and nuclear segmentation + watershed
post-processing, removing nuclei smaller than 30 pixels. The 164-pixel valid
output is stitched over each 256-pixel tile using padded input contexts.
Alternatively, use a verified precomputed `work/cells.csv` that follows the
four-category schema. Evaluate class agreement on held-out reference annotation
masks with `python -m oscc.cell_eval --help`; no immune identity is established
by this morphology agreement.

### 4. Slide graphs

```bash
python -m oscc.graph --tiles work/preprocess/tiles.csv --cells work/cells.csv --out work/graphs
```

Each detected cell has 8 features: four category indicators, nuclear area,
eccentricity and two slide centroid coordinates. Edges are undirected with
strict distance <100 µm and inverse-distance weights. Graph neighbor aggregation
is normalized, and pooling is per tile; include four cell densities and ten
category-pair weighted interaction intensities. Disconnected components do not
exchange graph messages. Graph scalers use development data only.

### 5. Train the prognostic model

The **online** mode updates the ResNet-50 backbone, multi-scale fusion, GNN,
and gated-attention MIL with a full-development Cox objective. It can require
substantial GPU memory and time for thousands of tiles per patient.

```bash
python -m oscc.train --patients work/cohort/patients.csv --tiles work/preprocess/tiles.csv --graphs work/graphs --normalization work/preprocess/normalization.json --variant full --device cuda --out runs/full
```

For more practical training, cache frozen backbone maps (a documented
approximation), retaining trainable multi-scale fusion, GNN and MIL:

```bash
python -m oscc.features --tiles work/preprocess/tiles.csv --normalization work/preprocess/normalization.json --out work/features --device cuda
python -m oscc.train --patients work/cohort/patients.csv --tiles work/preprocess/tiles.csv --graphs work/graphs --features work/features --variant full --device cuda --out runs/full_cached
```

Cox training uses complete development risk sets with Breslow tie handling.
A two-pass gradient procedure avoids retaining every patient's activations at
once. BatchNorm running statistics remain fixed. Training is deliberately
configured before exposing the test cohort. No published metrics or risk
threshold are hard-coded. The threshold is the actual development median.

### 6. Locked internal test and comparison models

After training decisions are finalized, export test predictions using the
checkpoint and locked threshold. Use the **same mode and configuration** as
training; e.g., for the cached run:

```bash
python -m oscc.train --patients work/cohort/patients.csv --tiles work/preprocess/tiles.csv --graphs work/graphs --features work/features --variant full --checkpoint runs/full_cached/model.pt --device cuda --out runs/full_cached --export-test
```

Train independently with `--variant tumor_only` (CNN/MIL with tumor-containing
tiles only) and `--variant density` (global tissue-area-weighted morphological
cell-density baseline). Preserve patient assignments. Lock their models and
export their test predictions similarly to separate run folders.

```bash
python -m oscc.compare --full runs/full_cached/risk_scores.csv --tumor-only runs/tumor_only/risk_scores.csv --density runs/density/risk_scores.csv --out runs/comparison
```

### 7. Survival statistics

```bash
python -m oscc.survival --patients work/cohort/patients.csv --risk runs/full_cached/risk_scores.csv --threshold runs/full_cached/locked_threshold.json --out runs/survival --bootstrap 1000
```

Produces C-index with patient bootstrap CIs, development and test Kaplan–Meier
plots, numbers at risk, unadjusted group HR/log-rank, clinical-only, pathomics
and integrated development-fitted Cox models, adjusted HRs, and grouped 3/5-year
calibration. The combined-model calibration bootstrap refits the Cox model
conditional on the learned pathomics risks (not the entire neural pipeline).
Clinical comparisons use a matched complete-case subset and report n/events.
Unsupported calibration groups/horizons remain missing. The nomogram points and
survival mapping are generated from fitted coefficients. Use categorical
dummy values from one valid stage and grade, not arbitrary combinations.

Additional analyses:

```bash
python -m oscc.spatial --patients work/cohort/patients.csv --tiles work/preprocess/tiles.csv --graphs work/graphs --out runs/spatial
python -m oscc.interpret --help
python -m oscc.robustness --help
```

- Spatial associations: development-only weighted interactions, nearest tumor–
  lymphocyte distance, sampled clustering and shortest-path signatures, univariable
  Cox/Bonferroni.
- Grad-CAM: requires an online trained model, targets patient risk for a requested
  tile; attention CSV covers all tiles.
- Robustness: lock the model and use deterministic subsampling or recompute graph
  edges with a prespecified altered radius/morphology threshold. Use the original
  development scalers via `oscc.graph --scalers work/graphs/scalers.json` and
  the original threshold. Do not tune using test sensitivities.

## Repository layout

```text
OSCC-Spatial-Pathomics/
  oscc/                  # cohort, WSI, HoVer-Net+, graph, model, survival modules
  scripts/               # public metadata, pretrained initializer, smoke
  configs/               # defaults and clearly labeled example class mappings
  templates/             # blank input CSV headers
  tests/                 # CPU unit tests
  notebooks/             # Colab entry point
  docs/                  # data contract, assumptions, verification status
  .github/workflows/     # CI
  requirements.txt
  requirements-hovernet.txt
  README.md
  CITATION.cff
  LICENSE.md
```

Read [reconstruction decisions](docs/RECONSTRUCTION.md), [data contract](docs/DATA.md)
and [verification status](docs/VERIFICATION.md) before interpreting outputs.

## Upstream references

- Shephard et al., *Simultaneous Nuclear Instance and Layer Segmentation in Oral
  Epithelial Dysplasia* (ICCVW 2021): [paper](https://openaccess.thecvf.com/content/ICCV2021W/CDPath/papers/Shephard_Simultaneous_Nuclear_Instance_and_Layer_Segmentation_in_Oral_Epithelial_Dysplasia_ICCVW_2021_paper.pdf).
- TIA Toolbox HoVerNetPlus architecture:
  [official documentation](https://tia-toolbox.readthedocs.io/en/latest/_autosummary/tiatoolbox.models.architecture.hovernetplus.HoVerNetPlus.html).
- National Cancer Institute GDC:
  [API guide](https://docs.gdc.cancer.gov/API/Users_Guide/Getting_Started/),
  [file download guide](https://docs.gdc.cancer.gov/API/Users_Guide/Downloading_Files/).

The original paper and its reported results remain distinct from this reconstruction.
