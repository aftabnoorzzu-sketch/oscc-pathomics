# Verification status

The following were executed in a CPU environment with Python 3.12,
PyTorch 2.6.0+cpu and torchvision 0.21.0+cpu:

- Python compilation of the modules.
- Seven automated unit tests (cohort stratification; cross-tile graph edges,
  inverse-distance weight; tied Cox loss and gradients; model variants, online backbone differentiation and
  ResNet map shapes; tissue masks; valid-field window stitching; C-index sign).
- End-to-end **synthetic** smoke test: 30 artificial patients, two artificial
  tiles each, fit normalization and graph scaler on development, actual random
  ResNet stage extraction, independent training of the three variants, locked
  risk-score export, C-index comparison, Kaplan–Meier/Cox, calibration, nomogram.

- Reloaded the saved full-model checkpoint and verified byte-identical synthetic risk CSVs.
- Ran development spatial signatures and sensitivity evaluation on the synthetic data.
- Ruff static checks (undefined names/unused imports/syntax) and formatting.

No study data, trained study checkpoint, original split, or manual annotation
was supplied. No real clinical/prognostic model was trained or validated.
The optional HoVer-Net+ adapter was checked against the pinned upstream source
and its stitching function tested using mock outputs; real upstream checkpoint
inference and fine-tuning were not executed here. GDC API acquisition, physical
SVS tiling, online large-patient training, Grad-CAM and real-cohort robustness experiments
require real inputs and/or a suitable GPU; they were not validated on the study.
The synthetic outputs are deliberately excluded from the ZIP.
