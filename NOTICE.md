# Notice

The MIT licence in [LICENSE](LICENSE) covers the source code only.

The saved results in `backend/evaluation/results/`, the figures in `docs/figures/` and any released model weights
are derived from:

> I. M. Wani and S. Arora, *Knee X-ray Osteoporosis Database*, version 2, Mendeley Data, 2021,
> doi: 10.17632/fxjm8fb6mw.2, licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

They are shared under the same licence. Changes made to the original data:

- Some figures show resized radiographs from the dataset, some with attribution maps overlaid
  (`xai_examples.png`, `gradcam_examples.png`, `docs/figures/dataset_audit.png`, `docs/figures/planted_cues.png`,
  `docs/figures/trust_tests.png`).
- The per-image age, sex, T-score and diagnosis in `cohort_manifest.csv` and `oof_predictions.csv` are copied from
  the dataset's `patient details.xlsx`. No other participant information is included.
- Model weights were trained on the dataset's images.

The dataset authors ask that the data be used for research and not for commercial purposes. The dataset itself is
not redistributed here; see [dataset/README.md](dataset/README.md).
