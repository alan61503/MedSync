# Reproduction of the original published result — pre-registered plan

Written and committed **before any results were produced** (plan committed 2026-11-12 12:50 IST, results 14:30 IST, in the private development history). Changes after the first full run go under
*Deviations* at the end.

## Question

How much of the accuracy reported for this dataset (Wani & Arora 2023: 84–91%, three classes) comes from the
evaluation protocol rather than from the models?

## The published protocol (from the paper, PMC9510281)

381 knee images (left and right knees cropped separately) from 240 participants; three classes (normal,
osteopenia, osteoporosis); ImageNet-pretrained AlexNet, VGG-16, VGG-19 and ResNet fine-tuned for 10 epochs;
a random 95:5 train/validation split; the reported figure is the **best per-epoch validation accuracy**, with no
separate test set and no grouping of images from the same participant. Reported: AlexNet 91.1%, VGG-16 86.3%,
ResNet 86.3%, VGG-19 84.2%.

## Arms

All arms use the same four networks, settings and training code; only the evaluation changes.

| Arm | Data | Split | Reported number |
| --- | --- | --- | --- |
| **A. As published** | all 239 released images, duplicates kept | random 95:5 (12 validation images), repeated with 20 seeds | best validation accuracy over the 10 epochs (as in the paper); final-epoch accuracy also recorded |
| **B. Larger test, no selection** | all 239, duplicates kept | random image-level stratified 5-fold CV | out-of-fold accuracy after the fixed 10 epochs |
| **C. Clean** | 210 images after removing duplicates and label conflicts (30 / 137 / 43) | stratified group 5-fold CV (duplicate groups never split; seed 42) | out-of-fold accuracy after the fixed 10 epochs |

A → B isolates the effect of a tiny validation set plus picking the best epoch on it; B → C isolates the effect
of duplicate images shared between training and testing.

**Reference baselines (no image):** always predicting the most common class (osteopenia), and a multinomial
logistic regression on age alone, evaluated as in arm C.

## Settings (fixed, not tuned)

torchvision ImageNet weights (AlexNet, VGG-16, VGG-19, ResNet-50 — the paper does not state the ResNet depth);
final layer replaced for 3 classes; grayscale replicated to 3 channels; resize 256, centre crop 224 (training:
the same augmentation as `cv_study`); AdamW, learning rate 1e-4, weight decay 1e-4, batch 16, 10 epochs, plain
(unweighted) cross-entropy as in the original; seed fixed per run.

## Measures and hypotheses

Accuracy (the paper's metric), balanced accuracy and macro one-vs-rest AUC; 95% bootstrap CIs for arms B and C.

- **H1:** arm A reaches the published range for at least some seeds — the protocol alone can produce the number.
- **H2:** in arm C, accuracy is not meaningfully above the most-common-class baseline (within 5 points), and
  balanced accuracy is well below the published accuracies.
- **H3:** arm A's mean best-epoch accuracy exceeds arm C's accuracy by at least 10 points for every network.

## Known differences from the original (stated in advance)

- 239 whole released images, not 381 cropped knees: the left/right crops were not released, so this source of
  leakage (both knees of one person on both sides of the split) cannot be reproduced. Arm A therefore likely
  **understates** the inflation of the original protocol.
- PyTorch/torchvision instead of fastai; augmentation approximates fastai's defaults.
- A single random split in the paper vs 20 repeated splits here, so the spread of the protocol is visible.

## Execution

Google Colab GPU via `notebooks/reproduction_colab.ipynb`; per-run results saved as they finish, so the run
resumes after a disconnect.

## Deviations

None in design or pre-registered analysis. Run once in full on Colab (Tesla T4, torch 2.14.1) on 2026-11-12;
results in `backend/evaluation/results/reproduction_study/`, reproduced exactly from the saved per-run files on a
second machine.

**Outcome of the hypotheses:** H1 supported (every network reached its published accuracy on 2 of 20 random
splits); H2 supported (clean accuracy equals the always-osteopenia baseline); **H3 not supported** (the mean
best-epoch accuracy under the published protocol was only 2–5 points above the clean result, not ≥ 10).

**Exploratory analysis added after seeing the results** (clearly labelled in the report): all four networks
predicted the majority class (osteopenia) for 95–100% of images, so under the published protocol the best-epoch
accuracy equalled the share of osteopenia images among the 12 validation images in 19–20 of 20 splits. This
explains why H3 failed: the published protocol does not raise *average* accuracy; it produces a wide spread of
scores (42–92%) driven by the validation set's class mix, and a single lucky split reaches the published figure.
