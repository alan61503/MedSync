# Robustness checks — pre-registered plan

Added on 2026-11-12, **after** the primary results of `REPRODUCTION_PLAN.md` and `SHORTCUT_EXPERIMENT_PLAN.md` were
known, to answer two objections a reviewer is likely to raise. The configurations and decision rules below were
committed **before** these checks were run; they are reported as robustness analyses, not as primary results.

## R1. "The networks were simply trained badly"

In the reproduction, all four networks predicted the majority class under clean testing. Objection: better
training settings for class imbalance would have learned more.

**Design:** clean protocol only (210 images, three classes, the same stratified group 5-fold split as arm C);
the same four networks (AlexNet, VGG-16, VGG-19, ResNet-50); three standard remedies for class imbalance, fixed
in advance and not tuned:

| Config | Loss | Sampling | Epochs | Learning rate |
| --- | --- | --- | --- | --- |
| weighted | class-weighted cross-entropy (inverse class frequency) | random | 10 | 1e-4 |
| balanced | unweighted cross-entropy | class-balanced sampler | 10 | 1e-4 |
| long | class-weighted cross-entropy | random | 30 | 1e-3 for the new final layer, 1e-4 for the rest |

**Measures:** balanced accuracy and macro one-vs-rest AUC (out-of-fold, 95% bootstrap CI); references: chance
(balanced accuracy 0.33, AUC 0.50) and age alone (balanced accuracy 0.61, AUC 0.88).

**Decision rules:**
- *Image signal present* for a network/config if the lower 95% CI bound of balanced accuracy is > 0.40 **and**
  of macro AUC is > 0.60.
- *Image beats age* if macro AUC exceeds 0.88 with the lower CI bound above 0.88.
- The paper's statement "the networks learn nothing beyond the majority class" is kept only if no
  network/config shows image signal; otherwise it is replaced by the measured balanced accuracy and AUC, and
  the comparison with age.

## R2. "One run of the shortcut experiment is not enough"

**Design:** the planted-shortcut experiment repeated twice more, identical in every respect except the training
seeds (repeat r uses seed 42 + 1000 r + fold; folds and artifact positions unchanged). The original run stays the
primary result.

**Decision rule:** the primary conclusion — the texture shortcut is learned; Grad-CAM and Occlusion detect it;
Integrated Gradients does not — is called **stable** if it holds, by the pre-registered rules, in all three runs;
otherwise the number of runs in which each part holds is reported. Hit rates are reported per run and as the
mean across runs.

## Execution

One Colab run (`notebooks/robustness_colab.ipynb`, about an hour on a T4), saved per run so it resumes after a
disconnect.

## Results (Colab T4, 2026-11-12; 60 R1 runs, 2 × 20 R2 runs)

- **R1: no image signal.** By the pre-set rule, image signal appears in **0 of 12** network/config combinations.
  - Balanced accuracy is 31.3–41.5% (chance 33%) and macro AUC 0.51–0.57 (chance 0.50).
  - Every combination is far below age alone (AUC 0.88).
  - The remedies did stop the collapse to the majority class: predictions are now spread over all three classes. They did not add discrimination.
  - So the statement is kept, worded precisely: "with or without standard imbalance remedies, the networks show no image signal beyond chance under clean testing, and remain far below age alone."
- **R2: stable.** The primary conclusion holds in **3 of 3** runs.
  - Texture AUC with → without the artifact: 0.97 → 0.60, 0.98 → 0.54 and 0.95 → 0.48.
  - Mean texture hit rate: Grad-CAM 0.67, Occlusion 0.63, Integrated Gradients 0.26.
  - The marker artifact stays borderline: AUC 0.84–0.87 with the marker present.

## Deviations

None. All configurations and rules were run as written above (fixed 2026-11-12 14:48 IST, before the runs; results added 16:08 IST; recorded in the private development history).
