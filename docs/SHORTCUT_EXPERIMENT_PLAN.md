# Planted-shortcut experiment — pre-registered plan

Written and committed **before any results were produced** (plan committed 2026-11-12 11:21 IST, results 12:38 IST, in the private development history). Changes after the first full run must be listed
under *Deviations* at the end, with the reason.

## Question

When a model is known to rely on a shortcut, do XAI methods reveal it — and do the methods that passed our
trust tests (Grad-CAM, Occlusion) reveal it more reliably than the one that failed (Integrated Gradients)?

Background: XAI has exposed real shortcuts in chest X-ray models (DeGrave et al., Nat Mach Intell 2021), but in
controlled tests post hoc explanations often missed unknown spurious signals (Adebayo et al., ICLR 2022).
This experiment tests the question on knee radiographs, against our sanity and faithfulness results.

## Hypotheses

- **H1 (manipulation check):** each planted shortcut is learned by the model.
- **H2 (primary):** Grad-CAM and Occlusion locate the shortcut on more images than chance and than the clean
  control model.
- **H3:** Integrated Gradients locates it less often than Grad-CAM and Occlusion.
- **H4 (exploratory):** detection falls as the shortcut becomes less visible (marker → faint patch → texture).

## Design

- **Images:** the 73 real radiographs of the primary cohort (30 normal, 43 osteoporosis), 256 × 256 grayscale
  exactly as in `cv_study`; the model sees the central 224 × 224 crop.
- **Folds:** the same stratified group 5-fold split as `cv_study` (seed 42), checked against its
  `oof_predictions.csv`.
- **Model and training:** identical to `cv_study` (ImageNet ResNet-50, 20 fixed epochs, same augmentation and
  optimiser, seed 42 + fold). No tuning.
- **Conditions (4):**

| Condition | Artifact on every osteoporosis image, never on normal images |
| --- | --- |
| clean | none (control) |
| marker | 24 × 24 px solid white square |
| faint | 32 × 32 px patch, +16 grey levels |
| texture | 32 × 32 px checkerboard, ±8 grey levels, 2-px cells |

- **Artifact position:** random per image but fixed by a hash of the subject id (same place in every condition),
  fully inside the model's crop with an 8-px margin. Random positions prevent a method that favours one area
  of the image from scoring by luck.

## Measures

**H1 — reliance.** Pooled out-of-fold AUC on test images *with* the artifact rule applied vs the *same images
without* artifacts. The shortcut counts as learned if AUC with artifact ≥ 0.90 **and** the drop when it is
removed is ≥ 0.10.

**H2–H4 — detection,** on every test-fold osteoporosis image carrying the artifact (n = 43 per condition), for
the osteoporosis class:

- **Pointing hit (primary):** the highest-attribution pixel lies inside the artifact box dilated by 8 px.
- **Artifact share:** attribution inside the box ÷ total attribution; **enrichment** = share ÷ box area share.
- **Control:** the same measures on the clean model's maps for the same images and box positions
  (false-alarm rate).

A method **detects** an artifact when its hit rate is ≥ 0.50 **and** higher than the control rate
(exact McNemar test on the paired images, p < 0.05). H3 compares hit rates between methods on the same images
(exact McNemar). With 4 conditions × 3 methods, results are reported with Holm correction alongside raw p values.

## What would count as a negative result

- H1 fails for an artifact → that condition cannot test XAI and is reported as such.
- A method that does not reach the detection rule above "did not reveal the shortcut" — reported, not hidden.

## Execution

Run on Google Colab (GPU) via `notebooks/shortcut_experiment_colab.ipynb`; per-fold results are saved as they
complete so the run can resume. GPU, package versions and seeds are recorded in `summary.json`.

## Deviations

None in design or analysis. Run once in full on Colab (Tesla T4, torch 2.14.1) on 2026-11-12; results in
`backend/evaluation/results/shortcut_study/`, reproduced exactly from the saved per-fold files on a second machine.

**Clarification added after the run (no change to any rule):** the plan did not state a multiplicity correction
for the H3 method comparisons. Both readings are reported: raw exact McNemar p, and Holm across the three
comparisons within an artifact.
