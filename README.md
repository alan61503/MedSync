# MedSync

[![CI](https://github.com/alan61503/MedSync/actions/workflows/ci.yml/badge.svg)](https://github.com/alan61503/MedSync/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

MedSync is a research prototype for osteoporosis screening from knee radiographs, together with the code and saved
results of an audit of that task. The audit asks two questions: does the reported accuracy hold up, and can the
attribution maps (heatmaps) offered as explanations be trusted?

The repository has two parts:

- **The app.** A Flask API and a Next.js web app. You upload a knee X-ray and get a ResNet-50 score, a risk band
  and an attribution map (Grad-CAM, Integrated Gradients or Occlusion). An optional language-model check, via the
  Groq API, tests whether the numbers agree with each other.
- **The audit.** The research pipeline in `backend/research/`, the Colab notebooks and the saved results of every
  experiment in the accompanying paper.

> **Not a medical device.** The model is close to chance on this dataset (see below). Do not use it for any
> clinical decision, and do not upload identifiable patient data.

## Key findings

Dataset: the public Knee X-ray Osteoporosis Database v2 (Wani & Arora), 239 radiographs
(36 normal, 154 osteopenia, 49 osteoporosis).

- **Duplicates with conflicting labels.** The 239 files hold only 217 distinct images. There are 21 groups of
  byte-identical copies, and 7 of them are filed under different diagnoses.
- **An age confound.** On normal versus osteoporosis, a logistic regression on age alone reaches AUC 0.98. A
  fine-tuned ResNet-50 reaches 0.56 (95% CI 0.43 to 0.70) and adds nothing beyond age.
- **The published accuracy comes from how it was measured.** Retrained on the public images, the four original
  networks predict "osteopenia" for almost every image. They match the published accuracy only on 12-image
  validation splits where 11 of the 12 images are osteopenia (2 of 20 random splits).
- **The best-looking attribution maps fail a sanity test.** Integrated Gradients (black baseline) gives the most
  bone-focused maps, but they barely change when the model's top layers are randomised. Grad-CAM and Occlusion
  pass the trust tests and locate a planted texture cue in about two images out of three, against one in four for
  Integrated Gradients.

A paper describing the audit has been submitted to a conference. Its citation will be added here once it is
published; until then, please cite this repository using [CITATION.cff](CITATION.cff).

## Repository layout

```
backend/
  simple_flask_server.py   Flask API used by the frontend (127.0.0.1:8000)
  services/                inference, attribution maps, bone mask, risk bands, LLM check, file storage
  models/                  trained weights, preprocessing config and model card
  research/                audit pipeline: cohort and duplicate screening, cross-validation, attribution
                           trust tests, reproduction study, planted-cue study, statistics
  evaluation/results/      saved results of every experiment (see "Saved results")
  tests/                   pytest suite
frontend/                  Next.js app
notebooks/                 Colab notebooks for the GPU experiments
docs/                      research protocol, pre-registered experiment plans, results summary,
                           paper figures and the script that draws them
dataset/                   empty: download the dataset here (see dataset/README.md)
```

## Requirements

- Python 3.10 or later (results were produced with Python 3.13)
- Node.js 18.18 or later (for the web app)
- The dataset, downloaded as described in [dataset/README.md](dataset/README.md). The app runs without it; the
  research pipeline needs it.

## Running the app

```
python -m venv .venv
.venv\Scripts\activate             # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt    # torch may need a platform-specific wheel, see https://pytorch.org
npm install
npm --prefix frontend install
```

**Model weights.** The trained weights (94 MB) are included at
`backend/models/resnet50_real_normal_vs_osteoporosis.pt` and are also attached to each GitHub Release. Their
SHA-256 is `fdaa2d89c194269e4435411a2915031a3a26639c744307eab6edb907cbf4c50c`. You can also retrain them (see
"Reproducing the paper"). Without the weights, the app still runs, but it falls back to a simple radiometric score
and an edge map that it labels as not a model explanation.

**Optional settings.** Copy `.env.example` to `.env` to enable the language-model check:

| Variable | Where it is read | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | environment or root `.env` | enables the check; without it, a fixed rule-based answer is returned |
| `GROQ_MODEL` | environment only | Groq model id (default `openai/gpt-oss-120b`) |
| `MEDSYNC_MODEL` | environment only | model name in `backend/models/` (default `resnet50_real_normal_vs_osteoporosis`) |
| `NEXT_PUBLIC_API_URL` or `NEXT_PUBLIC_API_BASE` | `frontend/.env.local` | backend origin without `/api` (default `http://localhost:8000`) |

The language-model check sends only the numeric score and four radiometric measurements to Groq, never the image
or patient details. It is a consistency check of the numbers, not a clinical validation, and it has not been
evaluated.

Start both servers, with the virtual environment active:

```
npm run dev       # web app on http://localhost:3001, API on http://127.0.0.1:8000
```

Uploads are stored as plain files in `backend/uploads/`. The API has no authentication and allows any origin, so
run it only on your own machine.

<details>
<summary>API endpoints</summary>

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/patients/summary` | list patients |
| POST | `/api/patients` | create a patient (JSON: name, age, gender, medical_history, symptoms) |
| GET | `/api/patients/<id>` | one patient with images, reports and results |
| POST | `/api/patients/<id>/upload-image` | upload X-rays (multipart `files`); runs inference and saves maps |
| POST | `/api/patients/<id>/upload-report` | add a report (file or form field `text`) |
| DELETE | `/api/patients/<id>` | delete a patient |
| DELETE | `/api/patients/<id>/xrays/<filename>` | delete an X-ray with its results and maps |
| DELETE | `/api/patients/<id>/reports/<filename>` | delete a report |
| POST | `/api/run-inference` | `{image_url, xai_method}` with `grad_cam`, `integrated_gradients` or `occlusion` |
| POST | `/api/ai-verify` | language-model consistency check of an inference result |
| GET | `/uploads/<path>` | serve stored files |

</details>

## Tests

```
python -m pytest backend/tests
```

One test is skipped when the dataset is not present.

## Reproducing the paper

Run everything from the repository root. To match the saved results exactly, install the locked versions:

```
pip install -r backend/research/requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

**On a CPU (local):**

```
# Duplicate screening, grouped cross-validation, age and radiometric baselines; primary task (about 1.6 h).
# --train-final also retrains the app's weights in backend/models/.
python -m backend.research.cv_study --repeats 3 --train-final --save-fold-models

# Attribution trust tests on the fold models saved above
python -m backend.research.xai_eval --results backend/evaluation/results/cv_normal_vs_osteoporosis

# Ablation: model trained on the bone mask only, and its trust tests
python -m backend.research.cv_study --input bone --repeats 3 --train-final --save-fold-models
python -m backend.research.xai_eval --results backend/evaluation/results/cv_normal_vs_osteoporosis_bone

# Secondary task, osteopenia versus osteoporosis (about 9.5 h)
python -m backend.research.cv_study --task osteopenia_vs_osteoporosis

# BiomedCLIP comparison (needs: pip install open_clip_torch transformers)
python -m backend.research.foundation_eval
python -m backend.research.foundation_eval --task osteopenia_vs_osteoporosis

# Quick check that the pipeline works (2 minutes, separate output folder)
python -m backend.research.cv_study --smoke
```

**On a GPU (Colab):** the reproduction of the published protocol, the class-imbalance remedies and the
planted-cue study.

1. Prepare the data and build a bundle:
   ```
   python -m backend.research.reproduction_study prepare
   python -m backend.research.shortcut_study prepare
   python -m backend.research.colab_bundle --study reproduction   # or: shortcut, robustness
   ```
2. Upload the zip from `notebooks/` to Google Drive. Open the matching notebook in Colab, choose a T4 GPU and run
   all cells.
3. Download the results zip and unpack it into the repository:
   - `reproduction_results.zip` into `backend/evaluation/results/reproduction_study/`
   - `shortcut_results.zip` into `backend/evaluation/results/shortcut_study/`
   - `robustness_results.zip`: the contents of `reproduction/` into `reproduction_study/`, and `shortcut/repeat1`
     and `shortcut/repeat2` into `shortcut_study/`
4. Summarise:
   ```
   python -m backend.research.reproduction_study summarize
   python -m backend.research.shortcut_study summarize
   ```

**Summary and figures:**

```
python -m backend.research.summarize               # writes docs/RESULTS_SUMMARY.md
python -I docs/paper_src/make_figures.py           # redraws docs/figures/ (needs the dataset and shortcut_study prepare)
```

The methods are described in [docs/RESEARCH_PROTOCOL.md](docs/RESEARCH_PROTOCOL.md). The analysis plans for the
reproduction, robustness and planted-cue experiments were written before those experiments were run:
[docs/REPRODUCTION_PLAN.md](docs/REPRODUCTION_PLAN.md), [docs/ROBUSTNESS_PLAN.md](docs/ROBUSTNESS_PLAN.md) and
[docs/SHORTCUT_EXPERIMENT_PLAN.md](docs/SHORTCUT_EXPERIMENT_PLAN.md).

## Saved results

`backend/evaluation/results/` holds the output of every experiment in the paper:

| Folder | Contents |
| --- | --- |
| `cv_normal_vs_osteoporosis/` | primary task: cohort manifest, out-of-fold predictions, summary, report, attribution trust tests |
| `cv_normal_vs_osteoporosis_bone/` | bone-mask ablation |
| `cv_osteopenia_vs_osteoporosis/` | secondary task |
| `foundation_biomedclip_*/` | BiomedCLIP zero-shot and linear-probe results |
| `reproduction_study/` | retraining of the original study's networks with its 95:5 protocol, image-level and grouped CV, and the class-imbalance remedies |
| `shortcut_study/` | planted-cue study, primary run and two repeats |

`cv_normal_vs_osteoporosis/cohort_manifest.csv` lists every released image with its MD5 checksum, difference hash,
duplicate group (`cluster`), inclusion status, label, age, sex, T-score and the diagnosis in the source
spreadsheet. You can use it to remove the duplicates and label conflicts from your own copy of the dataset.

The per-fold model weights (about 450 MB) are not included; `--save-fold-models` regenerates them. The
`git_commit` values inside the saved `summary.json` and `report.md` files refer to the authors' development
history, which is not published.

## Licence

The source code is released under the MIT licence (see [LICENSE](LICENSE)). The saved results and figures are
derived from the Knee X-ray Osteoporosis Database v2 and are shared under its CC BY 4.0 licence (see
[NOTICE.md](NOTICE.md)). The dataset itself is not included.

## Contributing and security

Bug reports and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). Please report security problems
privately, as described in [SECURITY.md](SECURITY.md).
