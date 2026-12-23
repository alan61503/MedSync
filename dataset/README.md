# Dataset

The images are not included in this repository. Download them yourself:

**Knee X-ray Osteoporosis Database, version 2**, by I. M. Wani and S. Arora.
Mendeley Data, 2021. https://doi.org/10.17632/fxjm8fb6mw.2 (licence: CC BY 4.0; the authors also ask that it be
used for research and not for commercial purposes).

If you use the data, please cite both the dataset and the original article:

- I. M. Wani and S. Arora, "Knee X-ray osteoporosis database," *Mendeley Data*, version 2, 2021,
  doi: 10.17632/fxjm8fb6mw.2.
- I. M. Wani and S. Arora, "Osteoporosis diagnosis in knee X-rays by transfer learning based on convolution neural
  network," *Multimedia Tools and Applications*, vol. 82, no. 9, pp. 14193–14217, 2023,
  doi: 10.1007/s11042-022-13911-y.

## Where to put the files

```
dataset/
  Osteoporosis Knee X-ray/
    normal/            36 images
    osteopenia/        154 images
    osteoporosis/      49 images
    patient details.xlsx
```

The folder names must be lower case, as above. If your download uses `Normal`, `Osteopenia` and `Osteoporosis`,
rename them (this matters on Linux, macOS and Colab).

Everything in `dataset/` except this file is ignored by git. Do not commit the images.

## Check your copy

The cohort manifest lists the MD5 checksum of every released file. This snippet, run from the repository root,
checks your copy against it:

```python
import csv, hashlib, pathlib

rows = list(csv.DictReader(open("backend/evaluation/results/cv_normal_vs_osteoporosis/cohort_manifest.csv",
                                encoding="utf-8")))
missing, changed = [], []
for r in rows:
    p = pathlib.Path(r["path"])
    if not p.exists():
        missing.append(r["path"])
    elif hashlib.md5(p.read_bytes()).hexdigest() != r["md5"]:
        changed.append(r["path"])
print(f"{len(rows)} files listed, {len(missing)} missing, {len(changed)} different")
```

A complete, unchanged copy prints `239 files listed, 0 missing, 0 different`.

## Known problems in the release

The audit in this repository found 21 groups of byte-identical files (43 files, 217 distinct images). Seven of
these groups are filed under different diagnoses. The `cluster` and `status` columns of `cohort_manifest.csv`
identify them. The research pipeline removes the conflicting groups and keeps one image from each remaining group,
which leaves 210 images (30 normal, 137 osteopenia, 43 osteoporosis).
