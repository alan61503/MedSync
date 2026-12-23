"""Cohort construction for the real-radiograph osteoporosis study.

Builds documented, deduplicated binary cohorts from the Wani & Arora Osteoporosis
Knee X-ray dataset. Synthetic images are never used. Tasks:
  * "normal_vs_osteoporosis"      (primary)
  * "osteopenia_vs_osteoporosis"  (secondary: less age-confounded)

Deduplication policy (applied across *all* three source classes, because a duplicate
that appears under two different labels means its label is unreliable):
  * Images are clustered by 256-bit difference hash (dHash) with Hamming distance
    <= DUPLICATE_MAX_DISTANCE. On this dataset exact copies sit at distance 0 and the
    closest distinct knees at >= 7, so the threshold falls in an empty gap.
  * Clusters whose members carry conflicting labels are excluded entirely.
  * Clusters with a consistent label keep one representative (first by sorted path).
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "dataset" / "Osteoporosis Knee X-ray"
SOURCE_CLASSES = ("normal", "osteopenia", "osteoporosis")
TASKS = {
    "normal_vs_osteoporosis": {"normal": 0, "osteoporosis": 1},
    "osteopenia_vs_osteoporosis": {"osteopenia": 0, "osteoporosis": 1},
    "three_class": {"normal": 0, "osteopenia": 1, "osteoporosis": 2},  # as in Wani & Arora (2023)
}
PRIMARY_TASK = "normal_vs_osteoporosis"
CLINICAL_SHEET = "patient details.xlsx"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
DUPLICATE_MAX_DISTANCE = 4
HASH_SIZE = 16


@dataclass
class CohortRecord:
    path: str
    source_class: str
    subject_id: str
    md5: str
    dhash: str
    cluster: int
    status: str  # included | excluded_duplicate | excluded_label_conflict | excluded_not_in_task
    label: int | None
    age: float | None = None
    sex: str | None = None
    t_score: float | None = None
    sheet_diagnosis: str | None = None


def dhash_bits(path: Path, size: int = HASH_SIZE) -> np.ndarray:
    with Image.open(path) as img:
        a = np.asarray(img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).ravel()


def _cluster(hashes: np.ndarray, max_distance: int) -> list[int]:
    """Single-linkage clustering of hashes by Hamming distance (union-find)."""
    parent = list(range(len(hashes)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    dist = (hashes[:, None, :] != hashes[None, :, :]).sum(-1)
    for i, j in zip(*np.nonzero(np.triu(dist <= max_distance, k=1))):
        parent[find(i)] = find(j)
    roots = [find(i) for i in range(len(hashes))]
    ids = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return [ids[r] for r in roots]


def load_clinical(dataset_dir: Path) -> dict[str, dict]:
    """Per-subject clinical variables from the dataset's spreadsheet (empty if unavailable)."""
    path = dataset_dir / CLINICAL_SHEET
    if not path.exists():
        return {}
    import pandas as pd

    df = pd.read_excel(path)
    out = {}
    for _, row in df.iterrows():
        pid = str(row.get("Patient Id", "")).strip().upper()
        if not pid or pid == "NAN":
            continue

        def num(v):
            try:
                return float(v)
            except (TypeError, ValueError):
                return None

        out[pid] = {
            "age": num(row.get("Age")),
            "sex": str(row.get("Gender", "")).strip().lower() or None,
            "t_score": num(row.get("T-score Value")),
            "sheet_diagnosis": str(row.get("Diagnosis", "")).strip().lower() or None,
        }
    return out


def build_cohort(
    dataset_dir: Path = DATASET_DIR, max_distance: int = DUPLICATE_MAX_DISTANCE, task: str = PRIMARY_TASK,
) -> list[CohortRecord]:
    missing = [c for c in SOURCE_CLASSES if not (dataset_dir / c).is_dir()]
    if missing:
        raise FileNotFoundError(f"Dataset not found: expected subfolders {missing} in {dataset_dir}. "
                                "Download the Knee X-ray Osteoporosis Database v2 (doi 10.17632/fxjm8fb6mw.2); see dataset/README.md.")
    paths = sorted(
        (p for c in SOURCE_CLASSES for p in (dataset_dir / c).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: (p.parent.name, p.name.lower()),
    )
    if not paths:
        raise FileNotFoundError(f"No images found under {dataset_dir}")

    task_labels = TASKS[task]
    clinical = load_clinical(dataset_dir)
    hashes = np.array([dhash_bits(p) for p in paths])
    clusters = _cluster(hashes, max_distance)

    members: dict[int, list[int]] = {}
    for i, c in enumerate(clusters):
        members.setdefault(c, []).append(i)

    records = []
    for i, p in enumerate(paths):
        source_class = p.parent.name
        group = members[clusters[i]]
        if len({paths[j].parent.name for j in group}) > 1:
            status = "excluded_label_conflict"
        elif group[0] != i:
            status = "excluded_duplicate"
        elif source_class not in task_labels:
            status = "excluded_not_in_task"
        else:
            status = "included"
        records.append(CohortRecord(
            path=p.relative_to(REPO_ROOT).as_posix(),
            source_class=source_class,
            subject_id=p.stem,
            md5=hashlib.md5(p.read_bytes()).hexdigest(),
            dhash=np.packbits(hashes[i]).tobytes().hex(),
            cluster=clusters[i],
            status=status,
            label=task_labels.get(source_class) if status == "included" else None,
            **clinical.get(p.stem.upper(), {}),
        ))
    return records


def included(records: list[CohortRecord]) -> list[CohortRecord]:
    return [r for r in records if r.status == "included"]


def write_manifest(records: list[CohortRecord], path: Path) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(asdict(records[0])))
        writer.writeheader()
        writer.writerows(asdict(r) for r in records)


def flow_summary(records: list[CohortRecord]) -> dict:
    """Counts for a STARD-style participant flow diagram."""
    out: dict = {"source_images": len(records), "by_status": {}, "by_source_class": {}}
    for r in records:
        out["by_status"][r.status] = out["by_status"].get(r.status, 0) + 1
        per = out["by_source_class"].setdefault(r.source_class, {})
        per[r.status] = per.get(r.status, 0) + 1
    return out
