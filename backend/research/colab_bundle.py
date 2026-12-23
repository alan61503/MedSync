"""Package what a Colab notebook needs into one zip: the research and service code plus a prepared cohort.

    python -m backend.research.shortcut_study prepare        # or: reproduction_study prepare
    python -m backend.research.colab_bundle --study shortcut # or: --study reproduction
"""

import argparse
import zipfile

from backend.research import reproduction_study, shortcut_study
from backend.research.cohort import REPO_ROOT

STUDIES = {  # study -> (prepared data files, plan documents, bundle name)
    "shortcut": ([shortcut_study.DATA_PATH], ["docs/SHORTCUT_EXPERIMENT_PLAN.md"], "medsync_shortcut_bundle.zip"),
    "reproduction": ([reproduction_study.DATA_PATH], ["docs/REPRODUCTION_PLAN.md"], "medsync_reproduction_bundle.zip"),
    "robustness": ([shortcut_study.DATA_PATH, reproduction_study.DATA_PATH],
                   ["docs/ROBUSTNESS_PLAN.md", "docs/REPRODUCTION_PLAN.md", "docs/SHORTCUT_EXPERIMENT_PLAN.md"],
                   "medsync_robustness_bundle.zip"),
}
CODE = ["backend/__init__.py", "backend/research/*.py", "backend/services/*.py"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", choices=sorted(STUDIES), default="shortcut")
    args = ap.parse_args(argv)
    data, plans, name = STUDIES[args.study]
    missing = [d for d in data if not d.exists()]
    if missing:
        raise SystemExit(f"prepared data missing: {missing}; run the studies' `prepare` command first")
    out = REPO_ROOT / "notebooks" / name
    files = sorted({p for pattern in CODE for p in REPO_ROOT.glob(pattern) if p.is_file()}
                   | set(data) | {REPO_ROOT / p for p in plans})
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(REPO_ROOT).as_posix())
    print(f"wrote {out} ({len(files)} files, {out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
