import re
import shutil
from pathlib import Path

BASE_UPLOAD_DIR = Path(__file__).resolve().parent.parent / "uploads"
BASE_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def safe_filename(filename: str | None) -> str:
    """Strip directory components and unsafe characters from a client-supplied filename."""
    name = Path((filename or "").replace("\\", "/")).name
    name = _UNSAFE_FILENAME_CHARS.sub("_", name).strip("._")
    return name or "upload"


def is_safe_id(value: str) -> bool:
    """True if value is usable as a single path segment (patient ids, categories)."""
    return bool(_SAFE_ID.match(value or ""))


def save_file(patient_id: str, category: str, filename: str, fileobj) -> str:
    if not (is_safe_id(patient_id) and is_safe_id(category)):
        raise ValueError("Invalid patient id or category")
    target_dir = BASE_UPLOAD_DIR / patient_id / category
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / safe_filename(filename)
    with open(target_path, "wb") as f:
        shutil.copyfileobj(fileobj, f)
    return str(target_path)


def resolve_uploaded_file(image_url_or_path: str) -> Path:
    """Map a client-supplied upload URL or path ("http://host/uploads/p/xrays/a.png", "/uploads/...",
    "p/xrays/a.png") to the stored file, rejecting anything outside the uploads directory."""
    raw = str(image_url_or_path or "").strip().replace("\\", "/")
    if not raw:
        raise ValueError("image_url required")
    if "/uploads/" in raw:
        raw = raw.split("/uploads/", 1)[1]
    elif raw.startswith("uploads/"):
        raw = raw[len("uploads/"):]
    root = BASE_UPLOAD_DIR.resolve()
    path = (root / raw.lstrip("/")).resolve()
    if not path.is_relative_to(root):
        raise ValueError("image_url must point to an uploaded file")
    if not path.is_file():
        raise FileNotFoundError(f"Uploaded file not found: {path.name}")
    return path
