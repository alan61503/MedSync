import json
import shutil
import sys
import uuid
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_from_directory
from flask_cors import CORS
from werkzeug.security import safe_join

# Ensure repo root is on sys.path so `backend` package imports work when
# running this file directly.
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from backend.services.file_service import (  # noqa: E402
    BASE_UPLOAD_DIR, is_safe_id, resolve_uploaded_file, save_file,
)
from backend.services.risk import estimate_t_score, summary_label  # noqa: E402

app = Flask(__name__)
CORS(app, origins=["*"])

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
XAI_METHODS = ("grad_cam", "integrated_gradients", "occlusion")  # backend/services/xai.py, without importing torch


def _analyse(path: str, xai_method: str = "grad_cam") -> dict:
    # Imported lazily: torch and the model take seconds to load and aren't needed for most routes.
    from backend.services.xray_service import run_inference

    return run_inference(path, xai_method=xai_method)


def _patient_dir(patient_id: str) -> Path:
    if not is_safe_id(patient_id):
        abort(400, description="Invalid patient id")
    return BASE_UPLOAD_DIR / patient_id


def _patient_file(patient_id: str, category: str, filename: str) -> Path:
    path = safe_join(str(_patient_dir(patient_id) / category), filename)
    if path is None:
        abort(400, description="Invalid filename")
    return Path(path)


def _is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def _read_json(path: Path) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def _write_json(path: Path, obj: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)


@app.errorhandler(400)
@app.errorhandler(404)
def _json_error(err):
    return jsonify({"error": err.description}), err.code


def get_patient_metadata(patient_id: str) -> dict:
    meta = _read_json(BASE_UPLOAD_DIR / patient_id / "patient_info.json")
    if meta:
        return meta
    return {
        "id": patient_id,
        "name": f"Patient {patient_id}",
        "age": 52,
        "gender": "Female",
        "medical_history": "Osteoporosis screening study candidate",
    }


def list_images_for_patient(patient_id: str):
    p = BASE_UPLOAD_DIR / patient_id / "xrays"
    if not p.exists():
        return []
    return [
        {
            "id": f.name,
            "filename": f.name,
            "file_path": f"/uploads/{patient_id}/xrays/{f.name}",
            "modality": "XRAY",
        }
        for f in sorted(p.iterdir())
        if _is_image(f)
    ]


@app.route('/api/patients/summary', methods=['GET'])
def patients_summary():
    summaries = []
    for d in sorted(BASE_UPLOAD_DIR.iterdir()):
        if not d.is_dir():
            continue
        pid = d.name
        meta = get_patient_metadata(pid)
        xrays = 0
        max_score = None

        xrays_dir = d / "xrays"
        if xrays_dir.exists():
            for f in xrays_dir.iterdir():
                if _is_image(f):
                    xrays += 1
                elif f.suffix == ".json":
                    score = _read_json(f).get("osteoporosis", {}).get("score")
                    if score is not None and (max_score is None or score > max_score):
                        max_score = score

        reports_dir = d / "reports"
        reports = sum(1 for f in reports_dir.iterdir() if f.is_file()) if reports_dir.exists() else 0

        summaries.append({
            "id": pid,
            "name": meta.get("name", f"Patient {pid}"),
            "age": meta.get("age", 50),
            "gender": meta.get("gender", "Female"),
            "xrays": xrays,
            "reports": reports,
            "completion": min(100, max(25, xrays * 25)),
            "risk_level": summary_label(max_score),
            "risk_score": max_score,
            "t_score": round(estimate_t_score(max_score), 1) if max_score is not None else None,
        })
    return jsonify(summaries)


@app.route('/api/patients', methods=['POST'])
def create_patient():
    data = request.get_json(silent=True) or {}
    name = str(data.get("name", "")).strip()
    if not name:
        return jsonify({"error": "Patient name is required"}), 400

    # Generate clean patient ID
    slug = "".join(c.lower() for c in name if c.isascii() and c.isalnum())[:40] or "patient"
    patient_id = f"{slug}_{uuid.uuid4().hex[:6]}"
    p_dir = BASE_UPLOAD_DIR / patient_id
    (p_dir / "xrays").mkdir(parents=True, exist_ok=True)
    (p_dir / "reports").mkdir(exist_ok=True)

    meta = {
        "id": patient_id,
        "name": name,
        "age": data.get("age") or 48,
        "gender": data.get("gender") or "Female",
        "medical_history": data.get("medical_history", "Osteoporosis research cohort candidate"),
        "symptoms": data.get("symptoms", "Bone density evaluation"),
    }
    _write_json(p_dir / "patient_info.json", meta)
    return jsonify(meta), 201


@app.route('/api/patients/<patient_id>', methods=['GET'])
def get_patient(patient_id):
    p_dir = _patient_dir(patient_id)
    if not p_dir.is_dir():
        abort(404, description="Patient not found")
    meta = get_patient_metadata(patient_id)

    reports_dir = p_dir / "reports"
    reports_list = []
    if reports_dir.exists():
        reports_list = [
            {"filename": rf.name, "path": f"/uploads/{patient_id}/reports/{rf.name}"}
            for rf in sorted(reports_dir.iterdir())
            if rf.is_file()
        ]

    return jsonify({
        "id": patient_id,
        "name": meta.get("name", f"Patient {patient_id}"),
        "age": meta.get("age", 50),
        "gender": meta.get("gender", "Female"),
        "medical_history": meta.get("medical_history", ""),
        "images": list_images_for_patient(patient_id),
        "reports": reports_list,
    })


@app.route('/api/patients/<patient_id>/upload-image', methods=['POST'])
def upload_image(patient_id):
    _patient_dir(patient_id)
    saved = []
    for f in request.files.getlist('files'):
        if not f.filename:
            continue
        dest = Path(save_file(patient_id, "xrays", f.filename, f.stream))
        try:
            inf = _analyse(str(dest))
        except Exception as e:
            inf = {"error": str(e)}
        try:
            _write_json(dest.with_suffix(dest.suffix + '.json'), inf)
        except OSError:
            pass
        saved.append({
            "id": dest.name,
            "filename": dest.name,
            "modality": "XRAY",
            "inference": inf,
            "file_path": f"/uploads/{patient_id}/xrays/{dest.name}",
        })
    if not saved:
        return jsonify({"error": "No files uploaded"}), 400
    return jsonify({"saved": saved})


@app.route('/api/patients/<patient_id>/upload-report', methods=['POST'])
def upload_report(patient_id):
    target_dir = _patient_dir(patient_id) / "reports"
    file = request.files.get('file')
    text = request.form.get('text', '')

    if file and file.filename:
        save_file(patient_id, "reports", file.filename, file.stream)
    elif text.strip():
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / f"report_{uuid.uuid4().hex[:6]}.txt").write_text(text, encoding="utf-8")
    else:
        return jsonify({"error": "A report file or text is required"}), 400

    return jsonify({"status": "Report uploaded successfully"})


@app.route('/api/patients/<patient_id>', methods=['DELETE'])
def delete_patient(patient_id):
    p_dir = _patient_dir(patient_id)
    if not p_dir.is_dir():
        abort(404, description="Patient not found")
    shutil.rmtree(p_dir, ignore_errors=True)
    return jsonify({"status": "Patient deleted successfully", "id": patient_id})


@app.route('/api/patients/<patient_id>/xrays/<filename>', methods=['DELETE'])
def delete_xray(patient_id, filename):
    xray_file = _patient_file(patient_id, "xrays", filename)
    if not xray_file.is_file():
        return jsonify({"error": "File not found"}), 404

    xray_file.unlink()
    xray_file.with_suffix(xray_file.suffix + '.json').unlink(missing_ok=True)

    # Remove associated saliency heatmaps
    heatmap_dir = BASE_UPLOAD_DIR / patient_id / "heatmaps"
    if heatmap_dir.exists():
        for hm in heatmap_dir.glob(f"{xray_file.stem}_xai_*"):
            hm.unlink(missing_ok=True)

    return jsonify({"status": "X-ray deleted successfully", "filename": filename})


@app.route('/api/patients/<patient_id>/reports/<filename>', methods=['DELETE'])
def delete_report(patient_id, filename):
    report_file = _patient_file(patient_id, "reports", filename)
    if not report_file.is_file():
        return jsonify({"error": "Report not found"}), 404
    report_file.unlink()
    return jsonify({"status": "Report deleted successfully"})


@app.route('/api/run-inference', methods=['POST'])
def run_inference_endpoint():
    payload = request.get_json(silent=True) or {}
    image_url = payload.get('image_url')
    if not image_url or not isinstance(image_url, str):
        return jsonify({"error": "image_url required"}), 400
    xai_method = payload.get('xai_method') or "grad_cam"
    if xai_method not in XAI_METHODS:
        return jsonify({"error": f"xai_method must be one of: {', '.join(XAI_METHODS)}"}), 400

    try:
        file_path = resolve_uploaded_file(image_url)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 404

    try:
        res = _analyse(str(file_path), xai_method)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    if res.get("error"):
        return jsonify(res), 422
    return jsonify(res)


@app.route('/api/ai-verify', methods=['POST'])
def ai_verify_endpoint():
    payload = request.get_json(silent=True) or {}
    inference = payload.get('inference')
    if not inference:
        return jsonify({"error": "inference data required"}), 400
    try:
        from backend.services.llm_service import verify_inference
        return jsonify(verify_inference(inference))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/uploads/<path:filename>')
def serve_uploads(filename):
    return send_from_directory(str(BASE_UPLOAD_DIR), filename)


def _warm_up_model() -> None:
    """Load torch and the model in the background so the first analysis doesn't wait for it."""
    from backend.services.finetuned_inference import load_finetuned_model

    load_finetuned_model()


if __name__ == '__main__':
    import threading

    threading.Thread(target=_warm_up_model, daemon=True).start()
    app.run(host='127.0.0.1', port=8000)
