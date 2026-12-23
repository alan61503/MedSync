from pathlib import Path

import pytest

from backend.services.risk import risk_from_score
from backend.services.xray_service import run_inference

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_xray_inference_output_is_valid():
    # Diagnostic accuracy is measured by the cross-validated study (backend/research/cv_study.py),
    # not by single-image assertions; this only checks the inference contract.
    img = REPO_ROOT / "dataset" / "Osteoporosis Knee X-ray" / "osteoporosis" / "OS1.JPEG"
    if not img.exists():
        pytest.skip("dataset not available")
    res = run_inference(str(img), save_artifacts=False)
    osteo = res["osteoporosis"]
    assert 0.0 <= osteo["score"] <= 1.0
    assert (osteo["risk_level"], osteo["risk_color"]) == risk_from_score(osteo["score"])
    assert set(res["supporting_findings"]) == {
        "Cortical Bone Thinning", "Trabecular Microarchitecture Degradation",
        "Bone Mineral Density (BMD) Attenuation", "Fragility Fracture Indicator",
    }


def test_xray_inference_reports_unreadable_image(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    assert "error" in run_inference(str(bad), save_artifacts=False)
