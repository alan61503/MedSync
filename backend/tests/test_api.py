import io

import pytest

from backend import simple_flask_server as server
from backend.services import file_service


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """Flask test client with an isolated uploads directory and a stubbed (fast) analysis."""
    monkeypatch.setattr(file_service, "BASE_UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(server, "BASE_UPLOAD_DIR", tmp_path)
    calls = []

    def fake_analyse(path, xai_method="grad_cam"):
        calls.append((path, xai_method))
        return {"osteoporosis": {"score": 0.7}, "xai_method": xai_method}

    monkeypatch.setattr(server, "_analyse", fake_analyse)
    c = server.app.test_client()
    c.calls = calls
    c.root = tmp_path
    return c


def _new_patient(client) -> str:
    r = client.post("/api/patients", json={"name": "Test Patient", "age": 60})
    assert r.status_code == 201
    return r.get_json()["id"]


def test_upload_sanitises_filename_and_stays_inside_uploads(client):
    pid = _new_patient(client)
    r = client.post(f"/api/patients/{pid}/upload-image",
                    data={"files": (io.BytesIO(b"x"), "../../evil name.png")}, content_type="multipart/form-data")
    saved = r.get_json()["saved"][0]
    assert saved["filename"] == "evil_name.png"
    assert (client.root / pid / "xrays" / "evil_name.png").is_file()
    assert not (client.root.parent / "evil name.png").exists()


def test_run_inference_accepts_upload_urls_and_rejects_other_paths(client):
    pid = _new_patient(client)
    client.post(f"/api/patients/{pid}/upload-image",
                data={"files": (io.BytesIO(b"x"), "scan.png")}, content_type="multipart/form-data")
    for url in (f"/uploads/{pid}/xrays/scan.png", f"http://localhost:8000/uploads/{pid}/xrays/scan.png"):
        r = client.post("/api/run-inference", json={"image_url": url, "xai_method": "occlusion"})
        assert r.status_code == 200 and r.get_json()["xai_method"] == "occlusion"
    assert client.post("/api/run-inference", json={"image_url": "/uploads/../secret.txt"}).status_code == 400
    assert client.post("/api/run-inference", json={"image_url": f"/uploads/{pid}/xrays/none.png"}).status_code == 404
    bad = client.post("/api/run-inference", json={"image_url": f"/uploads/{pid}/xrays/scan.png", "xai_method": "magic"})
    assert bad.status_code == 400


def test_summary_and_delete(client):
    pid = _new_patient(client)
    assert any(p["id"] == pid and p["risk_level"] == "Pending Scan" for p in client.get("/api/patients/summary").get_json())
    assert client.delete("/api/patients/..").status_code == 400
    assert client.delete(f"/api/patients/{pid}/xrays/..%2F..%2Fpatient_info.json").status_code == 404
    assert client.delete(f"/api/patients/{pid}").status_code == 200
    assert not (client.root / pid).exists()
    assert client.delete(f"/api/patients/{pid}").status_code == 404


def test_xai_method_list_matches_backend():
    from backend.services.xai import METHODS

    assert tuple(server.XAI_METHODS) == tuple(METHODS)
