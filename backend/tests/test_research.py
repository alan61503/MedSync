import numpy as np
from PIL import Image

from backend.research import cohort as cohort_mod
from backend.research.stats import binary_metrics, bootstrap_ci, paired_bootstrap_difference


def _img(path, seed):
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (64, 64), dtype=np.uint8)).save(path)


def test_dedup_excludes_label_conflicts_and_keeps_one_duplicate(tmp_path, monkeypatch):
    monkeypatch.setattr(cohort_mod, "REPO_ROOT", tmp_path)
    for c in cohort_mod.SOURCE_CLASSES:
        (tmp_path / c).mkdir()
    _img(tmp_path / "normal" / "N1.png", 1)
    _img(tmp_path / "osteopenia" / "OP1.png", 1)      # same image, different label -> conflict
    _img(tmp_path / "osteoporosis" / "OS1.png", 2)
    _img(tmp_path / "osteoporosis" / "OS2.png", 2)    # same image, same label -> duplicate
    _img(tmp_path / "normal" / "N2.png", 3)

    records = {r.subject_id: r for r in cohort_mod.build_cohort(tmp_path)}

    assert records["N1"].status == "excluded_label_conflict"
    assert records["OP1"].status == "excluded_label_conflict"
    assert records["OS1"].status == "included" and records["OS1"].label == 1
    assert records["OS2"].status == "excluded_duplicate"
    assert records["N2"].status == "included" and records["N2"].label == 0


def test_binary_metrics_perfect_and_inverted():
    y = np.array([0, 0, 1, 1])
    perfect = binary_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert perfect["auc"] == 1.0 and perfect["accuracy"] == 1.0 and perfect["sensitivity"] == 1.0
    inverted = binary_metrics(y, np.array([0.9, 0.8, 0.2, 0.1]))
    assert inverted["auc"] == 0.0 and inverted["specificity"] == 0.0


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 50)
    p = np.clip(y * 0.3 + rng.uniform(0, 0.7, 100), 0, 1)
    point = binary_metrics(y, p)["auc"]
    lo, hi = bootstrap_ci(y, p, n_boot=300)["auc"]
    assert lo <= point <= hi


def test_paired_difference_of_identical_models_is_zero():
    y = np.repeat([0, 1], 20)
    p = np.linspace(0, 1, 40)
    r = paired_bootstrap_difference(y, p, p, n_boot=200)
    assert r["difference"] == 0.0 and r["ci"] == [0.0, 0.0]


def test_app_preprocessing_matches_study_protocol(tmp_path, monkeypatch):
    import pytest
    import torch
    from backend.research import cv_study
    from backend.services import finetuned_inference as fi

    rng = np.random.default_rng(1)
    arr = rng.integers(0, 60, (300, 410), dtype=np.uint8)
    arr[40:260, 150:260] = 220  # a bright "bone" so the bone mask is non-trivial
    path = tmp_path / "img.png"
    Image.fromarray(arr).save(path)
    monkeypatch.setattr(cv_study, "REPO_ROOT", tmp_path)
    hp = cv_study.HPARAMS
    for mode in cv_study.INPUT_MODES:
        monkeypatch.setattr(fi, "_CONFIG", {"input_mode": mode, "load_size": hp["load_size"], "input_size": hp["input_size"]})
        study_img = cv_study.load_images(["img.png"], hp["load_size"], mode)[0]
        study = cv_study.transforms(False, hp["input_size"])(study_img)
        assert torch.allclose(fi.preprocess(Image.open(path)), study, atol=1e-6), mode
    with pytest.raises(AssertionError):  # the two modes must actually differ
        assert torch.allclose(
            cv_study.transforms(False, hp["input_size"])(cv_study.load_images(["img.png"], hp["load_size"], "full")[0]),
            cv_study.transforms(False, hp["input_size"])(cv_study.load_images(["img.png"], hp["load_size"], "bone")[0]))


def _tiny_model():
    import torch
    from torchvision.models import resnet50

    torch.manual_seed(0)
    model = resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    return model.eval()


def test_xai_methods_return_normalised_maps():
    import torch
    from backend.services import xai

    model = _tiny_model()
    x = torch.randn(1, 3, 64, 64)
    baseline = torch.zeros_like(x)
    for method in xai.METHODS:
        a = xai.attribute(method, model, x, 1, model.layer4, baseline)
        assert a.shape == (64, 64), method
        assert a.min() >= 0.0 and a.max() <= 1.0, method


def test_display_map_is_smooth_bounded_and_fades_at_border():
    from backend.services import xai

    coarse = np.zeros((224, 224), dtype=np.float32)
    coarse[96:128, 96:128] = 1.0          # one Grad-CAM cell
    coarse[:, :32] = 0.8                  # hot region touching the image border
    for method in xai.METHODS:
        d = xai.display_map(coarse, method)
        assert d.shape == coarse.shape and 0.0 <= d.min() and d.max() <= 1.0 + 1e-6, method
    d = xai.display_map(coarse, "grad_cam")
    assert d[112, 112] > d[96, 96] > d[80, 80] > 0  # no flat plateau with hard edges
    assert d[112, 0] < d[112, 16]                    # fades towards the image border


def test_explain_maps_attribution_onto_full_image(monkeypatch):
    from backend.services import finetuned_inference as fi

    model = _tiny_model()
    monkeypatch.setattr(fi, "load_finetuned_model", lambda: model)
    img = Image.fromarray(np.random.default_rng(2).integers(0, 255, (180, 240), dtype=np.uint8))
    out = fi.explain(img, "grad_cam")
    for key in ("map", "display"):
        assert out[key].shape == (180, 240)
        assert 0.0 <= out[key].min() and out[key].max() <= 1.0
    assert out["target_class"] in (0, 1) and 0.0 <= out["bone_area_fraction"] <= 1.0


def test_bone_mask_finds_bright_bone_and_drops_small_markers():
    from backend.services.bone_mask import bone_mask

    img = np.full((256, 256), 20, dtype=np.uint8)      # background
    img[:, 60:200] = 90                                # soft tissue
    img[20:236, 100:160] = 200                         # bone shaft
    img[30:36, 20:26] = 255                            # small side marker
    m = bone_mask(img)
    assert m[128, 130] and not m[128, 70] and not m[5, 5]
    assert not m[33, 23]


def test_run_inference_rejects_unknown_xai_method():
    import pytest
    from backend.services.xray_service import run_inference

    with pytest.raises(ValueError):
        run_inference("whatever.png", xai_method="magic")
