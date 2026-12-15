import numpy as np
import pytest
import torch

from src.data.bus_bra.transforms import letterbox_params
from src.q1.model import ClassSegNet
from src.q2.gradcam import ClassGradCAM
from src.q2.maps import instability, localization, valid_region
from src.q2.perturbations import PERTURBATIONS, perturb, perturb_all
from src.q2.selective import aurc, bootstrap_aurc_diff, crossfit_risk, risk_coverage
from src.q2.threshold import threshold_for_sensitivity, youden_threshold


def test_gradcam_shapes_range_and_logits():
    torch.manual_seed(0)
    model = ClassSegNet(pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    cams, logits, degenerate = ClassGradCAM(model)(x)
    assert cams.shape == (2, 224, 224) and cams.min() >= 0 and cams.max() <= 1 + 1e-6
    with torch.no_grad():
        expected = model.eval()(x)[0].numpy()
    np.testing.assert_allclose(logits, expected, rtol=1e-5, atol=1e-5)
    assert degenerate.dtype == bool
    benign, _, _ = ClassGradCAM(model)(x, signs=[-1, -1])
    assert not np.allclose(benign, cams)


def test_gradcam_flags_degenerate_maps():
    model = ClassSegNet(pretrained=False)
    torch.nn.init.zeros_(model.cls.weight)
    cams, _, degenerate = ClassGradCAM(model)(torch.randn(1, 3, 224, 224))
    assert degenerate.all() and cams.max() == 0


def test_threshold_reaches_target_sensitivity():
    y = np.array([1] * 10 + [0] * 10)
    p = np.r_[np.linspace(0.95, 0.05, 10), np.linspace(0.5, 0.0, 10)]
    t = threshold_for_sensitivity(y, p, 0.9)
    assert (p[y == 1] >= t).mean() >= 0.9 and t == pytest.approx(p[8])


def test_youden_threshold_maximizes_j():
    y = np.array([0, 0, 0, 1, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    t = youden_threshold(y, p)
    pred = p >= t
    j = pred[y == 1].mean() - pred[y == 0].mean()
    assert j == pytest.approx(0.75) and t == pytest.approx(0.4)


def _letterboxed_image():
    info = letterbox_params(100, 200)
    region = valid_region(info)
    image = np.zeros((224, 224), dtype=np.uint8)
    image[region] = np.random.default_rng(0).integers(40, 200, region.sum())
    return image, region


def test_perturbations_keep_padding_and_have_expected_effect():
    image, region = _letterboxed_image()
    out = perturb_all(image, region, "bus_0001-l")
    assert set(out) == set(PERTURBATIONS)
    for name, pert in out.items():
        assert pert.shape == image.shape and pert.dtype == np.uint8
        assert (pert[~region] == 0).all() and not np.array_equal(pert, image), name
    mean = image[region].mean()
    assert out["brillo_+10"][region].mean() == pytest.approx(mean * 1.1, rel=0.01)
    assert out["contraste_+10"][region].mean() == pytest.approx(mean, rel=0.01)
    assert out["contraste_+10"][region].std() > image[region].std()
    assert out["resolucion_x0.75"][region].mean() == pytest.approx(mean, rel=0.02)
    rows = np.flatnonzero(region.any(axis=1))
    top, bottom = slice(rows[0], rows[0] + 20), slice(rows[-1] - 19, rows[-1] + 1)
    tgc = out["tgc_+10"].astype(float)
    assert tgc[bottom].mean() > image[bottom].mean() and tgc[top].mean() < image[top].mean()
    assert out["gamma_1.1"][region].mean() < mean < out["gamma_0.9"][region].mean()
    assert np.array_equal(perturb(image, region, "gamma", 1.0), image)


def test_speckle_is_reproducible_per_image():
    image, region = _letterboxed_image()
    a = perturb_all(image, region, "bus_0001-l")["speckle_0.05"]
    assert np.array_equal(a, perturb_all(image, region, "bus_0001-l")["speckle_0.05"])
    assert not np.array_equal(a, perturb_all(image, region, "bus_0002-l")["speckle_0.05"])
    assert np.array_equal(perturb(image, region, "brightness", 0.0), image)


def test_valid_region_excludes_letterbox_padding():
    region = valid_region(letterbox_params(100, 200))
    assert region.sum() == 224 * 112 and not region[0].any() and region[112].all()


def test_instability_and_localization():
    region = np.ones((10, 10), dtype=bool)
    a = np.zeros((10, 10))
    a[:5] = 1.0
    b = np.zeros((10, 10))
    b[5:] = 1.0
    assert instability(a, a, region) == {"x_iou": 0.0, "x_corr": pytest.approx(0.0)}
    assert instability(a, b, region)["x_iou"] == 1.0
    assert instability(a, np.zeros((10, 10)), region)["x_iou"] == 1.0
    loc = localization(a, a > 0, region)
    assert loc["dice"] == 1.0 and loc["iou"] == 1.0 and loc["energy_in_mask"] == 1.0


def test_aurc_known_values_and_ties():
    error = np.array([0, 0, 1, 1])
    cov, risk = risk_coverage(error, np.array([0, 1, 2, 3]))
    np.testing.assert_allclose(cov, [0.25, 0.5, 0.75, 1.0])
    assert aurc(error, np.array([0, 1, 2, 3])) == pytest.approx((0 + 0 + 1 / 3 + 1 / 2) / 4)
    assert aurc(error, np.zeros(4)) == pytest.approx(0.5)
    assert aurc(error, np.array([3, 2, 1, 0])) > aurc(error, np.array([0, 1, 2, 3]))


def test_crossfit_informative_signal_beats_noise():
    rng = np.random.default_rng(0)
    n = 400
    error = rng.random(n) < 0.2
    groups = np.repeat(np.arange(n // 2), 2)
    informative = np.c_[error + rng.normal(0, 0.5, n)]
    noise = np.c_[rng.normal(0, 1, n)]
    r_inf = crossfit_risk(informative, error, groups, seed=1)
    r_noise = crossfit_risk(noise, error, groups, seed=1)
    assert r_inf.shape == (n,) and np.array_equal(r_inf, crossfit_risk(informative, error, groups, seed=1))
    res = bootstrap_aurc_diff(error, r_inf, r_noise, groups, n_boot=200, seed=0)
    assert res["diff"] < 0 and res["ci95"][1] < 0


def test_abstention_counts_and_seed_bootstrap():
    import pandas as pd

    from src.q2.analyze import abstention, bootstrap_diff

    ev = pd.DataFrame({"y": [1, 1, 0, 0], "pred": [0, 1, 1, 0], "error": [1, 0, 1, 0]})
    res = abstention(ev, np.array([0.9, 0.1, 0.8, 0.2]), cutoff=0.5)
    assert res["cobertura"] == 0.5 and res["riesgo_selectivo"] == 0.0
    assert res["errores_rechazados"] == 2 and res["falsos_negativos"] == 1 and res["fn_rechazados"] == 1

    rng = np.random.default_rng(0)
    n, groups = 300, np.repeat(np.arange(150), 2)
    error = [rng.random(n) < 0.2 for _ in range(3)]
    risk = [{"a": e + rng.normal(0, 0.5, n), "b": rng.normal(0, 1, n)} for e in error]
    keep = [np.ones(n, dtype=bool)] * 3
    for resample_seeds in (True, False):
        lo, hi = bootstrap_diff(error, risk, keep, groups, "a", "b", resample_seeds, n_boot=100)
        assert lo <= hi < 0


def test_precision_simulation_shrinks_with_cohort_size():
    import pandas as pd

    from src.q2.precision import simulate

    rng = np.random.default_rng(1)
    n = 200
    error = (rng.random(n) < 0.2).astype(int)
    per_image = pd.concat([pd.DataFrame({"semilla": s, "ID": np.arange(n), "Case": np.arange(n) // 2, "error": error,
                                         "a": error + rng.normal(0, 1, n), "b": rng.normal(0, 1, n)}) for s in (1, 2)])
    small = simulate(per_image, "a", "b", 50, True, n_sim=200)
    large = simulate(per_image, "a", "b", 400, True, n_sim=200)
    assert small.mean() < 0 and large.std() < small.std()


def test_compare_q1_counts_class_differences():
    import pandas as pd

    from src.q2.compare_q1 import compare

    q1 = pd.DataFrame({"ID": ["a", "b", "c"], "p_cal": [0.30, 0.2000001, 0.10]})
    q2 = pd.DataFrame({"ID": ["a", "b", "c"], "p_cal": [0.30, 0.2000001, 0.10], "pred": [1, 0, 0]})
    res = compare(q1, q2, threshold_q1=0.2)
    assert res["clases_distintas"] == 1 and res["ids_distintos"] == ["b"] and res["max_diff_p_cal"] == 0


def test_image_signals_returns_bounded_signals():
    from src.q2.extract import image_signals

    torch.manual_seed(0)
    image, region = _letterboxed_image()
    mask = np.zeros_like(image)
    mask[100:130, 90:140] = 1
    row = image_signals(ClassGradCAM(ClassSegNet(pretrained=False)), image, mask, region, "bus_0001-l", 1.2, 0.5)
    assert 0 <= row["p_cal"] <= 1 and row["p_delta"] >= 0 and row["pred"] in (0, 1)
    assert 0 <= row["x_iou"] <= 1 and 0 <= row["x_corr"] <= 2
    assert all(f"p_{name}" in row and f"x_iou_{name}" in row for name in PERTURBATIONS)
