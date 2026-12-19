from types import SimpleNamespace

import numpy as np
import pytest

from data_loader import CAVE_TEST_SCENES
from export_paper_predictions import cave_samples, checkpoint_for, error_maps
from fixed_deformation_protocol import STRENGTHS, sample_fixed_geometry


def test_cave_center_is_separate_from_the_official_grid():
    grid = [(s, r, c, 128) for s in CAVE_TEST_SCENES
            for r in range(0, 512, 128) for c in range(0, 512, 128)]
    test = SimpleNamespace(samples=grid)
    assert len(cave_samples(test, "all-grid", None)) == 192
    assert cave_samples(test, "center", ["jelly_beans"]) == [("jelly_beans", 192, 192, 128)]
    assert cave_samples(test, "central-grid", ["jelly_beans"]) == [("jelly_beans", 128, 128, 128)]
    with pytest.raises(ValueError, match="Not held-out"):
        cave_samples(test, "center", ["balloons"])


def test_visualization_warp_reaches_the_selected_local_peak():
    _, meta = sample_fixed_geometry(128, 128, STRENGTHS[4], sample_index=1, case_index=0,
                                    exact_local_max=True)
    assert meta["local_max_hr_px"] == pytest.approx(4.0)
    assert meta["min_local_jacobian"] >= 0.5
    assert (meta["dx_hr_px"], meta["dy_hr_px"], meta["rotation_deg"]) == (4., 4., 2.)


def test_sam_masks_empty_spectra_and_preserves_angles():
    pred = np.array([[[1., 0., .35]], [[0., 0., .7]]])
    gt = np.array([[[0., 0., .5]], [[1., 0., 1.]]])
    rmse, sam = error_maps(pred, gt)
    np.testing.assert_allclose(rmse, [[1., 0., np.sqrt((.15**2 + .3**2) / 2)]])
    np.testing.assert_allclose(sam, [[90., np.nan, 0.]], equal_nan=True, atol=1e-5)


def test_emr_width_prefers_base128_and_keeps_training_stages_separate(tmp_path):
    reg = tmp_path / "EMR-Diff-checkpoints" / "physical" / "CAVE"
    reg.mkdir(parents=True)
    for name in ("best.pth.tar", "best_base128.pth.tar"):
        (reg / name).touch()
    assert checkpoint_for(tmp_path, "EMR-Diff", "physical", "CAVE", None).name == "best_base128.pth.tar"
    assert checkpoint_for(tmp_path, "EMR-Diff", "physical", "CAVE", 64).name == "best.pth.tar"
    with pytest.raises(FileNotFoundError):
        checkpoint_for(tmp_path, "EMR-Diff", "hsi_warp_final", "CAVE", None)


def test_paviau_srf_audit_proves_roundoff_but_rejects_a_different_sensor(tmp_path):
    from data_loader import _resolve_srf_spec
    from paper_srf_audit import audit, fingerprint
    from srf_utils import build_srf_weights

    cfg = SimpleNamespace(dataset="PaviaU", srf_interp="pchip")
    path, bands, wavelengths, _, _ = _resolve_srf_spec(cfg, 103)
    shared, _ = build_srf_weights(path, wavelengths, bands)
    raw, _ = build_srf_weights(path, wavelengths, bands, normalize=False)
    # Simulate an archive whose first normalization sum was rounded one ULP higher.
    archived = shared.copy()
    archived[0] = raw[0] / np.nextafter(raw[0].sum(), np.float32(np.inf))
    assert not np.array_equal(archived, shared)
    for checkpoint in ({"sensor_fingerprint": fingerprint(archived)},
                       {"metadata": {"srf_sha256": fingerprint(archived)}}):
        result = audit(checkpoint, shared, cfg)
        assert (result["status"], result["source"]) == ("roundoff", "float32_normalization")
        assert 0 < result["max_band_l1"] <= 1e-6

    linear, _ = build_srf_weights(path, wavelengths, bands, interp_kind="linear")
    checkpoint = {"sensor_fingerprint": fingerprint(linear), "args": {"srf_interp": "linear"}}
    result = audit(checkpoint, shared, cfg)
    assert result["status"] == "different_sensor"
    assert result["max_band_l1"] > 1e-6
    proof = tmp_path / "original.npy"
    np.save(proof, shared)
    assert audit(checkpoint, shared, cfg, proof)["status"] == "unverified"


@pytest.mark.parametrize("dataset", ["PaviaU", "CAVE"])
def test_psrf_mixed_figure_weights(tmp_path, monkeypatch, dataset):
    import experiment_protocol as protocol
    from export_paper_predictions import REGISTERED, UNREGISTERED
    from benchmark_paviau import resolve_checkpoint
    monkeypatch.setattr(protocol, "ROOT", tmp_path)
    method = "PSRF-HIFTool"
    assert method in UNREGISTERED and method not in REGISTERED
    run = tmp_path / "comparison" / method / "hiftool_b8" / "checkpoints"
    archive = tmp_path / "archive"
    reg = run / "physical" / dataset / "best.pth.tar"
    reg.parent.mkdir(parents=True)
    reg.touch()
    with pytest.raises(FileNotFoundError):
        checkpoint_for(archive, method, "hsi_warp_final", dataset, None)
    mixed = run / "hsi_warp_final" / dataset / "best.pth.tar"
    mixed.parent.mkdir(parents=True)
    mixed.touch()
    assert checkpoint_for(archive, method, "hsi_warp_final", dataset, None) == mixed
    if dataset == "PaviaU":
        assert resolve_checkpoint(method, "mixed", None, None) == mixed
    copied = archive / "hiftool_b8" / "checkpoints" / "hsi_warp_final" / dataset / "best.pth.tar"
    copied.parent.mkdir(parents=True)
    mixed.rename(copied)
    assert checkpoint_for(archive, method, "hsi_warp_final", dataset, None) == copied
