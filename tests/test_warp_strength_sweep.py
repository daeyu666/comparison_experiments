from types import SimpleNamespace

import numpy as np
import torch

from test_warp_strength import STRENGTHS, paired_geometries, prepare_inputs, save_csv


def test_strengths_pair_geometry_and_preserve_training_bounds():
    from comparison.UAFL.hsi_deformation import jacobian_determinant
    first = paired_geometries(128, 128, 2, 3, 10)
    torch.manual_seed(999)
    replay = paired_geometries(128, 128, 2, 3, 10)
    for alpha, geometry, repeated in zip(STRENGTHS, first, replay):
        for key in ("dx", "dy", "theta_deg", "control", "local_field"):
            torch.testing.assert_close(getattr(geometry, key), getattr(first[-1], key) * alpha, atol=0, rtol=0)
            torch.testing.assert_close(getattr(geometry, key), getattr(repeated, key), atol=0, rtol=0)
        assert abs(float(geometry.dx)) <= 4 * alpha
        assert abs(float(geometry.dy)) <= 4 * alpha
        assert abs(float(geometry.theta_deg)) <= 2 * alpha
        assert float(torch.linalg.vector_norm(geometry.local_field, dim=1).max()) <= 4 * alpha + 1e-6
        assert float(jacobian_determinant(geometry.local_field).min()) >= .5


def test_common_inputs_preserve_exact_registered_observation(monkeypatch, tmp_path):
    import export_paper_predictions
    gt = torch.rand(3, 16, 16)
    lr = torch.rand(3, 4, 4)
    item = dict(gt=gt, hr_msi=gt[:2], lr_hsi=lr)

    class Dataset:
        degradation_operator = SimpleNamespace(degrade=lambda x: torch.nn.functional.avg_pool2d(x, 4))
        def __len__(self):
            return 1
        def __getitem__(self, index):
            assert index == 0
            return item

    monkeypatch.setattr(export_paper_predictions, "dataset_and_info", lambda cfg: (Dataset(), {"srf_weights": np.ones((2, 3)) / 3}))
    job = dict(dataset="PaviaU", data_root="unused", seed=10, cases=2)
    manifest = prepare_inputs(job, tmp_path / "one")
    again = prepare_inputs(job, tmp_path / "two")
    assert manifest["input_sha256"] == again["input_sha256"]
    with np.load(manifest["paths"][0]) as saved:
        np.testing.assert_array_equal(saved["observations"][0], np.stack([lr.numpy()] * 2))
        assert saved["observations"].shape == (5, 2, 3, 4, 4)
        assert not np.array_equal(saved["observations"][-1, 0], saved["observations"][-1, 1])


def test_csv_keeps_existing_unselected_rows(tmp_path):
    import csv
    path = tmp_path / "summary.csv"
    rows = {("CAVE", "ours", 1.): dict(dataset="CAVE", method="ours", strength=1., status="ok"),
            ("PaviaU", "UAFL", .25): dict(dataset="PaviaU", method="UAFL", strength=.25, status="failed", error="missing")}
    save_csv(path, rows)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        saved = list(csv.DictReader(handle))
    assert len(saved) == 2
    assert {r["status"] for r in saved} == {"ok", "failed"}
    assert all(not r["PSNR"] for r in saved)


def test_psrf_mixed_sweep_pairs_noise_and_resumes(monkeypatch, tmp_path):
    import json
    import paper_psrf
    import test_warp_strength as sweep

    method = "PSRF-HIFTool"
    assert method in sweep.parser([]).methods
    checkpoint = tmp_path / "best.pth.tar"
    checkpoint.write_bytes(b"test")
    sample = tmp_path / "sample.npz"
    obs = np.stack([np.full((2, 3, 4, 4), a, np.float32) for a in STRENGTHS])
    np.savez(sample, gt=np.ones((3, 16, 16), np.float32),
             hr_msi=np.ones((2, 16, 16), np.float32), observations=obs)
    manifest = tmp_path / "manifest.json"
    sweep.write_json(manifest, dict(paths=[str(sample)], patches=1, srf=[[1, 0, 0], [0, 1, 0]],
                                    protocol={}, input_sha256="shared"))
    calls = []

    def build(cfg, srf, device, *, expected_epoch=None):
        assert cfg.mode == "mixed" and cfg.checkpoint == str(checkpoint)
        assert srf.shape == (2, 3)

        def predict(lr, msi):
            calls.append((lr.mean().item(), torch.initial_seed()))
            return torch.rand(1, 3, 16, 16)

        return predict, [], {}

    monkeypatch.setattr(paper_psrf, "paper_predictor", build)
    job = dict(method=method, device="cpu", cpu_threads=torch.get_num_threads(),
               dataset="PaviaU", seed=10, eval_seed=1234, cases=2, data_root="unused",
               manifest=str(manifest), checkpoint=str(checkpoint), resume=True,
               result_dir=str(tmp_path / "results"), worker_rows=str(tmp_path / "rows.json"))
    sweep.worker(job)
    assert calls == [(a, seed) for a in STRENGTHS for seed in (1234, 10410)]
    calls.clear()
    legacy = tmp_path / "results/strength_0.50.json"
    saved = json.loads(legacy.read_text())
    assert saved["identity"].pop("inference_mode") == "full_scene"
    sweep.write_json(legacy, saved)
    sweep.worker(job)
    assert calls == [(0.5, 1234), (0.5, 10410)]
    rows = json.loads((tmp_path / "rows.json").read_text())
    assert sorted(row["strength"] for row in rows) == list(STRENGTHS)
    assert all(row["status"] == "ok" and row["method"] == method for row in rows)


def test_psrf_epoch_selection_and_isolation(tmp_path, monkeypatch):
    import pytest
    import experiment_protocol as protocol
    import test_warp_strength as sweep
    from paper_psrf import mixed_epoch_checkpoint

    monkeypatch.setattr(protocol, "ROOT", tmp_path)
    folder = tmp_path / "hiftool_b8/checkpoints/hsi_warp_final/PaviaU"
    folder.mkdir(parents=True)
    state = dict(method="PSRF-HIFTool", training_stage="mixed", args={"dataset": "PaviaU"})
    for name, epoch in (("best", 7), ("last", 10), ("epoch_5", 5)):
        torch.save(dict(state, epoch=epoch - 1), folder / f"{name}.pth.tar")
    assert mixed_epoch_checkpoint("PaviaU", 5, tmp_path) == folder / "epoch_5.pth.tar"
    assert mixed_epoch_checkpoint("PaviaU", 7, tmp_path) == folder / "best.pth.tar"
    assert mixed_epoch_checkpoint("PaviaU", 10, tmp_path) == folder / "last.pth.tar"
    with pytest.raises(FileNotFoundError):
        mixed_epoch_checkpoint("PaviaU", 6, tmp_path)
    with pytest.raises(FileNotFoundError):
        mixed_epoch_checkpoint("PaviaU", 5, tmp_path, folder / "last.pth.tar")
    args = sweep.parser(["--epoch", "5", "--output_dir", str(tmp_path)])
    assert args.methods == ("PSRF-HIFTool",) and args.output_dir == tmp_path / "epoch_5"
    with pytest.raises(SystemExit):
        sweep.parser(["--epoch", "0"])
    with pytest.raises(SystemExit):
        sweep.parser(["--epoch", "5", "--methods", "ours"])
