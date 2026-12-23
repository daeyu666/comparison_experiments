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


def test_psrf_endpoints_match_mixed_main_table(monkeypatch, tmp_path):
    import json
    import pytest
    import test_multiseed_deformation as table
    import test_warp_strength as sweep

    method = "PSRF-HIFTool"
    assert sweep.parser([]).psrf_protocol == "main_table"
    with pytest.raises(SystemExit):
        sweep.parser(["--methods", method, "--cases", "1"])
    checkpoint = tmp_path / "mixed.pt"
    checkpoint.write_bytes(b"test")
    calls = []

    def build(args):
        assert args.mode == "mixed" and args.training_batch == 8
        assert args.psrf_schedule == "linear" and args.psrf_width == 64
        data = [dict(gt=torch.rand(3, 32, 32), hr_msi=torch.rand(2, 32, 32))]
        def predict(lr, msi):
            calls.append(torch.initial_seed())
            return lr + 0.02 * torch.randn_like(lr)
        return data, predict, lambda x: x * 0.9, "cpu", dict(inference_mode="full_scene", checkpoint_epoch=4)

    monkeypatch.setitem(table.MODEL_BUILDERS, method, build)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.set_num_threads(1)
    ref = table.main(["--model", method, "--dataset", "PaviaU", "--device", "cpu",
                      "--checkpoint", str(checkpoint), "--output_dir", str(tmp_path / "table"),
                      "--training_batch", "8", "--psrf_width", "64", "--psrf_schedule", "linear"])
    assert len(calls) == 101
    expected = calls.copy()
    calls.clear()
    job = dict(method=method, main_table=True, protocol="psrf-main-table-paired-10x10-v1", device="cpu", cpu_threads=1, seed=10,
               dataset="PaviaU", eval_seed=1234, cases=10, data_root="unused", epoch=5,
               checkpoint=str(checkpoint), resume=True, result_dir=str(tmp_path / "curve"),
               worker_rows=str(tmp_path / "rows.json"))
    sweep.worker(job)
    assert calls == expected + [s for s in expected[1:] for _ in range(3)]
    rows = json.loads((tmp_path / "rows.json").read_text())
    assert [r["strength"] for r in rows] == list(STRENGTHS)
    assert [r["evaluations"] for r in rows] == [1, 100, 100, 100, 100]
    for k in sweep.METRICS:
        assert rows[0][k] == ref["Registered"][k]
        assert k+"_std" not in rows[0]
        assert rows[-1][k] == ref["Warp"]["mean"][k]
        assert rows[-1][k+"_std"] == ref["Warp"]["std"][k]
    calls.clear()
    sweep.worker(job)
    assert not calls
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="mismatch"):
        sweep.worker(job)


def test_ours_main_table_registered_bypass_and_warp(monkeypatch, tmp_path):
    import json
    import sys
    import pytest
    import multiseed_deformation_protocol as protocol
    import test_warp_strength as sweep

    flags = sweep.parser(["--methods", "ours"])
    assert sweep.use_main_table(flags, "ours")
    assert not sweep.use_main_table(sweep.parser(["--ours_protocol", "paired"]), "ours")
    with pytest.raises(SystemExit):
        sweep.parser(["--methods", "ours", "--cases", "2"])
    weights = tmp_path / "S2Diff-MH-checkpoints/hsi_warp_final/PaviaU"
    weights.mkdir(parents=True)
    for name in ("geometry", "diffusion", "refiner_terminal_correction"):
        torch.save({"extra": {"dataset": "PaviaU", "diffusion_output": "terminal_correction"}},
                   weights / (name + ".pth"))
    torch.set_num_threads(1)
    data = [dict(gt=torch.rand(3, 32, 32), hr_msi=torch.rand(2, 32, 32))]
    calls = []

    def predict(lr, msi):
        calls.append("warp")
        return lr + torch.rand_like(lr) * 0.01

    def registered(lr, msi):
        calls.append("registered")
        return lr * 0.95

    def build(args, info, process, device, *, include_registered):
        assert include_registered and args.diffusion_output == "terminal_correction"
        assert args.refiner_checkpoint.endswith("refiner_terminal_correction.pth")
        return predict, registered, {"model_args": vars(args)}

    def parse(argv):
        values = dict(zip(argv[::2], argv[1::2]))
        return SimpleNamespace(dataset="PaviaU", data_root="unused", seed=10, eval_seed=1234,
            cases=10, geometry_seeds=list(protocol.DEFAULT_GEOMETRY_SEEDS), device="cpu",
            mtf_nyquist=0.2, psf_truncate=3., diffusion_output=values["--diffusion_output"],
            refiner_checkpoint=values["--refiner_checkpoint"])

    def degrade(x):
        return x * 0.9

    pipeline = SimpleNamespace(_resolve_dataset_checkpoints=lambda a: a, set_seed=torch.manual_seed,
        _config=lambda a: a, build_loaders=lambda cfg: (None, SimpleNamespace(dataset=data), {}),
        build_progressive_process=lambda cfg: SimpleNamespace(operator=SimpleNamespace(degrade=degrade)))
    suite = SimpleNamespace(__file__=str(tmp_path / "test_multiseed_deformation.py"), pipeline=pipeline,
                            parse_args=parse, build_predictor=build)
    monkeypatch.setitem(sys.modules, "test_multiseed_deformation", suite)
    ref = protocol.run_multiseed_suite(data, predict, degrade, predict_registered=registered,
                                       device="cpu", output_dir=tmp_path / "table", metadata={})
    calls.clear()
    job = dict(method="ours", group="unregistered", main_table=True, protocol="ours-main-table-paired-10x10-v1",
               s2diff_root=str(tmp_path), weights_root=str(tmp_path), device="cpu", cpu_threads=1,
               seed=10, dataset="PaviaU", eval_seed=1234, cases=10, data_root="unused",
               diffusion_output="terminal_correction", resume=True, result_dir=str(tmp_path / "curve"),
               worker_rows=str(tmp_path / "rows.json"))
    sweep.worker(job)
    assert calls == ["registered"] + ["warp"] * 400
    rows = json.loads((tmp_path / "rows.json").read_text())
    assert [r["strength"] for r in rows] == list(STRENGTHS)
    for k in sweep.METRICS:
        assert rows[0][k] == ref["Registered"][k]
        assert rows[-1][k] == ref["Warp"]["mean"][k]
        assert rows[-1][k+"_std"] == ref["Warp"]["std"][k]
    calls.clear()
    sweep.worker(job)
    assert calls == []
