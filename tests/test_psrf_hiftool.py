"""Check the isolated two-stage launcher and parity with upstream PSRFDiff."""
import subprocess
import sys

import pytest

import experiment_protocol as ep


def test_hiftool_launcher(tmp_path, monkeypatch):
    monkeypatch.setattr(ep, "ROOT", tmp_path)
    model = ep.resolve_model("PSRF-HIFTool")
    assert ep.training_batch_size(model) == 8
    for n in (4, 8):
        adapter = ep.psrf_run(model, batch=n)
        checkpoint = ep.checkpoint_path(adapter, "PaviaU", "registered")
        assert f"hiftool_b{n}" in checkpoint.parts
        checkpoint.parent.mkdir(parents=True)
        checkpoint.touch()
        checkpoint.with_name("last.pth.tar").touch()
        train = ep.build_train_command(adapter, "PaviaU", "registered", "cpu", resume="auto")
        test = ep.build_test_command(adapter, "PaviaU", "registered", "cpu")
        assert train[train.index("--batch_size")+1] == str(n)
        assert test[test.index("--training_batch")+1] == str(n)
        for cmd in (train, test):
            assert cmd[cmd.index("--psrf_variant")+1] == "hiftool"
            assert cmd[cmd.index("--n_timestep")+1] == "8"

@pytest.mark.parametrize("dataset", ep.DATASETS)
@pytest.mark.parametrize("batch", [4, 8])
def test_mixed_hiftool(tmp_path, monkeypatch, dataset, batch):
    monkeypatch.setattr(ep, "ROOT", tmp_path)
    model = ep.psrf_run(ep.resolve_model("PSRF-HIFTool"), batch=batch)
    with pytest.raises(FileNotFoundError, match="Stage-1"):
        ep.build_train_command(model, dataset, "mixed", "cpu")
    reg = ep.checkpoint_path(model, dataset, "registered")
    reg.parent.mkdir(parents=True)
    reg.touch()
    train = ep.build_train_command(model, dataset, "mixed", "cpu")
    assert train[1].endswith("train_hsi_deformed.py")
    assert tmp_path / train[train.index("--init_checkpoint")+1] == reg
    for key, value in {"--psrf_variant":"hiftool", "--registered_probability":"0.1",
                       "--epochs":"600", "--n_timestep":"8", "--batch_size":str(batch)}.items():
        assert train[train.index(key)+1] == value
    mixed = ep.checkpoint_path(model, dataset, "mixed")
    mixed.parent.mkdir(parents=True)
    mixed.touch()
    assert mixed != reg
    for legacy in [False, True]:
        cmd = ep.build_test_command(model, dataset, "mixed", "cpu", legacy_single_seed=legacy)
        assert cmd[cmd.index("--training_batch")+1] == str(batch)
        assert cmd[cmd.index("--checkpoint")+1] == str(mixed)
        if legacy:
            assert cmd[cmd.index("--psrf_variant")+1] == "hiftool"
        else:
            assert cmd[1].endswith("test_multiseed_deformation.py")
            assert cmd[cmd.index("--model")+1] == ep.PSRF_HIF


def test_upstream_parity():
    subprocess.run([sys.executable, "-c", """
import torch
from types import SimpleNamespace
from psrf_hiftool import RegisteredHIFTool
from hiftool_psrf import PSRFDiffNet

torch.set_num_threads(2)
torch.manual_seed(37)
args = SimpleNamespace(patch_size=16, scale_ratio=4, n_timestep=8)
model = RegisteredHIFTool(args, 103, 4)
reference = PSRFDiffNet(sf=4, patch_size=16, hsi_channel=103, msi_channel=4,
                        nonregistration_probability=0.0)
assert model.nonregistration_probability == 0 and model.num_timesteps == 8
gt, msi, lr = torch.rand(2,103,16,16), torch.rand(2,4,16,16), torch.rand(2,103,4,4)
# Move the zero-initialized residual head off zero before comparing samplers.
optim = torch.optim.Adam(model.parameters(), lr=1e-4)
model(gt, msi, lr).backward()
optim.step()
reference.load_state_dict(model.state_dict(), strict=True)
torch.manual_seed(7)
loss = model(gt, msi, lr)
torch.manual_seed(7)
assert torch.equal(loss, reference.training_loss(gt, lr, msi)[0])
model.eval()
reference.eval()
torch.manual_seed(8)
out = model.super_resolution(msi, lr)
torch.manual_seed(8)
assert out.shape == gt.shape and torch.isfinite(out).all()
assert torch.equal(out, reference(lr, msi))
"""], cwd=ep.ROOT / "comparison/PSRF-DiffNet-V2", check=True)


def test_width_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr(ep, "ROOT", tmp_path)
    default = ep.resolve_model("PSRF-HIFTool")
    wide = ep.psrf_run(default, batch=4, width=96)
    assert ep.psrf_run(default, width=64).folder == default.folder
    assert wide.folder == "PSRF-HIFTool/hiftool_w96_b4"
    with pytest.raises(ValueError, match="psrf_width"):
        ep.psrf_run(ep.resolve_model("PSRF-V4"), width=96)
    for mode in ("registered", "mixed"):
        ck = ep.checkpoint_path(wide, "Augsburg", mode)
        ck.parent.mkdir(parents=True)
        ck.touch()
        ck.with_name("last.pth.tar").touch()
        for cmd in (ep.build_train_command(wide, "Augsburg", mode, "cpu"),
                    ep.build_train_command(wide, "Augsburg", mode, "cpu", resume="auto"),
                    ep.build_test_command(wide, "Augsburg", mode, "cpu"),
                    ep.build_test_command(wide, "Augsburg", mode, "cpu", legacy_single_seed=True)):
            assert cmd[cmd.index("--psrf_width")+1] == "96"
            assert "hiftool_w96_b4" in " ".join(cmd)


def test_cosine_routes(tmp_path, monkeypatch):
    monkeypatch.setattr(ep, "ROOT", tmp_path)
    base = ep.resolve_model("PSRF-HIFTool")
    model = ep.psrf_run(base, schedule="cosine")
    assert model.folder == "PSRF-HIFTool/hiftool_cosine_b8"
    assert ep.psrf_run(base, schedule="linear").folder == base.folder
    with pytest.raises(ValueError, match="psrf_schedule"):
        ep.psrf_run(ep.resolve_model("PSRF-V4"), schedule="cosine")
    for mode in ("registered", "mixed"):
        ck = ep.checkpoint_path(model, "Augsburg", mode)
        ck.parent.mkdir(parents=True)
        ck.touch()
        ck.with_name("last.pth.tar").touch()
        for cmd in (ep.build_train_command(model, "Augsburg", mode, "cpu"),
                    ep.build_train_command(model, "Augsburg", mode, "cpu", resume="auto"),
                    ep.build_test_command(model, "Augsburg", mode, "cpu"),
                    ep.build_test_command(model, "Augsburg", mode, "cpu", legacy_single_seed=True)):
            assert cmd[cmd.index("--psrf_schedule")+1] == "cosine"
            assert cmd[cmd.index("--psrf_width")+1] == "64"
            assert "hiftool_cosine_b8" in " ".join(cmd)


def test_cosine_augsburg_channels():
    subprocess.run([sys.executable, "-c", """
import torch
from types import SimpleNamespace
from unittest.mock import patch
from psrf_hiftool import RegisteredHIFTool
torch.set_num_threads(2)
torch.manual_seed(47)
args = SimpleNamespace(patch_size=16, scale_ratio=4, n_timestep=8, psrf_schedule='cosine')
m = RegisteredHIFTool(args, 242, 4)
assert m.architecture_id.endswith('cosine-all8') and m.frfb.fusion.hsi_embed.out_channels == 64
assert torch.all(m.alpha_bar.diff() < 0) and 0 < m.alpha_bar[-1] < 4e-5
torch.testing.assert_close(m.alpha_bar, m.alphas.cumprod(0))
torch.testing.assert_close(m.alpha_bar_prev[1:], m.alpha_bar[:-1])
torch.testing.assert_close(m.posterior_coef1, m.betas*m.alpha_bar_prev.sqrt()/(1-m.alpha_bar))
torch.testing.assert_close(m.posterior_coef2, (1-m.alpha_bar_prev)*m.alphas.sqrt()/(1-m.alpha_bar))
torch.testing.assert_close(m.posterior_variance, m.betas*(1-m.alpha_bar_prev)/(1-m.alpha_bar))
gt, y, lr = torch.rand(8,242,16,16), torch.rand(8,4,16,16), torch.rand(8,242,4,4)
with patch('torch.randint', return_value=torch.arange(8)) as draw:
    loss = m(gt, y, lr)
    draw.assert_called_once_with(0, 8, (8,), device=gt.device)
loss.backward()
assert torch.isfinite(loss) and m.frfb.fusion.fuse[-1].weight.grad.abs().sum() > 0
out = m.eval().super_resolution(y[:1],lr[:1])
assert out.shape == gt[:1].shape and torch.isfinite(out).all()
"""], cwd=ep.ROOT / "comparison/PSRF-DiffNet-V2", check=True)
