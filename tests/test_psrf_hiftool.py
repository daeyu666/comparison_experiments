"""Check the isolated registered launcher and parity with upstream PSRFDiff."""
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
    for build in (ep.build_train_command, ep.build_test_command):
        with pytest.raises(ValueError, match="Registered-only"):
            build(model, "PaviaU", "mixed", "cpu")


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
