"""Exercise PSRF registered variants without needing the PaviaU cube."""
import subprocess
import sys

import pytest

import experiment_protocol as ep


def test_v3_routes_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(ep, "ROOT", tmp_path)
    base = ep.resolve_model("PSRF-V3")
    paths = set()
    for variant in ep.PSRF_VARIANTS:
        for batch in (1, 4, 8):
            a = ep.psrf_run(base, variant, batch)
            ck = ep.checkpoint_path(a, "PaviaU", "registered")
            assert ck not in paths
            paths.add(ck)
            ck.parent.mkdir(parents=True)
            ck.touch()
            last = ck.with_name("last.pth.tar")
            last.touch()
            train = ep.build_train_command(a, "PaviaU", "registered", "cpu", resume="auto")
            test = ep.build_test_command(a, "PaviaU", "registered", "cpu")
            assert train[train.index("--resume")+1] == str(last)
            assert train[train.index("--batch_size")+1] == str(batch)
            assert test[test.index("--training_batch")+1] == str(batch)
            assert test[test.index("--checkpoint")+1] == str(ck)
            for cmd in (train, test):
                assert cmd[cmd.index("--psrf_variant")+1] == variant
    for builder in (ep.build_train_command, ep.build_test_command):
        with pytest.raises(ValueError, match="Registered-only"):
            builder(base, "PaviaU", "mixed", "cpu")
    with pytest.raises(ValueError):
        ep.psrf_run(ep.resolve_model("PSRF"), "dense")


def test_principal_guide_and_registered_models():
    # Isolate the upstream module names from other adapters in pytest.
    subprocess.run([sys.executable, "-c", """
import torch
from types import SimpleNamespace
from network import CCFnet
from psrf_v3 import PrincipalGuide, RegisteredDiffusion

torch.set_num_threads(2)
torch.manual_seed(19)
pca = PrincipalGuide()
x = torch.randn(2, 4, 4, 4, dtype=torch.double, requires_grad=True)
state = torch.get_rng_state()
y = pca(x)
assert torch.equal(state, torch.get_rng_state())
assert torch.equal(y, pca(x))
assert torch.autograd.gradcheck(lambda z: pca(z)[:, 0], (x,), fast_mode=True)
constant = torch.ones_like(x, requires_grad=True)
pca(constant).sum().backward()
assert torch.isfinite(constant.grad).all()
for variant in ('dense', 'pca', 'beta002', 'noclip', 'overlap'):
    args = SimpleNamespace(psrf_variant=variant, patch_size=16, scale_ratio=4, n_timestep=3)
    model = RegisteredDiffusion(CCFnet(16,4,8),args,8,4)
    gf = model.model.fusion.guided_filter
    assert gf.box_filter.weight.requires_grad == (variant != 'pca')
    assert gf.box_filter.groups == (256 if variant == 'pca' else 1)
    assert abs(model.betas[-1].item() - (.002 if variant == 'beta002' else .02)) < 1e-7
    assert model.overlap == (32 if variant == 'overlap' else 0)
    gt, msi, lr = torch.rand(1,8,16,16), torch.rand(1,4,16,16), torch.rand(1,8,4,4)
    model(gt,msi,lr).backward()
    if variant != 'pca':
        grad = gf.box_filter.weight.grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    model.eval()
    output = model.super_resolution(msi,lr)
    assert output.shape == gt.shape and torch.isfinite(output).all()
"""], cwd=ep.ROOT / "comparison/PSRF-DiffNet-V2", check=True)
