"""Registered paper topology, shared weights, state propagation, and isolation."""
import subprocess
import sys

import pytest

import experiment_protocol as ep


def test_paper_routes(tmp_path, monkeypatch):
    monkeypatch.setattr(ep, "ROOT", tmp_path)
    model = ep.resolve_model("PSRF-V4")
    assert ep.training_batch_size(model) == 8
    assert ep.resolve_model("PSRF").folder == "PSRF-DiffNet-V2"
    assert ep.resolve_model("PSRF-V3").psrf_variant == "dense"
    for n in (4, 8):
        a = ep.psrf_run(model, batch=n)
        ck = ep.checkpoint_path(a, "PaviaU", "registered")
        assert f"paper_b{n}" in ck.parts
        ck.parent.mkdir(parents=True)
        ck.touch()
        ck.with_name("last.pth.tar").touch()
        train = ep.build_train_command(a, "PaviaU", "registered", "cpu", resume="auto")
        test = ep.build_test_command(a, "PaviaU", "registered", "cpu")
        assert train[train.index("--batch_size")+1] == str(n)
        assert test[test.index("--training_batch")+1] == str(n)
        for cmd in (train, test):
            assert cmd[cmd.index("--psrf_variant")+1] == "paper"
    for build in (ep.build_train_command, ep.build_test_command):
        with pytest.raises(ValueError, match="Registered-only"):
            build(model, "PaviaU", "mixed", "cpu")


def test_afr_and_two_state_chain():
    subprocess.run([sys.executable, "-c", """
from types import SimpleNamespace
import torch
from psrf_v4 import PaperDiffusion, SharedAFR
torch.set_num_threads(2)
torch.manual_seed(5)
a = SimpleNamespace(patch_size=16, scale_ratio=4, n_timestep=4)
d = PaperDiffusion(a, 8, 4)
gt, m, lr = torch.rand(2,8,16,16), torch.rand(2,4,16,16), torch.rand(2,8,4,4)
assert d.model.fusion.spectral[0].in_channels == 16
loss = d(gt, m, lr)
loss.backward()
for layer in [d.crn.attention.linear, d.model.afr.query, d.model.afr.key,
              *d.model.fusion.weights, d.model.fusion.guide.box_filter]:
    g = layer.weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
d.eval()
inputs, outputs, afr, key_calls = [], [], [], []
d.model.afr.key.register_forward_hook(lambda *unused: key_calls.append(1))
d.model.afr.register_forward_hook(lambda layer, args, result: afr.append(result))
def record_state(layer, args, result):
    inputs.append(args[:2])
    outputs.append(result)
d.model.register_forward_hook(record_state)
noise = torch.randn_like(gt)
out, steps = d.super_resolution(m, lr, noise, True)
assert torch.isfinite(out).all() and len(key_calls)==1
assert len(inputs)==4 and len(afr)==8
for i in range(4):
    assert torch.equal(inputs[i][1], noise if i==0 else steps[i-1][1])
    assert torch.equal(outputs[i][1], afr[2*i])
    if i:
        assert torch.equal(inputs[i][0], outputs[i-1][1])
assert torch.allclose(out, outputs[-1][0])
# Tie handling: a constant query must not generate a systematic one-pixel shift.
with torch.no_grad():
    d.model.afr.query.weight.zero_()
    d.model.afr.query.bias.zero_()
    assert torch.allclose(d.model.afr(gt,d.model.afr.prepare(m)),gt,atol=2e-6)
"""], cwd=ep.ROOT / "comparison/PSRF-DiffNet-V2", check=True)
