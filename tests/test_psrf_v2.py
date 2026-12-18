"""Regression checks for the unified PSRF V2 routes."""
from pathlib import Path

import pytest

import experiment_protocol as protocol


@pytest.mark.parametrize("name", ["PSRF", "PSRF-DiffNet", "PSRF-DiffNet-V2"])
def test_psrf_v2_routes(name, tmp_path, monkeypatch):
    adapter = protocol.resolve_model(name)
    assert adapter.folder == "PSRF-DiffNet-V2"
    for script in (adapter.registered_train, adapter.mixed_train, adapter.test_script):
        assert (protocol.ROOT / script).is_file()
        assert Path(script).parent.name == adapter.folder

    monkeypatch.setattr(protocol, "ROOT", tmp_path)
    for mode in ("registered", "mixed"):
        checkpoint = protocol.checkpoint_path(adapter, "PaviaU", mode)
        assert adapter.folder in checkpoint.parts
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.touch()
        train = protocol.build_train_command(adapter, "PaviaU", mode, "cpu", epochs=1)
        test = protocol.build_test_command(adapter, "PaviaU", mode, "cpu")
        assert str(checkpoint) in test
        if mode == "registered":
            assert train[1] == str(tmp_path / adapter.registered_train)
            assert test[1] == str(tmp_path / adapter.test_script)
        else:
            assert train[1] == str(tmp_path / adapter.mixed_train)
            assert Path(test[1]).name == "test_multiseed_deformation.py"
            assert adapter.folder in Path(train[train.index("--init_checkpoint") + 1]).parts
