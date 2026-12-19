import json
import subprocess

import pytest
import torch

import experiment_protocol as protocol
import train_psrf_queue as queue


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "ROOT", tmp_path)
    monkeypatch.setattr(protocol, "ROOT", tmp_path)

    def save(dataset, mode, epoch, schedule="linear"):
        run = protocol.psrf_run(protocol.resolve_model(protocol.PSRF_HIF), schedule=schedule)
        folder = protocol.checkpoint_dir(run, dataset, mode)
        folder.mkdir(parents=True, exist_ok=True)
        args = dict(dataset=dataset, epochs=5, batch_size=8, psrf_schedule=schedule)
        (folder / "run_protocol.txt").write_text(json.dumps({"arguments": args}))
        state = dict(method=protocol.PSRF_HIF, args=args, training_stage=mode,
                     epoch=epoch - 1, model={"weight": torch.ones(1)})
        torch.save(state, folder / "last.pth.tar")
        torch.save(state, folder / "best.pth.tar")
        return folder
    return save


def test_wait_resume_and_repeat(setup, monkeypatch):
    save = setup
    folder = save("Chikusei", "registered", 4, "cosine")
    save("Botswana", "registered", 5)
    save("Houston13", "registered", 2)
    calls = []
    waits = []

    def tick(seconds):
        assert not calls
        waits.append(seconds)
        if len(waits) == 1:
            (folder / "last.pth.tar").write_bytes(b"")
        else:
            save("Chikusei", "registered", 5, "cosine")

    def launch(cmd, cwd, check):
        opts = dict(zip(cmd[3::2], cmd[4::2]))
        dataset, mode = opts["--dataset"], opts["--mode"]
        assert check and cwd == queue.ROOT
        assert opts["--psrf_schedule"] == ("cosine" if dataset == "Chikusei" else "linear")
        if (dataset, mode) == ("Houston13", "registered"):
            assert opts["--resume"] == "auto" and opts["--epochs"] == "5"
        else:
            assert "--resume" not in opts
        calls.append((dataset, mode))
        save(dataset, mode, 5, opts["--psrf_schedule"])

    monkeypatch.setattr(queue.time, "sleep", tick)
    monkeypatch.setattr(queue.subprocess, "run", launch)
    queue.main([])
    queue.main([])
    assert waits == [30, 30]
    assert calls == [("Chikusei", "mixed"), ("Houston13", "registered"),
                     ("Houston13", "mixed"), ("Botswana", "mixed")]


def test_stop_on_failure(setup, monkeypatch):
    setup("Chikusei", "registered", 5)
    calls = []

    def fail(cmd, **kwargs):
        calls.append(cmd)
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(queue.subprocess, "run", fail)
    queue.main(["--dry_run"])
    assert not calls
    with pytest.raises(subprocess.CalledProcessError):
        queue.main([])
    assert len(calls) == 1
