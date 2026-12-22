"""Paper-run adapter for the linear, width-64 PSRF-HIFTool hiftool_b8 runs."""
from pathlib import Path

from experiment_protocol import PSRF_HIF, checkpoint_path, resolve_model


def paper_checkpoint(dataset, stage="mixed", weights_root=None, *, filename=None):
    adapter = resolve_model(PSRF_HIF)
    path = checkpoint_path(adapter, dataset, stage)
    if filename is not None:
        path = path.with_name(filename)
    if path.is_file() or weights_root is None:
        return path
    # Support copies of the entire run under the existing figure archive.
    root = Path(weights_root)
    rel = Path("checkpoints") / path.parent.parent.name / dataset / path.name
    for run in (root / adapter.folder, root / "hiftool_b8", root / "PSRF-HIFTool-checkpoints" / "hiftool_b8", root):
        candidate = run / rel
        if candidate.is_file():
            return candidate
    return path


def mixed_epoch_checkpoint(dataset, epoch, weights_root, override=None):
    """Old runs may still retain the requested epoch in best or last."""
    import torch

    candidates = [Path(override)] if override else [
        paper_checkpoint(dataset, weights_root=weights_root, filename=name)
        for name in (f"epoch_{epoch}.pth.tar", "best.pth.tar", "last.pth.tar")
    ]
    available = []
    for path in candidates:
        if not path.is_file():
            continue
        state = torch.load(path, map_location="meta", weights_only=False)
        actual = int(state["epoch"]) + 1
        if state.get("method") != PSRF_HIF or state.get("training_stage") != "mixed" or state["args"]["dataset"] != dataset:
            raise ValueError(f"Expected {dataset} mixed PSRF-HIFTool weights in {path}")
        if actual == epoch:
            return path.resolve()
        available.append(f"{path.name}={actual}")
    raise FileNotFoundError(f"No {dataset} mixed epoch {epoch} at {candidates[0]}. "
                            f"Other saved epochs: {', '.join(available) or 'none'}")


def paper_predictor(cfg, srf, device, *, initialized=False, expected_epoch=None):
    """Run one full-scene reconstruction on the shared observations."""
    from test_fixed_deformation import _load_evaluator

    evaluator = _load_evaluator(resolve_model("PSRF").folder)
    cfg.psrf_variant = "hiftool"
    cfg.training_batch = 8
    cfg.psrf_width = 64
    cfg.psrf_schedule = "linear"
    cfg.n_timestep = 8
    info = {"n_bands": srf.shape[1], "n_select_bands": srf.shape[0], "srf_weights": srf}
    model = evaluator.build_model(info, cfg, device)
    if not initialized:
        state = evaluator.load_psrf_checkpoint(cfg.checkpoint, model, cfg, expected_stage=cfg.mode)
        if expected_epoch is not None and int(state["epoch"]) + 1 != expected_epoch:
            raise ValueError(f"Loaded checkpoint does not match requested epoch {expected_epoch}")
    model.eval()

    def predict(lr, msi):
        return evaluator.predict(model, lr, msi)

    details = dict(inference_mode=model.inference_mode, backbone_width=cfg.psrf_width, diffusion_steps=model.num_timesteps,
                   schedule=model.schedule, training_batch=cfg.training_batch,
                   patch_size=model.patch_size, architecture_id=model.architecture_id)
    return predict, [model], details
