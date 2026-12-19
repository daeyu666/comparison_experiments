"""Paper-run adapter for the linear, width-64 PSRF-HIFTool hiftool_b8 runs."""
from pathlib import Path

from experiment_protocol import PSRF_HIF, checkpoint_path, resolve_model


def paper_checkpoint(dataset, stage="mixed", weights_root=None):
    adapter = resolve_model(PSRF_HIF)
    path = checkpoint_path(adapter, dataset, stage)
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


def paper_predictor(cfg, srf, device, *, initialized=False):
    """Use the official tiled prediction path on the shared, prebuilt observations."""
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
        evaluator.load_psrf_checkpoint(cfg.checkpoint, model, cfg, expected_stage=cfg.mode)
    model.eval()

    def predict(lr, msi):
        return evaluator.predict(model, lr, msi)

    details = dict(backbone_width=cfg.psrf_width, diffusion_steps=model.num_timesteps,
                   schedule=model.schedule, training_batch=cfg.training_batch,
                   patch_size=model.patch_size, architecture_id=model.architecture_id)
    return predict, [model], details
