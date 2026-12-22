"""Run the six fixed-rigid/random-local strengths on every held-out patch."""
from __future__ import annotations

import argparse
import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

import torch

from experiment_protocol import (
    DATASETS, MODES, REGISTERED_ONLY_METHODS, PSRF_HIF, add_psrf_options, psrf_run, ROOT, checkpoint_path, model_hidden_channels, resolve_model,
)
from emr_configuration import add_hidden_channels_argument, checkpoint_width, variant_suffix
from fixed_deformation_protocol import STRENGTHS, add_suite_args, run_fixed_suite
from comparison.NonRegSRNet.options import add_fit_args


def _load_evaluator(folder):
    path = ROOT / "comparison" / folder / "test_hsi_deformed.py"
    spec = importlib.util.spec_from_file_location(f"fixed_{folder.replace('-', '_')}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _emr(args, *, profile_modules=None):
    evaluator = _load_evaluator("EMR-Diff")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    args.hidden_channels = checkpoint_width(checkpoint, getattr(args, "hidden_channels", None))
    trainer = evaluator.build_trainer(args)
    trainer.verify_checkpoint_architecture(checkpoint, context=f"fixed test {args.checkpoint}")
    if checkpoint.get("dataset") != args.dataset:
        raise ValueError("checkpoint/test dataset mismatch")
    if int(checkpoint.get("state_channels", -1)) != trainer.state_channels:
        raise ValueError("checkpoint/test state-channel mismatch")
    if checkpoint.get("degradation_mode") != "physical":
        raise ValueError("fixed test requires a physical-degradation checkpoint")
    stage = checkpoint.get("training_stage")
    if args.mode == "mixed" and stage != "stage2_registered_deformed_mixed":
        raise ValueError("--mode mixed requires the stage-2 mixed checkpoint")
    if args.mode == "registered" and stage not in (None, "stage1_registered"):
        raise ValueError("--mode registered requires the stage-1 checkpoint")
    trainer.Net.load_state_dict(checkpoint["model_state_dict"], strict=True)
    trainer.Net.eval()
    test_set = trainer.test_dataloader.dataset
    p0 = test_set.degradation_operator.to(trainer.device)
    details = {"checkpoint_epoch": checkpoint.get("epoch"), "training_stage": stage,
               "architecture_id": checkpoint.get("architecture_id"),
               "backbone_width": checkpoint.get("backbone_width"),
               "registered_probability": checkpoint.get("registered_probability")}
    if profile_modules is not None:
        profile_modules.append(trainer.Net)
        details["diffusion_steps"] = trainer.num_timesteps
    return test_set, trainer._reconstruct, p0.degrade, trainer.device, details


def _uafl(args, *, profile_modules=None):
    evaluator = _load_evaluator("UAFL")
    cfg = evaluator.build_shared_cfg(args)
    _, _, test_set, info = evaluator.build_datasets(cfg, include_validation=True)
    evaluator.require_srf_weights(info)
    device = torch.device(args.device)
    model = evaluator.build_uafl(int(info["n_select_bands"])).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    train_args = checkpoint.get("args")
    if not isinstance(train_args, dict):
        raise ValueError("UAFL checkpoint must record training args for protocol verification")
    for name in ("dataset", "image_size", "patch_size", "stride", "scale_ratio",
                 "degradation_mode", "mtf_nyquist", "psf_truncate"):
        if name in train_args and train_args[name] != getattr(args, name):
            raise ValueError(f"UAFL checkpoint/test mismatch: {name}")
    if args.mode == "registered":
        if train_args.get("train_misalignment_mode") != "registered":
            raise ValueError("--mode registered requires the registered UAFL checkpoint")
    elif (train_args.get("train_misalignment_mode") is not None
          or "validation_cases" not in train_args or "max_local_px" not in train_args):
        raise ValueError("--mode mixed requires an HSI-deformed mixed checkpoint, not legacy MSI-warp weights")
    model.load_state_dict(checkpoint.get("model", checkpoint), strict=True)
    model.eval()
    p0 = test_set.degradation_operator.to(device)

    def predict(lr_hsi, hr_msi):
        return model(evaluator.upsample_lr_hsi(lr_hsi, hr_msi.shape[-2:]), hr_msi)

    if profile_modules is not None:
        profile_modules.append(model)
    details = {"checkpoint_epoch": checkpoint.get("epoch"),
               "training_stage": args.mode, "registered_probability": train_args.get("registered_probability")}
    return test_set, predict, p0.degrade, device, details


def _clsnet(args):
    from comparison.CLSNet.model import architecture_metadata
    from comparison.CLSNet.common import (
        build_shared_cfg, model_for_info, load_checkpoint, resolve_device,
    )
    from data_loader import build_datasets
    _, _, test_set, info = build_datasets(build_shared_cfg(args), include_validation=True)
    device = resolve_device(args.device)
    model = model_for_info(info, args, device)
    state = load_checkpoint(args.checkpoint, model, args, expected_stage=args.mode)
    model.eval()
    p0 = test_set.degradation_operator.to(device)
    details = {"checkpoint_epoch": state["epoch"], "training_stage": state["training_stage"],
               "registered_probability": state.get("registered_probability"),
               **architecture_metadata(model)}
    return test_set, model, p0.degrade, device, details


def _drtnet(args):
    from comparison.DRTNet.model import architecture_metadata
    from comparison.DRTNet.common import (
        build_shared_cfg, model_for_info, load_checkpoint, resolve_device,
    )
    from data_loader import build_datasets
    _, _, test_set, info = build_datasets(build_shared_cfg(args), include_validation=True)
    device = resolve_device(args.device)
    model = model_for_info(info, args, device)
    state = load_checkpoint(args.checkpoint, model, args, expected_stage=args.mode)
    model.eval()
    p0 = test_set.degradation_operator.to(device)
    details = {"checkpoint_epoch": state["epoch"], "training_stage": state["training_stage"],
               "registered_probability": state.get("registered_probability"),
               **architecture_metadata(model)}
    return test_set, model, p0.degrade, device, details


def _psrt(args):
    evaluator = _load_evaluator("PSRT")
    test_set, model, p0, device, state = evaluator.build_test_components(
        args, expected_stage=args.mode
    )
    details = {
        "checkpoint_epoch": int(state["epoch"]),
        "training_stage": state["training_stage"],
        "architecture_id": state["architecture_id"],
        "upstream_source_sha": state.get("upstream_source_sha"),
        "hsi_channels": state["hsi_channels"],
        "msi_channels": state["msi_channels"],
        "sensor_fingerprint": state["sensor_fingerprint"],
        "registered_probability": state.get("registered_probability"),
        "model_args": state.get("model_args"),
    }
    return test_set, model, p0.degrade, device, details


def _sarfm(args):
    evaluator = _load_evaluator("SA-RFM")
    test_set, model, p0, device, state = evaluator.build_test_components(
        args, expected_stage=args.mode
    )
    details = {
        "checkpoint_epoch": int(state["epoch"]),
        "training_stage": state["training_stage"],
        "architecture_id": state["architecture_id"],
        "upstream_blob_sha": state.get("upstream_blob_sha"),
        "hsi_channels": state["hsi_channels"],
        "msi_channels": state["msi_channels"],
        "sensor_fingerprint": state["sensor_fingerprint"],
        "registered_probability": state.get("registered_probability"),
        "ode_steps": model.ode_steps,
        "lambda_otd": state.get("args", {}).get("lambda_otd"),
    }
    return test_set, model, p0.degrade, device, details


def _pmi_rfconet(args):
    from importlib import import_module
    evaluator = import_module("comparison.PMI-RFCoNet.test_hsi_deformed")
    test_set, model, p0, device, state = evaluator.build_test_components(
        args, expected_stage=args.mode
    )
    details = {name: state.get(name) for name in (
        "architecture_id", "upstream_blob_sha", "upstream_commit", "training_stage",
        "hsi_channels", "msi_channels", "model_args", "sensor_fingerprint", "registered_probability",
    )}
    details["checkpoint_epoch"] = int(state["epoch"])
    return test_set, model, p0.degrade, device, details


def _psrf_hiftool(args):
    args.psrf_variant = "hiftool"
    args.n_timestep = 8
    return _psrf(args)


def _psrf(args):
    evaluator = _load_evaluator(resolve_model("PSRF").folder)
    cfg = evaluator.build_shared_cfg(args)
    _, _, test_set, info = evaluator.build_datasets(cfg, include_validation=True)
    device = evaluator.resolve_device(args.device)
    model = evaluator.build_model(info, args, device)
    stage = "registered" if args.mode == "registered" else "mixed"
    state = evaluator.load_psrf_checkpoint(
        args.checkpoint, model, args, expected_stage=stage
    )
    model.eval()
    p0 = test_set.degradation_operator.to(device)

    def predict(lr_hsi, hr_msi):
        return evaluator.predict(model, lr_hsi, hr_msi)

    details = {
        "checkpoint_epoch": state.get("epoch"),
        "training_stage": state.get("training_stage"),
        "architecture_id": state.get("architecture_id"),
        "hsi_channels": state.get("hsi_channels"),
        "msi_channels": state.get("msi_channels"),
        "sample_steps": model.num_timesteps,
        **({"inference_mode": model.inference_mode} if hasattr(model, "inference_mode") else {}),
        "sampler": getattr(model, "sampler", "DDPM"),
        "sensor_fingerprint": state.get("sensor_fingerprint"),
        "registered_probability": state.get("registered_probability"),
    }
    return test_set, predict, p0.degrade, device, details



def _moepnp(args):
    evaluator = _load_evaluator("MoE-PNP")
    test_set, model, degradation, device, checkpoint = evaluator.build_test_components(
        args, expected_stage=args.mode
    )
    details = {
        "checkpoint_epoch": checkpoint.get("epoch"),
        "training_stage": checkpoint.get("training_stage"),
        "architecture_id": checkpoint.get("architecture_id"),
        "hsi_channels": checkpoint.get("hsi_channels"),
        "msi_channels": checkpoint.get("msi_channels"),
        "sensor_fingerprint": checkpoint.get("sensor_fingerprint"),
        "registered_probability": checkpoint.get("registered_probability"),
    }
    return test_set, model, degradation.degrade, device, details


def _m2dtn(args):
    from comparison.M2DTN.model import architecture_metadata
    from comparison.M2DTN.common import (
        build_shared_cfg, model_for_info, load_checkpoint, resolve_device,
    )
    from data_loader import build_datasets
    _, _, test_set, info = build_datasets(build_shared_cfg(args), include_validation=True)
    device = resolve_device(args.device)
    model = model_for_info(info, args, device)
    state = load_checkpoint(args.checkpoint, model, args, expected_stage=args.mode)
    model.eval()
    p0 = test_set.degradation_operator.to(device)
    details = {
        "checkpoint_epoch": state["epoch"],
        "training_stage": state["training_stage"],
        "registered_probability": state.get("registered_probability"),
        **architecture_metadata(model),
    }
    return test_set, model, p0.degrade, device, details


def _irarf(args):
    evaluator = _load_evaluator("IR-ArF")
    test_set, model, p0, device, state = evaluator.build_test_components(
        args, expected_stage=args.mode
    )

    def predict(lr_hsi, hr_msi):
        return model(hr_msi, lr_hsi, hr_msi.shape[-1])[0]

    details = {
        "checkpoint_epoch": state.get("epoch"),
        "training_stage": state.get("stage"),
        "hsi_channels": state.get("model_args", {}).get("bands"),
        "msi_channels": state.get("model_args", {}).get("msi_channels"),
        "registered_probability": state.get("args", {}).get("registered_probability"),
    }
    return test_set, predict, p0.degrade, device, details


def _nonregsrnet(args):
    from comparison.NonRegSRNet.test_hsi_deformed import build_test_components
    test_set, predict, p0, device, details = build_test_components(args)
    return test_set, predict, p0.degrade, device, details


# Future comparison methods supply the same five values; the entire strength
# schedule, full-split traversal, local-field RNG and metrics stay shared.
MODEL_BUILDERS = {"EMR-Diff": _emr, "UAFL": _uafl, "CLSNet": _clsnet, "DRTNet": _drtnet, "PSRF-DiffNet": _psrf, PSRF_HIF: _psrf_hiftool, "SA-RFM": _sarfm, "PSRT": _psrt, "PMI-RFCoNet": _pmi_rfconet, "MoE-PNP": _moepnp, "M2DTN": _m2dtn, "IR&ArF": _irarf, "NonRegSRNet": _nonregsrnet}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    add_psrf_options(p)
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--mode", choices=MODES, default="mixed",
                   help="Checkpoint training stage; both modes are tested at all selected strengths")
    p.add_argument("--checkpoint", default="")
    p.add_argument("--training_batch", type=int, help="Select PSRF-HIFTool training run")
    add_hidden_channels_argument(p)
    add_fit_args(p)
    p.add_argument("--data_root", default="./data/raw")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--control_grid", type=int, default=5)
    p.add_argument("--min_jacobian", type=float, default=0.5)
    p.add_argument("--dry_run", action="store_true")
    add_suite_args(p)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    adapter = psrf_run(resolve_model(args.model), width=args.psrf_width, schedule=args.psrf_schedule)
    if adapter.canonical == PSRF_HIF:
        adapter = psrf_run(adapter, batch=args.training_batch)
        args.training_batch = adapter.psrf_batch
        args.psrf_width = adapter.psrf_width
    elif args.training_batch is not None:
        raise ValueError("--training_batch requires PSRF-HIFTool")
    if adapter.canonical in REGISTERED_ONLY_METHODS:
        raise ValueError(f"{adapter.canonical} is Registered-only; use test.py --mode registered")
    model_hidden_channels(adapter, args.hidden_channels)
    if adapter.canonical not in MODEL_BUILDERS:
        raise ValueError(f"Register a fixed-test model builder for {adapter.canonical}")
    pairwise = adapter.canonical == "NonRegSRNet"
    if pairwise and args.checkpoint:
        raise ValueError("NonRegSRNet does not use a pretrained checkpoint; use --nonreg_cache_dir")
    args.checkpoint = "" if pairwise else str(Path(args.checkpoint).resolve() if args.checkpoint
                          else checkpoint_path(adapter, args.dataset, args.mode, args.hidden_channels))
    args.data_root = str(Path(args.data_root).resolve())
    if not args.output_dir:
        deformation_tag = (
            f"{args.local_deformation}_a{args.tarc_alpha:g}_s{args.tarc_sigma_hr_px:g}"
            if args.local_deformation.startswith("tarc") else args.local_deformation
        )
        args.output_dir = str(ROOT / "comparison" / adapter.folder / "outputs" / "fixed_deformation"
                              / args.dataset
                              / f"{args.mode}_{deformation_tag}_seed{args.seed}_cases{args.cases}_eval{args.eval_seed}{variant_suffix(args.hidden_channels)}")
    # The training/sensor protocol remains fixed; test strength never changes
    # network architecture or the geometry-estimator's training-time bounds.
    args.image_size, args.patch_size, args.stride, args.scale_ratio = 128, 64, 32, 4
    args.degradation_mode, args.mtf_nyquist, args.psf_truncate = "physical", 0.2, 3.0
    print(json.dumps({"model": adapter.canonical, "dataset": args.dataset, "mode": args.mode,
                      "checkpoint": args.checkpoint, "output_dir": args.output_dir,
                      "strengths": [asdict(STRENGTHS[i-1]) for i in args.levels]}, indent=2), flush=True)
    if args.cases < 1 or len(set(args.levels)) != len(args.levels):
        raise ValueError("cases must be >=1 and levels must be distinct")
    if args.dry_run:
        return
    if not pairwise and not Path(args.checkpoint).is_file():
        raise FileNotFoundError(args.checkpoint)
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; pass --device cpu for CPU testing")
    torch.manual_seed(args.seed)
    test_set, predict, degrade, device, details = MODEL_BUILDERS[adapter.canonical](args)
    run_fixed_suite(
        test_set, predict, degrade, device=device, output_dir=args.output_dir,
        metadata={"method": adapter.canonical, "dataset": args.dataset, "mode": args.mode,
                  "checkpoint": args.checkpoint, "data_root": args.data_root,
                  "degradation": "physical", "mtf_nyquist": 0.2, "psf_truncate": 3.0, **details},
        cases=args.cases, seed=args.seed, eval_seed=args.eval_seed, levels=args.levels,
        control_grid=args.control_grid, min_jacobian=args.min_jacobian,
        local_deformation=args.local_deformation,
        elastic_sigma_hr_px=args.elastic_sigma_hr_px,
        elastic_truncate=args.elastic_truncate,
        tarc_alpha=args.tarc_alpha,
        tarc_sigma_hr_px=args.tarc_sigma_hr_px,
    )


if __name__ == "__main__":
    main()
