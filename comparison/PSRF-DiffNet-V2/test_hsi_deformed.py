"""Unified PSRF-DiffNet test adapter for registered and mixed checkpoints."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from experiment_protocol import PSRF_VARIANTS, psrf_method
from common import (  # noqa: E402
    add_data_args,
    add_geometry_args,
    build_shared_cfg,
    geometry_kwargs,
    make_deformed_lr_hsi,
    make_generator,
    build_model,
    predict,
    resolve_device,
    sample_synthetic_geometry,
    set_seed,
)
from data_loader import build_datasets  # noqa: E402
from metrics import calc_metrics  # noqa: E402

# Load this directory's trainer by exact path. A plain "from train import"
# could resolve the repository-root launcher when this file is run directly.
_train_spec = importlib.util.spec_from_file_location(
    "psrf_diffnet_train_module", THIS_DIR / "train.py"
)
if _train_spec is None or _train_spec.loader is None:
    raise ImportError("Unable to load PSRF-DiffNet train.py")
_train_module = importlib.util.module_from_spec(_train_spec)
sys.modules[_train_spec.name] = _train_module
_train_spec.loader.exec_module(_train_module)
ARCHITECTURE_ID = _train_module.ARCHITECTURE_ID
load_checkpoint = _train_module.load_checkpoint


def parser(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_data_args(p)
    add_geometry_args(p)
    p.add_argument("--psrf_variant", choices=(*PSRF_VARIANTS, "paper", "hiftool"))
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--cases", type=int, default=10)
    p.add_argument("--eval_seed", type=int, default=1234)
    p.add_argument("--checkpoint", default="")
    p.add_argument("--test_mode", choices=["registered_only", "registered_and_warp"], default="registered_and_warp")
    p.add_argument("--output_json", default="")
    p.add_argument("--n_timestep", type=int, default=2000)
    p.add_argument("--max_samples", type=int, default=0)
    p.add_argument("--training_batch", type=int, default=4)
    return p.parse_args(argv)


def load_psrf_checkpoint(path, model, args, *, expected_stage):
    state = load_checkpoint(path, model, args, expected_stage=expected_stage)
    if state.get("architecture_id") != getattr(model, "architecture_id", ARCHITECTURE_ID):
        raise ValueError("PSRF-DiffNet architecture metadata mismatch")
    return state


def main(argv=None):
    args = parser(argv)
    if args.psrf_variant and not args.checkpoint:
        raise ValueError("PSRF variants require an explicit checkpoint")
    if args.psrf_variant not in (None, "hiftool") and args.test_mode != "registered_only":
        raise ValueError("Use the root PSRF-V3/V4/HIFTool registered test launcher")
    if args.test_mode == "registered_and_warp" and args.cases < 1:
        raise ValueError("--cases must be >=1")
    if args.max_samples < 0:
        raise ValueError("--max_samples must be nonnegative")
    if (args.image_size, args.patch_size, args.stride, args.scale_ratio) != (128, 64, 32, 4):
        raise ValueError("Unified synthetic test protocol is fixed at image_size=128, patch_size=64, stride=32, scale_ratio=4")

    set_seed(args.seed)
    device = resolve_device(args.device)
    _, _, test_set, info = build_datasets(build_shared_cfg(args), include_validation=True)
    if len(test_set) == 0:
        raise ValueError("PSRF-DiffNet test split is empty")
    p0 = test_set.degradation_operator.to(device)
    model = build_model(info, args, device)
    stage = "registered" if args.test_mode == "registered_only" else "mixed"
    if not args.checkpoint:
        args.checkpoint = str(THIS_DIR / "checkpoints" / ("physical" if stage == "registered" else "hsi_warp_final") / args.dataset / "best.pth.tar")
    state = load_psrf_checkpoint(args.checkpoint, model, args, expected_stage=stage)
    state = {k: state.get(k) for k in ("epoch", "sensor_fingerprint")}
    model.eval()
    print(f"PSRF_DIFFNET_TEST stage={stage} epoch={state['epoch']} checkpoint={args.checkpoint}", flush=True)

    registered_rows, warp_rows, per_case = [], [], []
    geometry_gen = make_generator(device, args.seed + 70000)
    with torch.no_grad():
        # Keep diffusion initialization deterministic and independent from the
        # random geometry used to synthesize the LR-HSI observation.
        torch.manual_seed(args.eval_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.eval_seed)
        for sample_idx in range(min(args.max_samples or len(test_set), len(test_set))):
            item = test_set[sample_idx]
            gt = item["gt"].unsqueeze(0).to(device, dtype=torch.float32)
            msi = item["hr_msi"].unsqueeze(0).to(device, dtype=torch.float32)
            lr_registered = p0.degrade(gt)
            pred = predict(model, lr_registered, msi)
            reg = calc_metrics(pred, gt, args.scale_ratio)
            registered_rows.append(reg)

            if stage == "mixed":
                for case_idx in range(args.cases):
                    geometry = sample_synthetic_geometry(
                        *gt.shape[-2:], device=device, dtype=gt.dtype,
                        generator=geometry_gen, local_strength_min_fraction=0.0,
                        local_strength_max_fraction=1.0, **geometry_kwargs(args),
                    )
                    lr_warped = make_deformed_lr_hsi(gt, geometry, p0)
                    pred_warped = predict(model, lr_warped, msi)
                    metrics = calc_metrics(pred_warped, gt, args.scale_ratio)
                    warp_rows.append(metrics)
                    per_case.append({
                        "sample": sample_idx + 1,
                        "case": case_idx + 1,
                        "dx_hr_px": float(geometry.dx.item()),
                        "dy_hr_px": float(geometry.dy.item()),
                        "rotation_deg": float(geometry.theta_deg.item()),
                        "local_max_hr_px": float(torch.linalg.vector_norm(geometry.local_field, dim=1).amax().item()),
                        "metrics": metrics,
                    })

    def average(rows):
        if not rows:
            return None
        return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}

    result = {
        "method": psrf_method(getattr(args, "psrf_variant", None)),
        "architecture_id": getattr(model, "architecture_id", ARCHITECTURE_ID),
        "dataset": args.dataset,
        "stage": stage,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_epoch": int(state["epoch"]),
        "sensor_fingerprint": state.get("sensor_fingerprint"),
        "sampler": getattr(model, "sampler", "DDPM"),
        "sample_steps": model.num_timesteps,
        "inference_mode": getattr(model, "inference_mode", "tiled"),
        "registered": average(registered_rows),
        "warp": average(warp_rows),
        "per_case": per_case,
        "arguments": vars(args),
    }
    print(json.dumps({k: v for k, v in result.items() if k != "per_case"}, indent=2), flush=True)
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Saved PSRF-DiffNet test results: {out}", flush=True)
    return result


if __name__ == "__main__":
    main()
