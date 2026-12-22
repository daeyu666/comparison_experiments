"""Shared experiment helpers for the PSRF-DiffNet comparison."""

from __future__ import annotations

import hashlib
import random
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config import TrainConfig, get_dataset_configs  # noqa: E402
from diffusion import Diffusion
from network import CCFnet
from tiling import infer_scene_tiled
from experiment_protocol import DATASETS, add_psrf_options  # noqa: E402
from comparison.UAFL.common import require_srf_weights  # noqa: E402
from comparison.UAFL.hsi_deformation import (  # noqa: E402
    make_deformed_lr_hsi, sample_synthetic_geometry, sample_training_geometry_batch,
)


def add_data_args(parser) -> None:
    add_psrf_options(parser)
    parser.add_argument("--dataset", choices=DATASETS, default="PaviaU")
    parser.add_argument("--data_root", default="./data/raw")
    for name, default in (("image_size", 128), ("patch_size", 64), ("stride", 32), ("scale_ratio", 4)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--degradation_mode", choices=["physical", "gaussian_bicubic"], default="physical")
    parser.add_argument("--degradation_sigma", type=float, default=2.0)
    parser.add_argument("--degradation_kernel_size", type=int, default=5)
    parser.add_argument("--mtf_nyquist", type=float, default=0.2)
    parser.add_argument("--psf_truncate", type=float, default=3.0)
    parser.add_argument("--msi_mode", choices=["srf"], default="srf")
    parser.add_argument("--srf_path", default="")
    parser.add_argument("--wavelength_root", default="./data/wavelengths")
    parser.add_argument("--wavelength_path", default="")
    parser.add_argument("--srf_interp", choices=["pchip", "linear"], default="pchip")
    parser.add_argument("--srf_band_set", default="auto")
    parser.add_argument("--device", default="cuda:0")


def add_geometry_args(parser) -> None:
    parser.add_argument("--max_translation", type=float, default=4.0)
    parser.add_argument("--max_rotation_deg", type=float, default=2.0)
    parser.add_argument("--max_local_px", type=float, default=4.0)
    parser.add_argument("--control_grid", type=int, default=5)
    parser.add_argument("--min_jacobian", type=float, default=0.5)
    parser.add_argument("--registered_probability", type=float, default=0.10)


def make_generator(device, seed: int) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(int(seed))


def geometry_kwargs(args) -> Dict[str, float]:
    return {
        "max_translation": float(args.max_translation),
        "max_rotation_deg": float(args.max_rotation_deg),
        "max_local_px": float(args.max_local_px),
        "control_grid": int(args.control_grid),
        "min_jacobian": float(args.min_jacobian),
    }


def deformed_observation(gt: torch.Tensor, p0, args, generator: torch.Generator, *, mixed: bool):
    """Formal shared protocol: warp HR-HSI before P0; leave HR-MSI untouched."""
    if not mixed:
        return p0.degrade(gt), int(gt.shape[0])
    identity = torch.rand(gt.shape[0], device=gt.device, generator=generator) < float(args.registered_probability)
    if bool(identity.all()):
        return p0.degrade(gt), int(identity.sum().item())
    geometry = sample_training_geometry_batch(
        gt.shape[0], *gt.shape[-2:], device=gt.device, dtype=gt.dtype,
        generator=generator, **geometry_kwargs(args),
    )
    warped = make_deformed_lr_hsi(gt, geometry, p0)
    if bool(identity.any()):
        warped = torch.where(identity[:, None, None, None], p0.degrade(gt), warped)
    return warped, int(identity.sum().item())


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if str(requested).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; pass --device cpu for a CPU check")
    return torch.device(requested)


def build_shared_cfg(args) -> TrainConfig:
    """Build the root comparison_experiments data configuration."""
    cfg = TrainConfig()
    cfg.datasets = get_dataset_configs()
    for name in (
        "dataset",
        "data_root",
        "image_size",
        "patch_size",
        "stride",
        "scale_ratio",
        "degradation_mode",
        "degradation_sigma",
        "degradation_kernel_size",
        "mtf_nyquist",
        "psf_truncate",
        "msi_mode",
        "srf_path",
        "wavelength_root",
        "wavelength_path",
        "srf_interp",
        "srf_band_set",
        "batch_size",
        "num_workers",
        "seed",
        "device",
    ):
        if hasattr(args, name):
            setattr(cfg, name, getattr(args, name))
    dataset_cfg = cfg.datasets[cfg.dataset]
    cfg.n_select_bands = dataset_cfg.n_select_bands
    cfg.validation_size = int(cfg.image_size)
    return cfg


def build_model(info, args, device):
    hsi, msi = int(info["n_bands"]), int(info["n_select_bands"])
    if getattr(args, "psrf_variant", None) == "hiftool":
        from psrf_hiftool import RegisteredHIFTool
        model = RegisteredHIFTool(args, hsi, msi).to(device)
    elif getattr(args, "psrf_variant", None) == "paper":
        from psrf_v4 import PaperDiffusion
        model = PaperDiffusion(args, hsi, msi).to(device)
    else:
        backbone = CCFnet(patch_size=args.patch_size, in_ch_hsi=hsi, in_ch_msi=msi, offset_sign=-1.0)
        if getattr(args, "psrf_variant", None):
            from psrf_v3 import RegisteredDiffusion
            model = RegisteredDiffusion(backbone, args, hsi, msi).to(device)
        else:
            model = Diffusion(
                backbone, patch_size=args.patch_size, scale_factor=args.scale_ratio,
                in_ch_hsi=hsi, in_ch_msi=msi, timesteps=getattr(args, "n_timestep", 2000),
                beta_start=1e-4, beta_end=0.02,
            ).to(device)
    model.sensor_fingerprint = hashlib.sha256(
        require_srf_weights(info).detach().cpu().numpy().tobytes()
    ).hexdigest()
    return model


def predict(model, lr_hsi, hr_msi):
    model.eval()
    if getattr(model, "inference_mode", None) == "full_scene":
        # Keep the trained registration grid. The sampler follows the actual MSI extent.
        scale = model.scale_factor
        if (lr_hsi.ndim != 4 or hr_msi.ndim != 4 or lr_hsi.shape[0] != hr_msi.shape[0]
                or tuple(n * scale for n in lr_hsi.shape[-2:]) != hr_msi.shape[-2:]):
            raise ValueError("Expected paired BCHW tensors with matching LR/HR spatial scale")
        return model.super_resolution(hr_msi, lr_hsi)
    return infer_scene_tiled(model, hr_msi, lr_hsi, model.patch_size, model.scale_factor,
                             overlap=getattr(model, "overlap", 0))
