"""Overlap-tile inference for full-scene HSI/MSI pairs."""
from __future__ import annotations

from typing import List
import torch
import torch.nn.functional as F


def _tile_starts(length: int, patch: int, stride: int) -> List[int]:
    if length <= patch:
        return [0]
    starts = list(range(0, length - patch + 1, stride))
    final = length - patch
    if starts[-1] != final:
        starts.append(final)
    return starts


def _pad_to_minimum(x: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    pad_h = max(0, target_h - x.shape[-2])
    pad_w = max(0, target_w - x.shape[-1])
    if pad_h == 0 and pad_w == 0:
        return x
    # Reflection requires each pad to be smaller than its input dimension.
    mode = "reflect" if x.shape[-2] > pad_h and x.shape[-1] > pad_w else "replicate"
    return F.pad(x, (0, pad_w, 0, pad_h), mode=mode)


@torch.inference_mode()
def infer_scene_tiled(
    model,
    hr_msi: torch.Tensor,
    lr_hsi: torch.Tensor,
    patch_size: int,
    scale_factor: int = 4,
    overlap: int = 32,
) -> torch.Tensor:
    """Run fixed-patch PSRF-DiffNet on a larger scene and blend overlaps.

    Args:
        model: an eval-mode Diffusion instance.
        hr_msi: [B, M, H, W].
        lr_hsi: [B, C, H/scale, W/scale].
        patch_size: fixed HR patch size used to construct the model.
        scale_factor: HR/LR spatial ratio.
        overlap: overlap in HR pixels; must be < patch_size.

    Returns:
        Fused HSI [B, C, H, W] cropped to the original scene extent.
    """
    if hr_msi.ndim != 4 or lr_hsi.ndim != 4:
        raise ValueError("hr_msi and lr_hsi must be BCHW tensors")
    if hr_msi.shape[0] != lr_hsi.shape[0]:
        raise ValueError("HR-MSI and LR-HSI batch sizes differ")
    if patch_size % scale_factor != 0:
        raise ValueError("patch_size must be divisible by scale_factor")
    if overlap < 0 or overlap >= patch_size:
        raise ValueError("overlap must satisfy 0 <= overlap < patch_size")

    b, _, original_h, original_w = hr_msi.shape
    expected_lr = (original_h // scale_factor, original_w // scale_factor)
    if original_h % scale_factor or original_w % scale_factor:
        raise ValueError("Full-scene HR dimensions must be divisible by scale_factor")
    if lr_hsi.shape[-2:] != expected_lr:
        raise ValueError(
            f"LR-HSI size {lr_hsi.shape[-2:]} does not match HR size / scale: {expected_lr}"
        )

    padded_h = max(original_h, patch_size)
    padded_w = max(original_w, patch_size)
    # Keep padded dimensions aligned to the spatial sampling factor.
    padded_h = ((padded_h + scale_factor - 1) // scale_factor) * scale_factor
    padded_w = ((padded_w + scale_factor - 1) // scale_factor) * scale_factor
    hr = _pad_to_minimum(hr_msi, padded_h, padded_w)
    lr = _pad_to_minimum(lr_hsi, padded_h // scale_factor, padded_w // scale_factor)

    stride = patch_size - overlap
    stride = max(scale_factor, (stride // scale_factor) * scale_factor)
    y_starts = _tile_starts(hr.shape[-2], patch_size, stride)
    x_starts = _tile_starts(hr.shape[-1], patch_size, stride)

    device, dtype = hr.device, hr.dtype
    channels = lr_hsi.shape[1]
    output = torch.zeros((b, channels, hr.shape[-2], hr.shape[-1]), device=device, dtype=torch.float32)
    weight_sum = torch.zeros((b, 1, hr.shape[-2], hr.shape[-1]), device=device, dtype=torch.float32)

    one_d = torch.hann_window(patch_size, periodic=False, device=device, dtype=torch.float32)
    window = torch.outer(one_d, one_d).clamp_min(1e-3)[None, None]

    for y in y_starts:
        for x in x_starts:
            y_lr = y // scale_factor
            x_lr = x // scale_factor
            p_lr = patch_size // scale_factor
            hr_patch = hr[..., y:y + patch_size, x:x + patch_size]
            lr_patch = lr[..., y_lr:y_lr + p_lr, x_lr:x_lr + p_lr]
            if hr_patch.shape[-2:] != (patch_size, patch_size) or lr_patch.shape[-2:] != (p_lr, p_lr):
                raise RuntimeError("Internal tiling error: extracted patch has an unexpected size")
            pred = model.super_resolution(hr_patch, lr_patch)
            output[..., y:y + patch_size, x:x + patch_size] += pred.float() * window
            weight_sum[..., y:y + patch_size, x:x + patch_size] += window

    output = output / weight_sum.clamp_min(1e-8)
    return output[..., :original_h, :original_w].to(dtype=dtype)
