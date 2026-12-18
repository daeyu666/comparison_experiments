"""Synthetic test for AFR displacement-to-grid sign convention.

Convention tested: offset = (matching MSI candidate coordinate) -
(query HSI coordinate). Since grid_sample performs backward sampling, the
source HSI coordinate for an MSI output location is q - offset.
"""
import torch
import torch.nn.functional as F


def warp(image: torch.Tensor, offset_x: float, offset_y: float, sign: float):
    b, _, h, w = image.shape
    theta = torch.zeros(b, 2, 3, device=image.device, dtype=image.dtype)
    theta[:, 0, 0] = 1.0
    theta[:, 1, 1] = 1.0
    identity = F.affine_grid(theta, image.shape, align_corners=False)
    offset = torch.zeros_like(identity)
    offset[..., 0] = offset_x * (2.0 / w)
    offset[..., 1] = offset_y * (2.0 / h)
    return F.grid_sample(
        image, identity + sign * offset,
        mode="bilinear", padding_mode="border", align_corners=False,
    )


def main():
    torch.manual_seed(3)
    h = w = 32
    reference = torch.rand(1, 1, h, w)
    shift_right = 2
    moving = torch.zeros_like(reference)
    moving[..., shift_right:] = reference[..., :-shift_right]

    # A moving HSI feature at p matches the fixed MSI candidate at p-2;
    # candidate-minus-query displacement is therefore offset_x = -2.
    candidate_offset_x = -float(shift_right)
    aligned_inverse = warp(moving, candidate_offset_x, 0.0, sign=-1.0)
    aligned_legacy = warp(moving, candidate_offset_x, 0.0, sign=+1.0)

    # Ignore boundary pixels affected by padding.
    valid = (..., slice(3, -3), slice(3, -3))
    err_inverse = (aligned_inverse[valid] - reference[valid]).abs().mean().item()
    err_legacy = (aligned_legacy[valid] - reference[valid]).abs().mean().item()
    print(f"inverse-sign MAE: {err_inverse:.8f}")
    print(f"legacy-add MAE:   {err_legacy:.8f}")
    if not err_inverse < err_legacy:
        raise RuntimeError("AFR sign convention test failed: inverse mapping did not align the synthetic shift")
    print("AFR displacement sign test passed (-1 is correct for candidate-minus-query offsets).")


if __name__ == "__main__":
    main()
