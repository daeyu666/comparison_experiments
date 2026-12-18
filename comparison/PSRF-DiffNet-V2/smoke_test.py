"""Small CPU/GPU smoke test: one training backward pass and a short reverse chain."""
import torch

from diffusion import Diffusion
from network import CCFnet
from tiling import infer_scene_tiled


def main():
    torch.manual_seed(7)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    batch, hsi_bands, msi_bands, patch, scale = 1, 8, 4, 16, 4
    gt = torch.rand(batch, hsi_bands, patch, patch, device=device)
    msi = torch.rand(batch, msi_bands, patch, patch, device=device)
    lr = torch.rand(batch, hsi_bands, patch // scale, patch // scale, device=device)

    backbone = CCFnet(patch_size=patch, in_ch_msi=msi_bands, in_ch_hsi=hsi_bands)
    model = Diffusion(
        backbone,
        patch_size=patch,
        in_ch_hsi=hsi_bands,
        in_ch_msi=msi_bands,
        scale_factor=scale,
        timesteps=4,
        beta_start=1e-4,
        beta_end=0.02,
    ).to(device)

    model.train()
    loss = model(gt, msi, lr)
    loss.backward()
    frn_grad = model.model.fine_registration.attention.qkv_hsi.weight.grad
    if frn_grad is None or not torch.isfinite(frn_grad).all() or frn_grad.abs().sum().item() == 0:
        raise RuntimeError("AFR matching projection did not receive a finite non-zero gradient")
    print(f"forward/backward OK; loss={loss.item():.6f}; AFR grad norm={frn_grad.norm().item():.6f}")

    model.eval()
    # Count PCA calls during inference. The MSI-only S2CF guide is invariant
    # over the reverse chain and should be computed exactly once per batch.
    pca_module = model.model.fusion.guided_filter.pca
    original_forward = pca_module.forward
    call_count = {"n": 0}

    def counted_forward(*args, **kwargs):
        call_count["n"] += 1
        return original_forward(*args, **kwargs)

    pca_module.forward = counted_forward
    with torch.no_grad():
        output = model.super_resolution(msi, lr)
    pca_module.forward = original_forward
    if output.shape != gt.shape or not torch.isfinite(output).all():
        raise RuntimeError(f"Invalid sampling output: shape={tuple(output.shape)}")
    if call_count["n"] != 1:
        raise RuntimeError(f"Expected exactly one PCA call during inference, got {call_count['n']}")
    print(f"reverse sampling OK; output shape={tuple(output.shape)}; cached PCA calls={call_count['n']}")

    # Exercise overlap-tile inference on a scene larger than the fixed patch.
    scene_msi = torch.rand(batch, msi_bands, 24, 24, device=device)
    scene_lr = torch.rand(batch, hsi_bands, 6, 6, device=device)
    tiled = infer_scene_tiled(
        model, scene_msi, scene_lr, patch_size=patch,
        scale_factor=scale, overlap=8,
    )
    if tiled.shape != (batch, hsi_bands, 24, 24) or not torch.isfinite(tiled).all():
        raise RuntimeError(f"Invalid tiled inference output: {tuple(tiled.shape)}")
    print(f"overlap-tile inference OK; output shape={tuple(tiled.shape)}")


if __name__ == "__main__":
    main()
