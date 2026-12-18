"""Registered ablations sharing the PSRF V2 backbone and reverse sampler."""
import torch
from torch import nn
from torch.nn import functional as F

from diffusion import Diffusion


class PrincipalGuide(nn.Module):
    """Exact leading component of the centered MSI features, projected as in V2."""

    def forward(self, x):
        b, c, h, w = x.shape
        samples = x.flatten(2).transpose(1, 2)
        centered = samples - samples.mean(dim=1, keepdim=True)
        cov = centered.transpose(1, 2) @ centered / (h * w)
        # Only the leading eigenvector is used. Differentiating the entire
        # eigenbasis through eigh can produce 0/0 for repeated *lower* roots.
        with torch.no_grad():
            values, vectors = torch.linalg.eigh(cov)
            lead = vectors[:, :, -1:]
            pivot = lead.abs().argmax(dim=1, keepdim=True)
            lead = lead * lead.gather(1, pivot).sign()
        if cov.requires_grad:
            # First derivative dv = sum_j v_j (v_j^T dC v)/(lambda_max-lambda_j).
            # Suppress unresolved directions for tied/near-tied eigenvalues.
            others = vectors[:, :, :-1]
            gaps = values[:, -1:] - values[:, :-1]
            tol = values[:, -1:].abs().clamp_min(1.0) * 1e-6
            inv = torch.where(gaps > tol, gaps.clamp_min(1e-12).reciprocal(), 0.)
            delta = (cov - cov.detach()) @ lead
            lead = lead + others @ ((others.transpose(1, 2) @ delta) * inv.unsqueeze(-1))
        return (samples @ lead).reshape(b, 1, h, w).expand(-1, 256, -1, -1)


class RegisteredDiffusion(Diffusion):
    def __init__(self, backbone, args, hsi, msi):
        variant = args.psrf_variant
        beta_end = 0.002 if variant == "beta002" else 0.02
        super().__init__(backbone, patch_size=args.patch_size, scale_factor=args.scale_ratio,
                         in_ch_hsi=hsi, in_ch_msi=msi, timesteps=args.n_timestep,
                         beta_start=1e-4, beta_end=beta_end)
        self.architecture_id = f"PSRF-DiffNet-V3-{variant}-DDPM"
        self.overlap = 32 if variant == "overlap" else 0
        self.warm_terminal = variant == "beta002"
        guide = self.model.fusion.guided_filter
        guide.pca = PrincipalGuide()
        if variant != "pca":
            # Upstream: trainable cross-channel 3x3 filter initialized to ones.
            # Its dense initialization should not shift the training RNG.
            with torch.random.fork_rng(devices=[]):
                guide.box_filter = nn.Conv2d(256, 256, 3, padding=1, bias=False)
            nn.init.ones_(guide.box_filter.weight)

    @torch.no_grad()
    def super_resolution(self, hr_msi, lr_hsi, initial_noise=None, return_intermediates=False):
        if self.warm_terminal and initial_noise is None:
            # At beta_end=.002 alpha_bar_T is ~.122. Use LR observations only.
            up = F.interpolate(lr_hsi, size=hr_msi.shape[-2:], mode="bicubic", align_corners=False)
            initial_noise = (self.sqrt_alphas_cumprod[-1] * up +
                             self.sqrt_one_minus_alphas_cumprod[-1] * torch.randn_like(up))
        return super().super_resolution(hr_msi, lr_hsi, initial_noise, return_intermediates)
