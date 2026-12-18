"""Paper-oriented PSRF-DiffNet variant. Equation numbers refer to Qu et al. (2025)."""
import torch
from torch import nn
import torch.nn.functional as F

from diffusion import Diffusion
from network import ConvGuidedFilter, ResBlock
from psrf_v3 import PrincipalGuide


class AffineAttention(nn.Module):
    """Eq. 15: MSI queries, HSI keys, affine regression from the attention map."""
    def __init__(self, side, dim=256):
        super().__init__()
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.linear = nn.Linear(side**4, 6)
        nn.init.zeros_(self.linear.weight)
        with torch.no_grad():
            self.linear.bias.copy_(torch.eye(2, 3).flatten())

    def forward(self, hsi, msi):
        scores = self.query(msi) @ self.key(hsi).transpose(1, 2)
        weights = (scores * hsi.shape[-1]**-0.5).softmax(-1)
        return self.linear(weights.flatten(1))


class SharedAFR(nn.Module):
    """One set of matching weights, two distinct deformation fields (Fig. 3)."""
    def __init__(self, bands, msi_bands, dim=64):
        super().__init__()
        # A 3x3 convolution is a linear projection of each local patch.
        self.query = nn.Conv2d(bands, dim, 3, padding=1)
        self.key = nn.Conv2d(msi_bands, dim, 3, padding=1)
        # Center first ensures that ties keep the pixel at its current location.
        order = [4, 0, 1, 2, 3, 5, 6, 7, 8]
        self.register_buffer("order", torch.tensor(order))
        self.register_buffer("offsets", torch.tensor(
            [(i % 3 - 1, i // 3 - 1) for i in order], dtype=torch.float32))

    def prepare(self, y):
        b, _, h, w = y.shape
        k = self.key(y)
        keys = F.unfold(k, 3, padding=1).reshape(b, k.shape[1], 9, h*w)
        mask = F.unfold(y.new_ones(1, 1, h, w), 3, padding=1).bool()
        grid = F.affine_grid(torch.eye(2, 3, device=y.device, dtype=y.dtype)[None],
                             (1, 1, h, w), align_corners=False)
        return keys.index_select(2, self.order), mask.index_select(1, self.order), grid

    def forward(self, image, condition):
        keys, valid, grid = condition
        b, _, h, w = image.shape
        q = self.query(image).flatten(2)
        scores = torch.einsum("bcn,bcjn->bjn", q, keys) * q.shape[1]**-0.5
        scores = scores.masked_fill(~valid, -torch.inf)
        winner = scores.argmax(1)
        offset = self.offsets[winner]
        if self.training:
            # Eq. 17 uses a hard maximum. Use the soft derivative only in backward.
            soft = scores.softmax(1).transpose(1, 2) @ self.offsets
            offset = offset + (soft - soft.detach())
        norm = torch.stack((offset[..., 0] * (2/w), offset[..., 1] * (2/h)), -1)
        return F.grid_sample(image, grid - norm.reshape(b, h, w, 2),
                             padding_mode="border", align_corners=False)


class S2CF(nn.Module):
    def __init__(self, bands, msi_bands, size, width=256):
        super().__init__()
        sobel = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
        self.register_buffer("sobel", torch.stack([sobel, sobel.T])[:, None])
        self.msi_features = ResBlock(msi_bands * 2, 64, same_shape=False)
        self.spectral = nn.Sequential(nn.Conv2d(2*bands, width, 3, padding=1),
                                      ResBlock(width, width))
        self.weights = nn.Sequential(nn.Linear(size*size, width), nn.Linear(width, width))
        # Retain the released learned guided filter and V3's deterministic PCA.
        self.guide = ConvGuidedFilter(channels=width)
        self.guide.pca = PrincipalGuide()
        self.guide.box_filter = nn.Conv2d(width, width, 3, padding=1, bias=False)
        nn.init.ones_(self.guide.box_filter.weight)
        self.reconstruct = nn.Sequential(ResBlock(2*width + 64, width, same_shape=False),
                                         ResBlock(width, 128, same_shape=False),
                                         nn.Conv2d(128, bands, 3, padding=1))

    def prepare(self, y):
        # Eqs. 19-24, per MSI band. Expand the determinant to avoid cancellation:
        # (gx^2+1)(gy^2+1) - (gx*gy+1)^2 = (gx-gy)^2.
        b, c, h, w = y.shape
        padded = F.pad(y.flatten(0, 1)[:, None], (1, 1, 1, 1), mode="replicate")
        gx, gy = F.conv2d(padded, self.sobel).reshape(b, c, 2, h, w).unbind(2)
        spatial = self.msi_features(torch.cat([y, y*(gx-gy).square()], 1))
        return spatial, self.guide.pca(spatial)

    def forward(self, aligned_x, aligned_z, condition):
        spatial, principal = condition
        f = self.spectral(torch.cat([aligned_x, aligned_z], dim=1))
        # Two linear maps along the flattened spatial dimension yield C x C.
        tokens = f.flatten(2)
        enhanced = (self.weights(tokens) @ tokens).reshape_as(f)
        mixed = enhanced + self.guide(enhanced, spatial, pca_guide=principal)
        return self.reconstruct(torch.cat([enhanced, mixed, spatial], 1))


class FRFB(nn.Module):
    def __init__(self, bands, msi_bands, size):
        super().__init__()
        self.afr = SharedAFR(bands, msi_bands)
        self.fusion = S2CF(bands, msi_bands, size)

    def prepare(self, y):
        return self.afr.prepare(y), self.fusion.prepare(y)

    def forward(self, x, z, condition):
        match, spatial = condition
        aligned_x = self.afr(x, match)
        aligned_z = self.afr(z, match)
        return self.fusion(aligned_x, aligned_z, spatial), aligned_x


class PaperDiffusion(Diffusion):
    architecture_id = "PSRF-DiffNet-V4-shared-AFR"
    overlap = 0
    warm_terminal = False

    def __init__(self, args, hsi, msi):
        size, scale = args.patch_size, args.scale_ratio
        super().__init__(FRFB(hsi, msi, size), patch_size=size, in_ch_hsi=hsi,
                         in_ch_msi=msi, scale_factor=scale, timesteps=args.n_timestep,
                         beta_start=1e-4, beta_end=0.02)
        self.crn.attention = AffineAttention(size // scale)

    def _prepare_conditions(self, y, lr):
        size = (self.patch_size, self.patch_size)
        if y.shape[-2:] != size or tuple(n*self.scale_factor for n in lr.shape[-2:]) != size:
            raise ValueError("PSRF V4 patch size or scale mismatch")
        up = F.interpolate(lr, size=size, mode="bicubic", align_corners=False)
        low_y = F.interpolate(y, size=lr.shape[-2:], mode="bicubic", align_corners=False)
        return self.crn(up, lr, low_y), self.model.prepare(y)

    def forward(self, gt_hsi, hr_msi, lr_hsi):
        x, condition = self._prepare_conditions(hr_msi, lr_hsi)
        t = torch.randint(self.num_timesteps, (gt_hsi.shape[0],), device=gt_hsi.device)
        prediction, _ = self.model(x, self.q_sample(gt_hsi, t), condition)
        return self.loss_func(prediction, gt_hsi)

    @torch.no_grad()
    def p_sample(self, z, t, x, condition):
        clean, next_x = self.model(x, z, condition)
        mean = self.posterior_mean_coef1[t]*clean + self.posterior_mean_coef2[t]*z
        if t:
            mean = mean + (0.5*self.posterior_log_variance_clipped[t]).exp()*torch.randn_like(z)
        return mean, next_x

    @torch.no_grad()
    def super_resolution(self, hr_msi, lr_hsi, initial_noise=None, return_intermediates=False):
        x, condition = self._prepare_conditions(hr_msi, lr_hsi)
        z = torch.randn_like(x) if initial_noise is None else initial_noise.to(x)
        if z.shape != x.shape:
            raise ValueError("Invalid initial noise dimensions")
        history = []
        for t in reversed(range(self.num_timesteps)):
            z, x = self.p_sample(z, t, x, condition)
            if return_intermediates and t % max(1, self.num_timesteps//10) == 0:
                history.append((t, z.detach().cpu()))
        return (z, history) if return_intermediates else z
