"""Core network blocks for PSRF-DiffNet.

This implementation keeps the paper's CRN -> AFR -> S2CF design while fixing
coordinate-grid construction, local matching gradients, dynamic device handling,
and unused/hard-coded modules in the released implementation.
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
from torch import nn
import torch.nn.functional as F


# Row/column offsets in the same row-major order used by the released code.
_NEIGHBOR_OFFSETS = (
    (-1, -1), (0, -1), (1, -1),
    (-1, 0),  (0, 0),  (1, 0),
    (-1, 1),  (0, 1),  (1, 1),
)


def build_local_matching_patches(
    coarse_hsi: torch.Tensor,
    hr_msi: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build AFR local matching tensors from the *coarsely registered* pair.

    Args:
        coarse_hsi: [B, C, H, W], CRN-aligned upsampled LR-HSI.
        hr_msi: [B, M, H, W], high-resolution MSI.

    Returns:
        hsi_patch: [B, C*9, H, W]. Nine HSI neighbors for each pixel.
        msi_patch2: [B, M*9, H*W, 9]. Nine candidate centers, each with its
            own 3x3 MSI neighborhood. This is the tensor layout expected by
            the AFR embedding branch.
    """
    if coarse_hsi.ndim != 4 or hr_msi.ndim != 4:
        raise ValueError("coarse_hsi and hr_msi must be BCHW tensors")
    if coarse_hsi.shape[0] != hr_msi.shape[0] or coarse_hsi.shape[-2:] != hr_msi.shape[-2:]:
        raise ValueError(
            f"AFR inputs must share batch/spatial dimensions, got "
            f"{tuple(coarse_hsi.shape)} and {tuple(hr_msi.shape)}"
        )

    b, c, h, w = coarse_hsi.shape
    m = hr_msi.shape[1]
    hsi_patch = F.unfold(coarse_hsi, kernel_size=3, padding=1)
    hsi_patch = hsi_patch.reshape(b, c * 9, h, w)

    # A 5x5 window is sufficient to collect the 3x3 neighborhoods around
    # each of the nine candidate centers in the local 3x3 search window.
    msi_5x5 = F.unfold(hr_msi, kernel_size=5, padding=2)
    msi_5x5 = msi_5x5.reshape(b, m, 25, h * w)
    gather_indices = []
    # The outer loop enumerates the 9 candidate centers (the displacement
    # selected by AFR); the inner loop enumerates each candidate's 3x3 context.
    # Keeping this order is important: the final axis of msi_patch2 is the
    # 9-neighbor context, while the preceding 9-fold channel expansion is the
    # candidate-center axis.
    for candidate_dy, candidate_dx in _NEIGHBOR_OFFSETS:
        for context_dy, context_dx in _NEIGHBOR_OFFSETS:
            yy = candidate_dy + context_dy + 2
            xx = candidate_dx + context_dx + 2
            gather_indices.append(yy * 5 + xx)
    gather_indices = torch.as_tensor(gather_indices, device=hr_msi.device, dtype=torch.long)

    # [B, M, 81, HW] -> [B, M, 9 candidate centers, HW, 9 neighbors]
    selected = msi_5x5[:, :, gather_indices, :]
    selected = selected.reshape(b, m, 9, 9, h * w)
    selected = selected.permute(0, 1, 2, 4, 3).contiguous()
    msi_patch2 = selected.reshape(b, m * 9, h * w, 9)
    return hsi_patch.contiguous(), msi_patch2


class Attention_FRN(nn.Module):
    """Differentiable 3x3 local cross-modal matching for AFR."""

    def __init__(self, dim: int = 256, qkv_bias: bool = False):
        super().__init__()
        self.scale = dim ** -0.5
        self.qkv_hsi = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.qkv_msi = nn.Linear(dim, dim * 3, bias=qkv_bias)

        # Offsets are stored as (dy, dx); grid_sample expects (x, y).
        offsets_dy_dx = torch.tensor(_NEIGHBOR_OFFSETS, dtype=torch.float32)
        self.register_buffer("offsets_dy_dx", offsets_dy_dx, persistent=False)

    def forward(self, hsi_features: torch.Tensor, msi_features: torch.Tensor) -> torch.Tensor:
        """Return expected local displacement in pixel units, [B,H,W,2]."""
        if hsi_features.ndim != 4 or msi_features.ndim != 4:
            raise ValueError("AFR features must be BCHW tensors")
        b, dim, h, w = hsi_features.shape
        if msi_features.shape[0] != b or msi_features.shape[1] != dim:
            raise ValueError("AFR HSI/MSI embedding dimensions do not match")
        if msi_features.shape[-2:] != (h * w, 9):
            raise ValueError(
                "MSI local-candidate tensor must have spatial shape (H*W, 9); "
                f"expected {(h*w, 9)}, got {tuple(msi_features.shape[-2:])}"
            )

        hsi_tokens = hsi_features.flatten(2).transpose(1, 2)  # [B, HW, D]
        msi_tokens = msi_features.permute(0, 2, 3, 1).reshape(b, h * w * 9, dim)

        # Only Q from HSI and K from MSI are used by local matching.
        # Slice the corresponding rows of the existing QKV weights so the
        # checkpoint parameter layout remains unchanged without computing
        # unused K/V projections.
        q_weight = self.qkv_hsi.weight[:dim]
        q_bias = self.qkv_hsi.bias[:dim] if self.qkv_hsi.bias is not None else None
        k_weight = self.qkv_msi.weight[dim:2 * dim]
        k_bias = self.qkv_msi.bias[dim:2 * dim] if self.qkv_msi.bias is not None else None
        q = F.linear(hsi_tokens, q_weight, q_bias)
        k = F.linear(msi_tokens, k_weight, k_bias)
        k = k.reshape(b, h * w, 9, dim)

        scores = (q.unsqueeze(2) * k).sum(dim=-1) * self.scale  # [B, HW, 9]
        probabilities = torch.softmax(scores, dim=-1)

        # Straight-through hard matching: forward uses the paper/code's max
        # candidate, while backward follows the softmax probabilities so Q/K
        # can actually learn from the fusion reconstruction loss.
        hard_index = probabilities.argmax(dim=-1)
        hard_one_hot = F.one_hot(hard_index, num_classes=9).to(probabilities.dtype)
        straight_through = hard_one_hot - probabilities.detach() + probabilities
        expected_dy_dx = torch.einsum("bln,nc->blc", straight_through, self.offsets_dy_dx)
        expected_dy_dx = expected_dy_dx.reshape(b, h, w, 2)
        offset_x = expected_dy_dx[..., 1]
        offset_y = expected_dy_dx[..., 0]
        return torch.stack((offset_x, offset_y), dim=-1)


class FineRegistrationNetwork(nn.Module):
    """AFR: local attention matching followed by a valid sampling grid."""

    def __init__(
        self,
        in_ch_msi: int = 4,
        in_ch_hsi: int = 102,
        dim: int = 256,
        offset_sign: float = -1.0,
    ):
        super().__init__()
        if float(offset_sign) not in (-1.0, 1.0):
            raise ValueError("offset_sign must be either -1 or +1")
        self.offset_sign = float(offset_sign)
        self.conv_hsi_embedding = nn.Conv2d(in_ch_hsi * 9, dim, kernel_size=1)
        self.conv_msi_embedding = nn.Conv2d(in_ch_msi * 9, dim, kernel_size=1)
        self.attention = Attention_FRN(dim=dim)
        self.conv_half = nn.Conv2d(in_ch_hsi * 2, in_ch_hsi, kernel_size=1)

    @staticmethod
    def _identity_grid(x: torch.Tensor) -> torch.Tensor:
        theta = torch.zeros(x.shape[0], 2, 3, device=x.device, dtype=x.dtype)
        theta[:, 0, 0] = 1.0
        theta[:, 1, 1] = 1.0
        return F.affine_grid(theta, x.shape, align_corners=False)

    def forward(
        self,
        x: torch.Tensor,
        hsi_patch: torch.Tensor,
        msi_patch2: torch.Tensor,
        return_offset: bool = False,
    ):
        # x concatenates the coarse registered LR-HSI and current noisy/fused HSI.
        x = self.conv_half(x)
        hsi_features = self.conv_hsi_embedding(hsi_patch)
        msi_features = self.conv_msi_embedding(msi_patch2)
        offset_pixels = self.attention(hsi_features, msi_features)

        h, w = x.shape[-2:]
        # align_corners=False: one pixel corresponds to 2/W and 2/H.
        offset_norm = torch.stack(
            (offset_pixels[..., 0] * (2.0 / w), offset_pixels[..., 1] * (2.0 / h)),
            dim=-1,
        )
        # AFR queries Xt at p and selects a candidate center in Y at p + d.
        # grid_sample is a backward sampler: to produce the aligned HSI at Y
        # coordinate q, it must read Xt at q - d. Hence the default sign is -1.
        # The sign remains configurable because the paper does not explicitly
        # define the direction convention of the deformation operator ⊗.
        grid = self._identity_grid(x) + self.offset_sign * offset_norm
        warped = F.grid_sample(
            x,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        if return_offset:
            return warped, offset_pixels
        return warped


class PCA_Batch_Feat(nn.Module):
    """First principal-component feature, repeated to 256 channels."""

    def __init__(self, out_channels: int = 256):
        super().__init__()
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor, k: int = 1, center: bool = True) -> torch.Tensor:
        b, c, h, w = x.shape
        matrix = x.permute(0, 2, 3, 1).reshape(b, h * w, c)
        q = min(k + 2, matrix.shape[1], matrix.shape[2])
        # torch.pca_lowrank uses randomized SVD; q is bounded for small test patches.
        _, _, v = torch.pca_lowrank(matrix, q=q, center=center)
        projected = torch.bmm(matrix, v[:, :, :k])
        projected = projected.reshape(b, h, w, k).permute(0, 3, 1, 2)
        return projected.repeat(1, self.out_channels, 1, 1)


class ConvGuidedFilter(nn.Module):
    """Convolutional guided filtering used by the S2CF fusion branch."""

    def __init__(self, radius: int = 1, channels: int = 256):
        super().__init__()
        self.box_filter = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=radius,
            dilation=radius,
            groups=channels,
            bias=False,
        )
        nn.init.constant_(self.box_filter.weight, 1.0)
        self.box_filter.weight.requires_grad_(False)
        self.pca = PCA_Batch_Feat(out_channels=channels)
        self.conv_a = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
        )

    def forward(
        self,
        x_lr: torch.Tensor,
        guide: torch.Tensor,
        pca_guide: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # pca_guide is supplied during inference because guide is fixed across
        # all reverse-diffusion steps. Training leaves it as None so gradients
        # and the original per-forward PCA behavior are preserved.
        y_lr = self.pca(guide) if pca_guide is None else pca_guide
        ones = torch.ones_like(x_lr)
        n = self.box_filter(ones).clamp_min(1.0)
        mean_x = self.box_filter(x_lr) / n
        mean_y = self.box_filter(y_lr) / n
        cov_xy = self.box_filter(x_lr * y_lr) / n - mean_x * mean_y
        var_x = self.box_filter(x_lr * x_lr) / n - mean_x * mean_x
        a = self.conv_a(torch.cat((cov_xy, var_x), dim=1))
        b = mean_y - a * mean_x
        return a * x_lr + b


class ResBlock(nn.Module):
    def __init__(self, in_channel: int, out_channel: int, strides: int = 1, same_shape: bool = True):
        super().__init__()
        self.same_shape = same_shape and in_channel == out_channel and strides == 1
        self.block = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=strides, padding=1, bias=False),
            nn.BatchNorm2d(out_channel),
            nn.ReLU(inplace=False),
            nn.Conv2d(out_channel, out_channel, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channel),
        )
        if not self.same_shape:
            self.projection = nn.Sequential(
                nn.Conv2d(in_channel, out_channel, kernel_size=1, stride=strides, bias=False),
                nn.BatchNorm2d(out_channel),
            )
        else:
            self.projection = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.block(x) + self.projection(x), inplace=False)


class StructureTensor(nn.Module):
    """AST-based spatial-detail weighting in the S2CF branch."""

    def __init__(self, in_ch_msi: int = 4):
        super().__init__()
        self.pre = nn.Conv2d(in_ch_msi, 4, kernel_size=3, padding=1)
        sobel_x = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32
        ).view(1, 1, 3, 3).repeat(4, 1, 1, 1)
        sobel_y = torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32
        ).view(1, 1, 3, 3).repeat(4, 1, 1, 1)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)
        self.batchnorm = nn.BatchNorm2d(1)

    def forward(self, msi: torch.Tensor) -> torch.Tensor:
        feature = self.pre(msi)
        feature = F.pad(feature, (2, 2, 2, 2), mode="replicate")
        gx = F.conv2d(feature, self.sobel_x, padding=1, groups=4).sum(dim=1, keepdim=True)
        gy = F.conv2d(feature, self.sobel_y, padding=1, groups=4).sum(dim=1, keepdim=True)

        # Advanced structure tensor: small positive offset avoids a zero determinant.
        eps = 0.1
        st00 = gx.square() + eps
        st01 = gx * gy + eps
        st11 = gy.square() + eps
        determinant = st00 * st11 - st01.square()
        determinant = determinant[:, :, 2:-2, 2:-2]
        return self.batchnorm(determinant)


class FuseModel(nn.Module):
    """S2CF: structure-guided spatial detail transfer and spectral enhancement."""

    def __init__(self, patch_size: int = 160, in_ch_msi: int = 4, in_ch_hsi: int = 102):
        super().__init__()
        self.patch_size = patch_size
        self.conv_hsi = nn.Conv2d(in_ch_hsi, 256, kernel_size=3, padding=1)
        self.structure_tensor = StructureTensor(in_ch_msi=in_ch_msi)

        self.res_msi_1 = ResBlock(in_ch_msi, 64, same_shape=False)
        self.res_msi_2 = ResBlock(128, 64, same_shape=False)
        self.res_hsi_1 = ResBlock(256, 256, same_shape=False)
        self.res_hsi_reshape = ResBlock(512, 256, same_shape=False)
        self.spectral_channel_attention = nn.Conv1d(
            in_channels=patch_size * patch_size,
            out_channels=256,
            kernel_size=3,
            padding=1,
        )
        self.guided_filter = ConvGuidedFilter(channels=256)
        self.hsi_fusion_blocks = nn.Sequential(
            ResBlock(256 + 64 + 256, 256, same_shape=False),
            nn.ReLU(inplace=False),
            ResBlock(256, 256, same_shape=True),
            nn.ReLU(inplace=False),
            ResBlock(256, 128, same_shape=False),
            nn.ReLU(inplace=False),
            nn.Conv2d(128, in_ch_hsi, kernel_size=3, padding=1),
        )
        self.output_conv = nn.Conv2d(in_ch_hsi, in_ch_hsi, kernel_size=3, padding=1)

    def prepare_inference_condition(self, msi: torch.Tensor) -> dict:
        """Precompute MSI-only S2CF features once for a reverse diffusion chain."""
        spatial_attention = self.structure_tensor(msi)
        msi_feature = self.res_msi_1(msi)
        msi_feature = self.res_msi_2(
            torch.cat((msi_feature, msi_feature * spatial_attention), dim=1)
        )
        # The guide is fixed throughout reverse diffusion, so its PCA feature
        # is also fixed and can be reused at every timestep.
        pca_guide = self.guided_filter.pca(msi_feature)
        return {"msi_feature": msi_feature, "pca_guide": pca_guide}

    def forward(
        self,
        hsi: torch.Tensor,
        msi: torch.Tensor,
        inference_condition: dict | None = None,
    ) -> torch.Tensor:
        b, _, h, w = hsi.shape
        if (h, w) != (self.patch_size, self.patch_size):
            raise ValueError(
                f"S2CF was constructed for {self.patch_size}x{self.patch_size} patches, "
                f"but received {h}x{w}. Set --patch-size to match the data."
            )

        if inference_condition is None:
            spatial_attention = self.structure_tensor(msi)
            msi_feature = self.res_msi_1(msi)
            msi_feature = self.res_msi_2(
                torch.cat((msi_feature, msi_feature * spatial_attention), dim=1)
            )
            pca_guide = None
        else:
            msi_feature = inference_condition["msi_feature"]
            pca_guide = inference_condition["pca_guide"]
            if msi_feature.shape[0] != msi.shape[0] or msi_feature.shape[-2:] != msi.shape[-2:]:
                raise ValueError("Cached S2CF condition does not match the current MSI batch/spatial size")

        hsi_feature = self.res_hsi_1(self.conv_hsi(hsi))
        hsi_tokens = hsi_feature.flatten(2).transpose(1, 2)  # [B, HW, 256]
        spectral_attention = self.spectral_channel_attention(hsi_tokens)
        spectral_feature = torch.matmul(hsi_tokens, spectral_attention)
        spectral_feature = spectral_feature.transpose(1, 2).reshape(b, 256, h, w)
        hsi_feature = self.res_hsi_reshape(torch.cat((hsi_feature, spectral_feature), dim=1))

        guided = self.guided_filter(hsi_feature, msi_feature, pca_guide=pca_guide)
        guided = hsi_feature + guided
        fused = torch.cat((hsi_feature, guided, msi_feature), dim=1)
        fused = self.hsi_fusion_blocks(fused)
        return self.output_conv(fused)


class Attention(nn.Module):
    """Cross-modal attention head that regresses a coarse affine transform."""

    def __init__(self, dim: int = 256, num_heads: int = 4, patch_size: int = 40):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv_hsi = nn.Linear(dim, dim * 3, bias=False)
        self.qkv_msi = nn.Linear(dim, dim * 3, bias=False)
        self.localization_linear = nn.Sequential(
            nn.Linear(dim * patch_size * patch_size, 32),
            nn.ReLU(inplace=False),
            nn.Linear(32, 6),
        )
        # Start from identity affine registration, avoiding random destructive warps.
        nn.init.zeros_(self.localization_linear[-1].weight)
        nn.init.zeros_(self.localization_linear[-1].bias)
        with torch.no_grad():
            self.localization_linear[-1].bias.copy_(
                torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
            )

    def forward(self, hsi_tokens: torch.Tensor, msi_tokens: torch.Tensor) -> torch.Tensor:
        b, length, dim = hsi_tokens.shape
        qkv_hsi = self.qkv_hsi(hsi_tokens)
        q, _, v = qkv_hsi.chunk(3, dim=-1)
        # CRN uses only the MSI key projection; retain the original parameter
        # tensor shape for checkpoint transparency while avoiding unused Q/V.
        k_weight = self.qkv_msi.weight[dim:2 * dim]
        k = F.linear(msi_tokens, k_weight, None)

        q = q.reshape(b, length, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(b, length, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(b, length, self.num_heads, self.head_dim).transpose(1, 2)
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        attended = torch.matmul(attn, v).transpose(1, 2).reshape(b, length, dim)
        return self.localization_linear(attended.reshape(b, length * dim))


class CoarseRegistrationNetwork(nn.Module):
    """CRN: estimate one affine transform from LR-HSI and downsampled HR-MSI."""

    def __init__(
        self,
        patch_size: int = 160,
        scale_factor: int = 4,
        dim: int = 256,
        num_heads: int = 4,
        in_ch_msi: int = 4,
        in_ch_hsi: int = 102,
    ):
        super().__init__()
        low_size = patch_size // scale_factor
        if low_size < 1:
            raise ValueError("patch_size must be >= scale_factor")
        self.low_size = low_size
        self.embedding_hsi = nn.Conv2d(in_ch_hsi, dim, kernel_size=3, padding=1)
        self.embedding_msi = nn.Conv2d(in_ch_msi, dim, kernel_size=3, padding=1)
        self.position_embedding = nn.Parameter(torch.zeros(1, low_size * low_size, dim))
        self.norm = nn.LayerNorm(dim)
        self.attention = Attention(dim=dim, num_heads=num_heads, patch_size=low_size)

    def forward(
        self,
        moving_hr: torch.Tensor,
        reference_lr: torch.Tensor,
        msi_lr: torch.Tensor,
    ) -> torch.Tensor:
        if reference_lr.shape[-2:] != msi_lr.shape[-2:]:
            msi_lr = F.interpolate(msi_lr, size=reference_lr.shape[-2:], mode="bicubic", align_corners=False)
        hsi_tokens = self.embedding_hsi(reference_lr).flatten(2).transpose(1, 2)
        msi_tokens = self.embedding_msi(msi_lr).flatten(2).transpose(1, 2)

        if hsi_tokens.shape[1] != self.position_embedding.shape[1]:
            raise ValueError(
                f"CRN expects LR patches of {self.low_size}x{self.low_size}, "
                f"got {tuple(reference_lr.shape[-2:])}. Check patch-size/scale-factor."
            )
        hsi_tokens = self.norm(hsi_tokens + self.position_embedding)
        msi_tokens = self.norm(msi_tokens + self.position_embedding)
        theta = self.attention(hsi_tokens, msi_tokens).reshape(-1, 2, 3)

        grid = F.affine_grid(theta, moving_hr.shape, align_corners=False)
        return F.grid_sample(
            moving_hr,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )


class CCFnet(nn.Module):
    """FRFB backbone: AFR registration followed by S2CF fusion."""

    def __init__(
        self,
        patch_size: int = 160,
        in_ch_msi: int = 4,
        in_ch_hsi: int = 102,
        offset_sign: float = -1.0,
    ):
        super().__init__()
        self.fine_registration = FineRegistrationNetwork(
            in_ch_msi=in_ch_msi,
            in_ch_hsi=in_ch_hsi,
            offset_sign=offset_sign,
        )
        self.fusion = FuseModel(
            patch_size=patch_size,
            in_ch_msi=in_ch_msi,
            in_ch_hsi=in_ch_hsi,
        )

    def prepare_inference_condition(self, hr_msi: torch.Tensor) -> dict:
        """Cache the MSI-only branch and PCA guide for one reverse chain."""
        return self.fusion.prepare_inference_condition(hr_msi)

    def forward(
        self,
        hsi_pair: torch.Tensor,
        hr_msi: torch.Tensor,
        hsi_patch: torch.Tensor,
        msi_patch2: torch.Tensor,
        inference_condition: dict | None = None,
    ) -> torch.Tensor:
        registered = self.fine_registration(hsi_pair, hsi_patch, msi_patch2)
        return self.fusion(registered, hr_msi, inference_condition=inference_condition)
