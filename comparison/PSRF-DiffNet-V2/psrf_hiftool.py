"""Adapter for Caoxuheng/HIFtool Networks/PSRFDiff, vendored under MIT."""
import math

import torch
import torch.nn.functional as F

if __package__:
    from .hiftool_psrf import PSRFDiffNet
else:
    from hiftool_psrf import PSRFDiffNet


class RegisteredHIFTool(PSRFDiffNet):
    architecture_id = "PSRF-HIFTool-e7c015a6-8steps"
    inference_mode = "full_scene"
    sampler = "HIFTool Gaussian start, posterior mean"
    upstream_revision = "e7c015a6c1b4dfabe75a0a2d852eee59e5b55ce4"

    def __init__(self, args, hsi, msi):
        if args.n_timestep != 8:
            raise ValueError("PSRF-HIFTool requires 8 diffusion steps")
        width = getattr(args, "psrf_width", None) or 64
        # Keep the exact architecture ID for existing upstream-width runs.
        if width != 64:
            self.architecture_id = f"{self.architecture_id}-w{width}"
        super().__init__(width=width, sf=args.scale_ratio, patch_size=args.patch_size,
                         hsi_channel=hsi, msi_channel=msi, nonregistration_probability=0.0)
        self.in_ch_hsi, self.in_ch_msi = self.hsi_bands, self.msi_bands
        self.scale_factor = self.scale
        self.num_timesteps = self.diffusion_steps

        self.schedule = getattr(args, "psrf_schedule", None) or "linear"
        if self.schedule == "cosine":
            self.architecture_id += "-cosine-all8"
            self._set_cosine_schedule()
        elif self.schedule != "linear":
            raise ValueError("Unknown PSRF-HIFTool noise schedule")

    def _set_cosine_schedule(self):
        # The first boundary is clean. Buffer indices 0..7 correspond to steps 1..8.
        t = torch.arange(self.num_timesteps + 1, dtype=torch.float64) / self.num_timesteps
        f = torch.cos((t + 0.008) / 1.008 * (math.pi / 2)).square()
        beta = (1 - f[1:] / f[:-1]).clamp(max=0.999)
        alpha = 1 - beta
        # Recompute from capped betas so q_sample and the posterior agree at T.
        bar = alpha.cumprod(0)
        prev = torch.cat((bar.new_ones(1), bar[:-1]))
        self.betas.copy_(beta)
        self.alphas.copy_(alpha)
        self.alpha_bar.copy_(bar)
        self.alpha_bar_prev.copy_(prev)
        self.posterior_variance.copy_((beta * (1 - prev) / (1 - bar)).clamp_min(1e-20))
        self.posterior_coef1.copy_(beta * prev.sqrt() / (1 - bar))
        self.posterior_coef2.copy_((1 - prev) * alpha.sqrt() / (1 - bar))

    def cosine_prediction(self, target, lrhsi, hrmsi):
        """Return the differentiable x0 estimate before applying any loss mask."""
        prior, theta = self.observation_prior(lrhsi, hrmsi)
        t = torch.randint(0, self.num_timesteps, (target.shape[0],), device=target.device)
        state = self.q_sample(target, t, torch.randn_like(target))
        prediction, flow = self.frfb(prior, state, hrmsi)
        return prediction, flow, theta

    def training_loss(self, target, lrhsi, hrmsi):
        if self.schedule == "linear":
            return super().training_loss(target, lrhsi, hrmsi)
        prediction, flow, theta = self.cosine_prediction(target, lrhsi, hrmsi)
        loss = F.l1_loss(prediction, target)
        identity = theta.new_tensor([[1, 0, 0], [0, 1, 0]])
        return loss, {
            "reconstruction": loss.detach().item(),
            "mean_abs_fine_flow": flow.detach().abs().mean().item(),
            "mean_abs_affine_delta": (theta.detach() - identity).abs().mean().item(),
        }

    def forward(self, gt_hsi, hr_msi, lr_hsi):
        loss, _ = self.training_loss(gt_hsi, lr_hsi, hr_msi)
        return loss

    def super_resolution(self, hr_msi, lr_hsi):
        return self.predict(lr_hsi, hr_msi)
