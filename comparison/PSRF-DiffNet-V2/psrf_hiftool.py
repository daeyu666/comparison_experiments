"""Adapter for Caoxuheng/HIFtool Networks/PSRFDiff, vendored under MIT."""
from hiftool_psrf import PSRFDiffNet


class RegisteredHIFTool(PSRFDiffNet):
    architecture_id = "PSRF-HIFTool-e7c015a6-8steps"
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

    def forward(self, gt_hsi, hr_msi, lr_hsi):
        loss, _ = self.training_loss(gt_hsi, lr_hsi, hr_msi)
        return loss

    def super_resolution(self, hr_msi, lr_hsi):
        return self.predict(lr_hsi, hr_msi)
