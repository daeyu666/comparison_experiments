"""Read-only Registered validation probes. Run from the repository root.

No test scores or training changes. Only 'native' uses the official sampler
without intervention. Other rows are paired diagnostics on the same tiles.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import experiment_protocol as ep
from metrics import MetricAverager, calc_psnr, calc_sam

sys.path.insert(0, str(Path(__file__).resolve().parent / "comparison" / "PSRF-DiffNet-V2"))
import train as psrf


def probe(model, lr, msi, mode):
    # Use the actual upstream sampler. The first state is the same noise
    # realization in each paired run. Never use GT to construct a state.
    tiles = {k: [] for k in ("bicubic", "coarse", "fine", "first")}
    step = 0

    def before(module, inputs):
        nonlocal step
        initial = step % model.num_timesteps == 0
        step += 1
        if initial:
            prior, noise, guide = inputs
            tiles["coarse"].append(prior)
            if mode == "prior_start":
                a = model.alpha_bar[-1]
                return prior, a.sqrt()*prior + (1-a).sqrt()*noise, guide

    def after(module, inputs, result):
        if (step-1) % model.num_timesteps == 0:
            tiles["first"].append(result[0])

    def fine(module, inputs, result):
        if (step-1) % model.num_timesteps == 0:
            tiles["fine"].append(result[0])
        if mode == "no_fine":
            return inputs[0], result[1]

    handles = [
        model.coarse_registration.register_forward_pre_hook(
            lambda module, inputs: tiles["bicubic"].append(inputs[0])),
        model.frfb.register_forward_pre_hook(before),
        model.frfb.register_forward_hook(after),
        model.frfb.fine_registration.register_forward_hook(fine),
    ]
    try:
        pred = psrf.predict(model, lr, msi)
    finally:
        for handle in handles:
            handle.remove()
    if mode != "native":
        return {mode: pred}
    # Shared validation uses 128x128 scenes with four nonoverlapping 64x64 tiles.
    if msi.shape[-2:] != (2*model.patch_size,)*2 or any(len(v) != 4 for v in tiles.values()):
        raise ValueError("Expected four nonoverlapping tiles in row-major order")
    rows = {k: torch.cat([torch.cat(v[:2], -1), torch.cat(v[2:], -1)], -2)
            for k, v in tiles.items()}
    rows["native"] = pred
    return rows


@torch.inference_mode()
def evaluate(model, loader, device, p0, seed, limit, mode):
    model.eval()
    torch.manual_seed(seed)
    meters = {}
    for i, batch in enumerate(loader):
        if limit and i >= limit:
            break
        gt = batch["gt"].to(device)
        msi = batch["hr_msi"].to(device)
        lr = p0.degrade(gt)
        if i == 0 and mode == "native":
            for key, x in (("GT", gt), ("MSI", msi), ("LR", lr)):
                print(key, tuple(x.shape), "min/mean/max",
                      *(round(float(v), 6) for v in (x.min(), x.mean(), x.max())))
        for key, pred in probe(model, lr, msi, mode).items():
            meters.setdefault(key, MetricAverager()).update(
                dict(PSNR=calc_psnr(pred, gt), SAM=calc_sam(pred, gt)))
    for key, meter in meters.items():
        print(f"{key:14} PSNR={meter.average()['PSNR']:.5f} SAM={meter.average()['SAM']:.5f}", flush=True)


@torch.inference_mode()
def audit_tiles(model, dataset, device, p0, seed, limit, split):
    """Matched 64px tiles. GT-conditioned one-step probes are NOT benchmark scores."""
    psrf.set_seed(seed)
    model.eval()
    size, scale = model.patch_size, model.scale_factor
    count = dataset.patch_size // size
    total = len(dataset) * count**2
    if not total or dataset.patch_size % size:
        raise ValueError("Expected nonempty splits with whole validation tiles")
    indices = torch.linspace(0, total - 1, min(limit, total)).round().long().tolist()
    scores, stats = MetricAverager(), MetricAverager()
    for i in indices:
        sample, tile = divmod(i, count**2)
        row, col = divmod(tile, count)
        item = dataset[sample]

        def crop(name, side):
            return item[name][None, :, row*side:(row+1)*side, col*side:(col+1)*side].to(device)

        gt, msi = crop("gt", size), crop("hr_msi", size)
        lr = crop("lr_hsi", size//scale)
        local = p0.degrade(gt)
        up = F.interpolate(lr, size=gt.shape[-2:], mode="bicubic", align_corners=False)
        prior, _ = model.observation_prior(lr, msi)
        fine, _ = model.frfb.fine_registration(prior, msi)
        torch.manual_seed(seed+i)
        native = model.predict(lr, msi)
        torch.manual_seed(seed+i)
        shifted = model.predict(lr, msi.roll(size//2, dims=-1))
        torch.manual_seed(seed+i)
        tile_first = model.predict(local, msi)
        # Shifted MSI is paired with the same initial noise. No GT in either sampler.
        torch.manual_seed(seed+i)
        noise = torch.randn_like(gt)
        t = torch.full((1,), model.num_timesteps-1, device=device, dtype=torch.long)
        def one_step(source):
            return model.frfb(prior, model.q_sample(source, t, noise), msi)[0]

        oracle = one_step(gt)
        observed = one_step(up)
        predictions = {"bicubic": up, "fine": fine, "native": native, "shift_MSI": shifted,
                       "tile_first": tile_first, "one_up": observed, "one_GT_DIAGNOSTIC": oracle}
        for name, x in predictions.items():
            scores.update({name+"_PSNR": calc_psnr(x, gt), name+"_SAM": calc_sam(x, gt)})

        def rms(x):
            return float(x.square().mean().sqrt())

        # Least-squares multiplier for the learned correction, for diagnosis only.
        residual, target = native - fine, gt - fine
        stats.update(dict(gt_mean=gt.mean(), gt_std=gt.std(), zero_frac=(gt==0).float().mean(),
                          sat_frac=(gt==1).float().mean(), msi_std=msi.std(),
                          lr_boundary_rms=rms(local-lr), target_rms=rms(target),
                          residual_rms=rms(residual), shift_MSI_rms=rms(shifted-native),
                          residual_gain=(target*residual).sum()/residual.square().sum().clamp_min(1e-12)))
    print(split, "sampled tiles", len(indices), "diagnostics only")
    print(" ".join(f"{k}={v:.6g}" for k, v in stats.average().items()))
    values = scores.average()
    for name in predictions:
        print(f"{name:18} PSNR={values[name+'_PSNR']:.4f} SAM={values[name+'_SAM']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    ep.add_psrf_options(parser)
    parser.add_argument("--dataset", choices=ep.DATASETS, default="Augsburg")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--data_root", default="./data/raw")
    parser.add_argument("--max_samples", type=int, default=0, help="0 = entire validation split")
    parser.add_argument("--checkpoint", help="Optional trusted Registered checkpoint")
    parser.add_argument("--audit_tiles", type=int, default=0,
                        help="Instead compare N train and N validation tiles, including a GT-only diagnostic")
    opt = parser.parse_args()
    if opt.audit_tiles < 0:
        parser.error("--audit_tiles must be nonnegative")
    if opt.max_samples < 0:
        parser.error("--max_samples must be nonnegative")
    adapter = ep.psrf_run(ep.resolve_model(ep.PSRF_HIF), batch=opt.batch_size, width=opt.psrf_width, schedule=opt.psrf_schedule)
    best = ep.checkpoint_path(adapter, opt.dataset, "registered")
    paths = [Path(opt.checkpoint)] if opt.checkpoint else [best, best.with_name("last.pth.tar")]
    history = ep.log_dir(adapter, opt.dataset, "registered") / "validation_history.csv"
    if history.exists() and not opt.checkpoint:
        with history.open(newline="") as f:
            rows = list(csv.DictReader(f))
        keys = "epoch train_l1 reg_PSNR reg_SAM mean_grad_norm clip_fraction".split()
        print(*keys)
        for row in rows[-6:]:
            print(*(row.get(k, "-") for k in keys))
    args = psrf.parser().parse_args(["--dataset", opt.dataset, "--device", opt.device,
        "--data_root", opt.data_root, "--batch_size", str(opt.batch_size),
        "--psrf_variant", "hiftool", "--psrf_width", str(adapter.psrf_width),
        "--psrf_schedule", adapter.psrf_schedule, "--n_timestep", "8", "--eval_seed", str(ep.EVAL_SEED)])
    device = psrf.resolve_device(args.device)
    train, val, _, info = psrf.build_datasets(psrf.build_shared_cfg(args), include_validation=True)
    print("train/val samples", len(train), len(val), "updates/epoch", math.ceil(len(train)/opt.batch_size))
    loader = DataLoader(val, batch_size=1, shuffle=False)
    model = psrf.build_model(info, args, device)
    p0 = train.degradation_operator.to(device)
    found = False
    for path in paths:
        if not path.is_file():
            print("Missing", path)
            continue
        state = psrf.load_checkpoint(path, model, args, expected_stage="registered")
        print(path.name, "epoch", state["epoch"]+1, "alpha_bar_T", float(model.alpha_bar[-1]))
        del state
        found = True
        if opt.audit_tiles:
            for split, dataset in (("train", train), ("validation", val)):
                audit_tiles(model, dataset, device, p0, args.eval_seed, opt.audit_tiles, split)
            continue
        for mode in ("native", "prior_start", "no_fine"):
            evaluate(model, loader, device, p0, args.eval_seed, opt.max_samples, mode)
    if not found:
        raise FileNotFoundError("Check --batch_size and the Registered checkpoint path")


if __name__ == "__main__":
    main()
