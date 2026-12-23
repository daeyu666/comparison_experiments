"""Strength sweeps paired to the mixed main-table geometry and reconstruction streams."""
import hashlib
import json
from pathlib import Path
from statistics import mean

import torch

import multiseed_deformation_protocol as main


@torch.no_grad()
def intermediate(test, predict, degrade, device, seed, cases, eval_seed, levels):
    """Draw the accepted full-strength field first, then scale without resampling."""
    patches = {a: [] for a in levels}
    for index in range(len(test)):
        item = test[index]
        gt, msi = (item[k][None].to(device=device, dtype=torch.float32) for k in ("gt", "hr_msi"))
        scores = {a: [] for a in levels}
        for case in range(cases):
            base, _ = main.sample_geometry(*gt.shape[-2:], geometry_seed=seed,
                                           sample_index=index, case_index=case)
            noise = main.private_seed("reconstruction", eval_seed, index, case)
            for a in levels:
                phi = main.FixedGeometry(**{k: (v * a).to(gt) for k, v in vars(base).items()})
                lr = degrade(main.warp_hsi(gt, phi))
                with main.reconstruction_rng(device, noise):
                    pred = predict(lr, msi)
                if pred.shape != gt.shape or not torch.isfinite(pred).all():
                    raise ValueError("Invalid strength sweep prediction")
                scores[a].append(main.calc_metrics(pred, gt, 4))
        for a in levels:
            patches[a].append({k: mean(m[k] for m in scores[a]) for k in main.METRIC_KEYS})
    return {str(a): {k: mean(m[k] for m in patches[a]) for k in main.METRIC_KEYS} for a in levels}



def build_ours(job):
    # The worker runs inside S2Diff-MH with that checkout first on sys.path.
    import test_multiseed_deformation as suite
    from export_paper_predictions import ours_paths

    if Path(suite.__file__).resolve().parent != Path(job["s2diff_root"]).resolve():
        raise RuntimeError("Expected the S2Diff-MH main-table evaluator")
    pipeline = suite.pipeline
    paths, extra, options = ours_paths(job)
    args = suite.parse_args(["--dataset", job["dataset"], "--device", job["device"],
                             "--data_root", job["data_root"], "--seed", str(job["seed"]),
                             "--eval_seed", str(job["eval_seed"]), "--cases", "10",
                             "--diffusion_output", extra.get("diffusion_output", "state"),
                             "--geometry_checkpoint", str(paths["geometry"]),
                             "--diffusion_checkpoint", str(paths["diffusion"]),
                             "--refiner_checkpoint", str(paths["refiner"])])
    keys = {"geometry_steps", "geometry_base_channels", "diffusion_base_channels",
            "diffusion_steps", "time_dim", "spectral_hidden", "dropout", "refine_hidden",
            "heads", "disable_tangent", "diffusion_output"}
    if set(options) - keys:
        raise ValueError(f"Unsupported ours options: {sorted(set(options) - keys)}")
    for key in keys:
        if key in options or key in extra:
            setattr(args, key, options.get(key, extra.get(key)))
    if args.diffusion_output != extra.get("diffusion_output", "state"):
        raise ValueError("Refiner output mode does not match the requested diffusion output")
    args = pipeline._resolve_dataset_checkpoints(args)
    device = torch.device(args.device)
    pipeline.set_seed(args.seed)
    cfg = pipeline._config(args)
    _, loader, info = pipeline.build_loaders(cfg)
    process = pipeline.build_progressive_process(cfg)
    predict, registered, details = suite.build_predictor(args, info, process, device, include_registered=True)
    weights = {k: dict(path=str(v), sha256=main.file_sha256(v)) for k, v in paths.items()}
    metadata = dict(method="S2Diff-MH", dataset=args.dataset, training_stage="mixed",
                    data_root=args.data_root, degradation="physical", mtf_nyquist=args.mtf_nyquist,
                    psf_truncate=args.psf_truncate, checkpoint_sha256={k: v["sha256"] for k, v in weights.items()},
                    registered_path="adapted diffusion and refiner without geometry estimation",
                    warp_path="CDRDI, diffusion and refiner", **details)
    identity = dict(diffusion_output=args.diffusion_output, options={k: getattr(args, k, None) for k in keys})
    return args, loader.dataset, predict, registered, process.operator.degrade, device, weights, metadata, identity


def run(job, strengths, write_json):
    if job["method"] == "ours":
        build = build_ours
    else:
        from psrf_strength import build
    args, test, predict, registered, degrade, device, weights, metadata, model_identity = build(job)
    root = Path(job["result_dir"])
    table = root / "main_table_10x10"
    resume = job["resume"] and (table / "manifest.json").is_file()
    # Both endpoints come from a fresh main-table evaluation (or its verified resume).
    summary = main.run_multiseed_suite(test, predict, degrade, device=device, output_dir=table,
        metadata=metadata, predict_registered=registered, geometry_seeds=args.geometry_seeds, cases=args.cases, eval_seed=args.eval_seed,
        resume_output=resume, overwrite_output=not resume)
    conditions = summary["test_conditions"]
    inputs = {k: v for k, v in conditions.items() if k != "model"}
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    identity = dict(protocol=job["protocol"], input_sha256=digest, weights=weights, method=job["method"],
                    dataset=args.dataset, eval_seed=args.eval_seed, seed=args.seed, device=str(device),
                    **model_identity)
    rows = []

    def emit(a, values, std, seed_means):
        n = len(args.geometry_seeds) * args.cases if a else 1
        row = dict(dataset=args.dataset, method=job["method"], strength=a, protocol=job["protocol"],
                   translation_max_hr_px=4*a, rotation_max_deg=2*a, local_max_hr_px=4*a,
                   status="ok", test_patches=len(test), cases_per_patch=n, evaluations=n*len(test),
                   seed=args.seed, eval_seed=args.eval_seed, input_sha256=digest, weights=json.dumps(weights),
                   **values, **{k+"_std": v for k, v in std.items()})
        write_json(root / f"strength_{a:.2f}.json", dict(identity=identity, row=row,
                   seed_means=seed_means, input_protocol=inputs))
        rows.append(row)
        write_json(Path(job["worker_rows"]), sorted(rows, key=lambda r: r["strength"]))
        print(f"RESULT alpha={a:.2f} PSNR={row['PSNR']:.6f} SAM={row['SAM']:.6f}", flush=True)

    emit(0., summary["Registered"], {}, [])
    emit(1., summary["Warp"]["mean"], summary["Warp"]["std"],
         [r["average_metrics"] for r in summary["per_seed"]])
    levels = strengths[1:-1]
    results = []
    for seed in args.geometry_seeds:
        path = root / f"intermediate_seed_{seed}.json"
        saved = json.loads(path.read_text(encoding="utf-8")) if resume and path.is_file() else {}
        if saved.get("identity") == identity and saved.get("geometry_seed") == seed:
            scores = saved["scores"]
        else:
            scores = intermediate(test, predict, degrade, device, seed, args.cases, args.eval_seed, levels)
            write_json(path, dict(identity=identity, geometry_seed=seed, scores=scores))
        results.append(scores)
        print(f"INTERMEDIATE geometry_seed={seed}", flush=True)
    for a in levels:
        means = [s[str(a)] for s in results]
        stats = main.seed_statistics(means)
        emit(a, stats["mean"], stats["std"], means)
