"""PSRF sweep paired to the mixed main-table geometry and reconstruction streams."""
import hashlib
import json
from pathlib import Path
from statistics import mean

import torch

import multiseed_deformation_protocol as main
from experiment_protocol import PSRF_HIF
from test_multiseed_deformation import MODEL_BUILDERS, parse_args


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
                    raise ValueError("Invalid PSRF prediction")
                scores[a].append(main.calc_metrics(pred, gt, 4))
        for a in levels:
            patches[a].append({k: mean(m[k] for m in scores[a]) for k in main.METRIC_KEYS})
    return {str(a): {k: mean(m[k] for m in patches[a]) for k in main.METRIC_KEYS} for a in levels}


def run(job, strengths, write_json):
    args = parse_args(["--model", PSRF_HIF, "--dataset", job["dataset"], "--training_batch", "8",
                       "--psrf_width", "64", "--psrf_schedule", "linear", "--device", job["device"],
                       "--checkpoint", job["checkpoint"], "--data_root", job["data_root"],
                       "--seed", str(job["seed"]), "--eval_seed", str(job["eval_seed"])])
    test, predict, degrade, device, details = MODEL_BUILDERS[PSRF_HIF](args)
    if details.get("inference_mode") != "full_scene":
        raise ValueError("PSRF main-table sweep requires full-scene inference")
    if "epoch" in job and details["checkpoint_epoch"] + 1 != job["epoch"]:
        raise ValueError("PSRF checkpoint epoch mismatch")
    root = Path(job["result_dir"])
    table = root / "main_table_10x10"
    resume = job["resume"] and (table / "manifest.json").is_file()
    weights = {"model": dict(path=args.checkpoint, sha256=main.file_sha256(args.checkpoint))}
    metadata = dict(method=PSRF_HIF, dataset=args.dataset, mode="mixed", checkpoint=args.checkpoint,
                    checkpoint_sha256=weights["model"]["sha256"], data_root=args.data_root,
                    seed=args.seed, device=str(device), degradation="physical", mtf_nyquist=0.2,
                    psf_truncate=3.0, **details)
    # Both endpoints come from a fresh main-table evaluation (or its verified resume).
    summary = main.run_multiseed_suite(test, predict, degrade, device=device, output_dir=table,
        metadata=metadata, geometry_seeds=args.geometry_seeds, cases=args.cases, eval_seed=args.eval_seed,
        resume_output=resume, overwrite_output=not resume)
    conditions = summary["test_conditions"]
    inputs = {k: v for k, v in conditions.items() if k != "model"}
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    identity = dict(protocol=job["protocol"], input_sha256=digest, weights=weights, method=PSRF_HIF,
                    dataset=args.dataset, eval_seed=args.eval_seed, seed=args.seed, device=str(device),
                    inference_mode="full_scene", epoch=details["checkpoint_epoch"] + 1)
    rows = []

    def emit(a, values, std, seed_means):
        n = len(args.geometry_seeds) * args.cases if a else 1
        row = dict(dataset=args.dataset, method=PSRF_HIF, strength=a, protocol=job["protocol"],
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
