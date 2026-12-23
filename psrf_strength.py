"""Build the mixed PSRF predictor for main-table strength sweeps."""
import multiseed_deformation_protocol as main
from experiment_protocol import PSRF_HIF
from test_multiseed_deformation import MODEL_BUILDERS, parse_args


def build(job):
    args = parse_args(["--model", PSRF_HIF, "--dataset", job["dataset"], "--training_batch", "8",
                       "--psrf_width", "64", "--psrf_schedule", "linear", "--device", job["device"],
                       "--checkpoint", job["checkpoint"], "--data_root", job["data_root"],
                       "--seed", str(job["seed"]), "--eval_seed", str(job["eval_seed"])])
    test, predict, degrade, device, details = MODEL_BUILDERS[PSRF_HIF](args)
    if details.get("inference_mode") != "full_scene":
        raise ValueError("PSRF main-table sweep requires full-scene inference")
    if "epoch" in job and details["checkpoint_epoch"] + 1 != job["epoch"]:
        raise ValueError("PSRF checkpoint epoch mismatch")
    weights = {"model": dict(path=args.checkpoint, sha256=main.file_sha256(args.checkpoint))}
    metadata = dict(method=PSRF_HIF, dataset=args.dataset, mode="mixed", checkpoint=args.checkpoint,
                    checkpoint_sha256=weights["model"]["sha256"], data_root=args.data_root,
                    seed=args.seed, device=str(device), degradation="physical", mtf_nyquist=0.2,
                    psf_truncate=3.0, **details)
    identity = dict(inference_mode="full_scene", epoch=details["checkpoint_epoch"] + 1)
    return args, test, predict, None, degrade, device, weights, metadata, identity
