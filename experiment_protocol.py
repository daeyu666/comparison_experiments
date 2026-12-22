"""Frozen two-stage comparison protocol and model adapter registry.

User-facing entry points are root-level train.py and test.py. Model/data settings
remain centralized; EMR-Diff and PSRF variants allow a logged batch-size override
to adapt memory use to the server, without automatically scaling learning rate.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path
from emr_configuration import checkpoint_name, validate_hidden_channels, variant_suffix

ROOT = Path(__file__).resolve().parent

DATASETS = (
    "PaviaU", "Houston13", "Chikusei", "CAVE", "Botswana", "Augsburg"
)
MODES = ("registered", "mixed")
# Method-specific settings from the authors' released training entries.
REGISTERED_NEURAL_OPTIMIZERS = {
    "MoG-DCN": (1e-4, 1e-8, ()),
    "ESFS": (1e-4, 0.0, (100, 150, 175, 190, 195)),
}
PSRF_V3 = "PSRF-DiffNet-V3"
PSRF_V4 = "PSRF-DiffNet-V4"
PSRF_HIF = "PSRF-HIFTool"
PSRF_REGISTERED = (PSRF_V3, PSRF_V4, PSRF_HIF)
PSRF_VARIANTS = ("dense", "pca", "beta002", "noclip", "overlap")
REGISTERED_ONLY_METHODS = frozenset(("CNMF", "HySure", PSRF_V3, PSRF_V4, *REGISTERED_NEURAL_OPTIMIZERS))

# Synthetic x4 comparison protocol; EMR training batch may be overridden.
IMAGE_SIZE = 128
PATCH_SIZE = 64
STRIDE = 32
SCALE_RATIO = 4
DEGRADATION_MODE = "physical"
MTF_NYQUIST = 0.2
PSF_TRUNCATE = 3.0

REGISTERED_EPOCHS = 800
MIXED_EPOCHS = 600
BATCH_SIZE = 1
EMR_BATCH_SIZE = 2
LR = 1e-5
WEIGHT_DECAY = 5e-5
REGISTERED_SEED = 1001
MIXED_SEED = 10
EVAL_SEED = 1234

# Formal stage-2 mixture.
IDENTITY_PROBABILITY = 0.10
DEFORMED_PROBABILITY = 0.90
MAX_TRANSLATION = 4.0
MAX_ROTATION_DEG = 2.0
MAX_LOCAL_PX = 4.0
CONTROL_GRID = 5
MIN_JACOBIAN = 0.5

VALIDATION_CASES = 5
TEST_CASES = 10
TEST_GEOMETRY_SEEDS = tuple(range(10001, 10011))
EARLY_STOP_PATIENCE_FIXED_BUDGET = 999999
EARLY_STOP_MIN_DELTA = 0.02
# Shared by every current/future ModelAdapter in both synthetic training stages.
# New methods must consume --validation_interval from the root launcher.
DATASET_VALIDATION_INTERVAL = {
    "PaviaU": 20,
    "Houston13": 10,
    "Chikusei": 5,
    "CAVE": 5,
    "Botswana": 20,
    "Augsburg": 10,
}


@dataclass(frozen=True)
class ModelAdapter:
    canonical: str
    folder: str
    registered_train: str
    mixed_train: str
    test_script: str
    real_train: str
    real_infer: str
    psrf_variant: str = ""
    psrf_batch: int = 0
    psrf_width: int = 64
    psrf_schedule: str = "linear"


_ADAPTERS = {
    "nonregsrnet": ModelAdapter(
        canonical="NonRegSRNet", folder="NonRegSRNet",
        registered_train="comparison/NonRegSRNet/train.py",
        mixed_train="comparison/NonRegSRNet/train.py",
        test_script="comparison/NonRegSRNet/test_hsi_deformed.py",
        real_train="", real_infer="",
    ),
    "drtnet": ModelAdapter(
        canonical="DRTNet", folder="DRTNet",
        registered_train="comparison/DRTNet/train.py",
        mixed_train="comparison/DRTNet/train_hsi_deformed.py",
        test_script="comparison/DRTNet/test_hsi_deformed.py",
        real_train="comparison/DRTNet/train_augsburg2_wald.py",
        real_infer="comparison/DRTNet/infer_augsburg2_wald.py",
    ),
    "clsnet": ModelAdapter(
        canonical="CLSNet",
        folder="CLSNet",
        registered_train="comparison/CLSNet/train.py",
        mixed_train="comparison/CLSNet/train_hsi_deformed.py",
        test_script="comparison/CLSNet/test_hsi_deformed.py",
        real_train="comparison/CLSNet/train_augsburg2_wald.py",
        real_infer="comparison/CLSNet/infer_augsburg2_wald.py",
    ),
    "uafl": ModelAdapter(
        canonical="UAFL",
        folder="UAFL",
        registered_train="comparison/UAFL/train.py",
        mixed_train="comparison/UAFL/train_hsi_deformed.py",
        test_script="comparison/UAFL/test_hsi_deformed.py",
        real_train="comparison/UAFL/train_augsburg2_wald.py",
        real_infer="comparison/UAFL/infer_augsburg2_wald.py",
    ),
    "emr-diff": ModelAdapter(
        canonical="EMR-Diff",
        folder="EMR-Diff",
        registered_train="comparison/EMR-Diff/Train.py",
        mixed_train="comparison/EMR-Diff/train_hsi_deformed.py",
        test_script="comparison/EMR-Diff/test_hsi_deformed.py",
        real_train="comparison/EMR-Diff/train_augsburg2_wald.py",
        real_infer="comparison/EMR-Diff/infer_augsburg2_wald.py",
    ),
    "cnmf": ModelAdapter(canonical="CNMF", folder="CNMF", registered_train="", mixed_train="",
                         test_script="comparison/CNMF/test.py", real_train="", real_infer=""),
    "hysure": ModelAdapter(canonical="HySure", folder="HySure", registered_train="", mixed_train="",
                           test_script="comparison/HySure/test.py", real_train="", real_infer=""),
    **{
        method.lower(): ModelAdapter(
            canonical=method, folder=method,
            registered_train=f"comparison/{method}/train.py", mixed_train="",
            test_script=f"comparison/{method}/test.py", real_train="", real_infer="",
        )
        for method in REGISTERED_NEURAL_OPTIMIZERS
    },
    "pmi-rfconet": ModelAdapter(
        canonical="PMI-RFCoNet", folder="PMI-RFCoNet",
        registered_train="comparison/PMI-RFCoNet/train.py",
        mixed_train="comparison/PMI-RFCoNet/train_hsi_deformed.py",
        test_script="comparison/PMI-RFCoNet/test_hsi_deformed.py",
        real_train="", real_infer="",
    ),
    "psrt": ModelAdapter(
        canonical="PSRT",
        folder="PSRT",
        registered_train="comparison/PSRT/train.py",
        mixed_train="comparison/PSRT/train_hsi_deformed.py",
        test_script="comparison/PSRT/test_hsi_deformed.py",
        real_train="", real_infer="",
    ),
    "sa-rfm": ModelAdapter(
        canonical="SA-RFM",
        folder="SA-RFM",
        registered_train="comparison/SA-RFM/train.py",
        mixed_train="comparison/SA-RFM/train_hsi_deformed.py",
        test_script="comparison/SA-RFM/test_hsi_deformed.py",
        # Only the common synthetic x4 protocol is currently implemented.
        real_train="",
        real_infer="",
    ),
    "psrf-hiftool": ModelAdapter(
        canonical=PSRF_HIF, folder="PSRF-HIFTool/hiftool_b8",
        registered_train="comparison/PSRF-DiffNet-V2/train.py",
        mixed_train="comparison/PSRF-DiffNet-V2/train_hsi_deformed.py",
        test_script="comparison/PSRF-DiffNet-V2/test_hsi_deformed.py",
        real_train="", real_infer="", psrf_variant="hiftool", psrf_batch=8,
    ),
    "psrf-diffnet-v4": ModelAdapter(
        canonical=PSRF_V4, folder="PSRF-DiffNet-V4/paper_b8",
        registered_train="comparison/PSRF-DiffNet-V2/train.py",
        mixed_train="", test_script="comparison/PSRF-DiffNet-V2/test_hsi_deformed.py",
        real_train="", real_infer="", psrf_variant="paper", psrf_batch=8,
    ),
    "psrf-diffnet-v3": ModelAdapter(
        canonical=PSRF_V3, folder="PSRF-DiffNet-V3/dense_b4",
        registered_train="comparison/PSRF-DiffNet-V2/train.py",
        mixed_train="", test_script="comparison/PSRF-DiffNet-V2/test_hsi_deformed.py",
        real_train="", real_infer="", psrf_variant="dense", psrf_batch=4,
    ),
    "psrf-diffnet": ModelAdapter(
        canonical="PSRF-DiffNet",
        folder="PSRF-DiffNet-V2",
        registered_train="comparison/PSRF-DiffNet-V2/train.py",
        mixed_train="comparison/PSRF-DiffNet-V2/train_hsi_deformed.py",
        test_script="comparison/PSRF-DiffNet-V2/test_hsi_deformed.py",
        # This adapter targets the shared synthetic x4 protocol. Real-world
        # Augsburg Wald training/inference is not implemented for PSRF-DiffNet.
        real_train="",
        real_infer="",
    ),
    "moe-pnp": ModelAdapter(
        canonical="MoE-PNP",
        folder="MoE-PNP",
        registered_train="comparison/MoE-PNP/train.py",
        mixed_train="comparison/MoE-PNP/train_hsi_deformed.py",
        test_script="comparison/MoE-PNP/test_hsi_deformed.py",
        real_train="",
        real_infer="",
    ),
    "m2dtn": ModelAdapter(
        canonical="M2DTN",
        folder="M2DTN",
        registered_train="comparison/M2DTN/train.py",
        mixed_train="comparison/M2DTN/train_hsi_deformed.py",
        test_script="comparison/M2DTN/test_hsi_deformed.py",
        real_train="",
        real_infer="",
    ),
    "ir-arf": ModelAdapter(
        canonical="IR&ArF",
        folder="IR-ArF",
        registered_train="comparison/IR-ArF/train.py",
        mixed_train="comparison/IR-ArF/train.py",
        test_script="comparison/IR-ArF/test_hsi_deformed.py",
        real_train="",
        real_infer="",
    ),
}
REAL_CLASSICAL_METHODS = ("CNMF", "HySure")
REAL_NEW_NEURAL_METHODS = ("MoG-DCN", "PSRT", "ESFS", "M2DTN", "PMI-RFCoNet", "MoE-PNP", "SA-RFM", PSRF_HIF)
REAL_METHODS = ("CNMF", "HySure", "MoG-DCN", "PSRT", "ESFS", "CLSNet", "EMR-Diff",
                "M2DTN", "PMI-RFCoNet", "MoE-PNP", "SA-RFM", "UAFL", PSRF_HIF)
_REAL_SHARED_ENTRY = "comparison/real_augsburg/run.py"
for _method in (*REAL_CLASSICAL_METHODS, *REAL_NEW_NEURAL_METHODS):
    _key = _method.lower()
    _ADAPTERS[_key] = replace(
        _ADAPTERS[_key],
        real_train=_REAL_SHARED_ENTRY if _method in REAL_NEW_NEURAL_METHODS else "",
        real_infer=_REAL_SHARED_ENTRY,
    )

_ALIASES = {
    "mogdcn": "mog-dcn",
    "nonregsrnet": "nonregsrnet",
    "nonreg": "nonregsrnet",
    "nonreg-srnet": "nonregsrnet",
    "nonreg_srnet": "nonregsrnet",
    "drt": "drtnet",
    "drt-net": "drtnet",
    "drtnet": "drtnet",
    "ua": "uafl",
    "uafl": "uafl",
    "emr": "emr-diff",
    "emrdiff": "emr-diff",
    "emr_diff": "emr-diff",
    "emr-diff": "emr-diff",
    "psrt": "psrt",
    "psrt-net": "psrt",
    "sa-rfm": "sa-rfm",
    "sarfm": "sa-rfm",
    "safm": "sa-rfm",
    "sa_rfm": "sa-rfm",
    "psrf-diffnet-hiftool": "psrf-hiftool",
    "psrf-v4": "psrf-diffnet-v4",
    "psrfv4": "psrf-diffnet-v4",
    "psrf-v3": "psrf-diffnet-v3",
    "psrfv3": "psrf-diffnet-v3",
    "psrf-diffnet-v2": "psrf-diffnet",
    "psrf": "psrf-diffnet",
    "psrf_diffnet": "psrf-diffnet",
    "psrf-diffnet": "psrf-diffnet",
    "moe-pnp": "moe-pnp",
    "moepnp": "moe-pnp",
    "pmirfconet": "pmi-rfconet",
    "pmi_rfconet": "pmi-rfconet",
    "pmi-rfco": "pmi-rfconet",
    "m2dtn": "m2dtn",
    "m2-dtn": "m2dtn",
    "ir-arf": "ir-arf",
    "irarf": "ir-arf",
    "ir&arf": "ir-arf",
}


def resolve_model(name: str) -> ModelAdapter:
    key = name.strip().lower()
    key = _ALIASES.get(key, key)
    if key not in _ADAPTERS:
        supported = ", ".join(adapter.canonical for adapter in _ADAPTERS.values())
        raise ValueError(
            f"Unsupported model={name!r}. Registered unified adapters: {supported}"
        )
    return _ADAPTERS[key]


def psrf_method(variant):
    if variant == "hiftool":
        return PSRF_HIF
    if variant == "paper":
        return PSRF_V4
    return PSRF_V3 if variant else "PSRF-DiffNet"


def add_psrf_options(parser):
    parser.add_argument("--psrf_schedule", choices=("linear", "cosine"),
                        help="PSRF-HIFTool linear (upstream) or cosine (all 8 steps)")
    parser.add_argument("--psrf_width", type=int, choices=(64, 96),
                        help="PSRF-HIFTool feature width (default 64)")


def psrf_run(adapter, variant=None, batch=None, width=None, schedule=None):
    if schedule is not None:
        if adapter.canonical != PSRF_HIF or schedule not in ("linear", "cosine"):
            raise ValueError("--psrf_schedule requires PSRF-HIFTool and linear or cosine")
        adapter = replace(adapter, psrf_schedule=schedule)
    if width is not None:
        if adapter.canonical != PSRF_HIF or width not in (64, 96):
            raise ValueError("--psrf_width requires PSRF-HIFTool and width 64 or 96")
        adapter = replace(adapter, psrf_width=width)
    if adapter.canonical in (PSRF_V4, PSRF_HIF):
        if variant is not None:
            raise ValueError(f"{adapter.canonical} has a fixed architecture")
        batch = adapter.psrf_batch if batch is None else batch
        if batch < 1:
            raise ValueError("Batch size must be positive")
        suffix = "" if adapter.psrf_width == 64 else f"_w{adapter.psrf_width}"
        if adapter.psrf_schedule == "cosine":
            suffix += "_cosine"
        return replace(adapter, folder=f"{adapter.canonical}/{adapter.psrf_variant}{suffix}_b{batch}",
                       psrf_batch=batch)
    if adapter.canonical != PSRF_V3:
        if variant is not None:
            raise ValueError("--psrf_variant requires PSRF-V3")
        return adapter
    variant = variant or adapter.psrf_variant
    batch = adapter.psrf_batch if batch is None else batch
    if variant not in PSRF_VARIANTS or batch < 1:
        raise ValueError("Invalid PSRF V3 variant or batch size")
    return replace(adapter, folder=f"{PSRF_V3}/{variant}_b{batch}",
                   psrf_variant=variant, psrf_batch=batch)


def _hiftool_options(adapter):
    return ["--psrf_width", str(adapter.psrf_width), "--psrf_schedule", adapter.psrf_schedule]


def checkpoint_path(adapter: ModelAdapter, dataset: str, mode: str, hidden_channels=None) -> Path:
    if mode not in MODES:
        raise ValueError(mode)
    family = "physical" if mode == "registered" else "hsi_warp_final"
    name = checkpoint_name("best", hidden_channels) if adapter.canonical == "EMR-Diff" else "best.pth.tar"
    return ROOT / "comparison" / adapter.folder / "checkpoints" / family / dataset / name


def model_hidden_channels(adapter, hidden_channels):
    if hidden_channels is not None and adapter.canonical != "EMR-Diff":
        raise ValueError("--hidden_channels currently applies only to EMR-Diff")
    return validate_hidden_channels(hidden_channels)


def log_dir(adapter: ModelAdapter, dataset: str, mode: str) -> Path:
    family = "physical" if mode == "registered" else "hsi_warp_final"
    return ROOT / "comparison" / adapter.folder / "logs" / family / dataset


def checkpoint_dir(adapter: ModelAdapter, dataset: str, mode: str) -> Path:
    family = "physical" if mode == "registered" else "hsi_warp_final"
    return ROOT / "comparison" / adapter.folder / "checkpoints" / family / dataset


def output_dir(adapter: ModelAdapter, dataset: str, mode: str) -> Path:
    family = "physical" if mode == "registered" else "hsi_warp_final"
    return ROOT / "comparison" / adapter.folder / "outputs" / family / dataset


def _shared_geometry_args():
    return [
        "--max_translation", str(MAX_TRANSLATION),
        "--max_rotation_deg", str(MAX_ROTATION_DEG),
        "--max_local_px", str(MAX_LOCAL_PX),
        "--control_grid", str(CONTROL_GRID),
        "--min_jacobian", str(MIN_JACOBIAN),
    ]


def training_batch_size(adapter: ModelAdapter, override=None, *, real=False):
    if adapter.canonical in PSRF_REGISTERED and not real:
        return psrf_run(adapter, batch=override).psrf_batch
    if override is not None:
        if adapter.canonical != "EMR-Diff":
            raise ValueError("--batch_size override currently applies only to EMR-Diff")
        if override < 1:
            raise ValueError("--batch_size must be >=1")
        return int(override)
    if adapter.canonical == "EMR-Diff":
        return EMR_BATCH_SIZE
    return REAL_BATCH_SIZE if real else BATCH_SIZE


def resolve_resume_checkpoint(adapter, dataset, mode, resume, hidden_channels=None):
    if not resume:
        return None
    if resume != "auto":
        path = Path(resume).expanduser().resolve()
    else:
        directory = checkpoint_dir(adapter, dataset, mode)
        candidates = list(directory.glob("model_epoch_*.pth.tar")) if validate_hidden_channels(hidden_channels) == 64 else []
        numbered = []
        for candidate in candidates:
            try:
                numbered.append((int(candidate.name.split("model_epoch_")[1].split(".")[0]), candidate))
            except ValueError:
                continue
        # Old EMR stage-1 runs saved numbered checkpoints; current adapters
        # also maintain last.pth.tar. Never silently substitute best weights.
        name = checkpoint_name("last", hidden_channels) if adapter.canonical == "EMR-Diff" else "last.pth.tar"
        path = directory / name
        if not path.is_file() and numbered:
            path = max(numbered, key=lambda pair: pair[0])[1]
    if not path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")
    return path


def build_train_command(adapter: ModelAdapter, dataset: str, mode: str, device: str, batch_size=None,
                        *, epochs=None, resume=None, hidden_channels=None, lr_override=None,
                        grad_clip_override=None, resume_optimizer_override=False,
                        repair_bn_stats=False, bn_calibration_batches=32):
    if dataset not in DATASETS:
        raise ValueError(f"Unsupported dataset={dataset!r}")
    if mode not in MODES:
        raise ValueError(f"Unsupported mode={mode!r}")
    if adapter.canonical in ("CNMF", "HySure"):
        raise NotImplementedError(f"{adapter.canonical} has no dataset pretraining. Run test.py --model {adapter.canonical} --dataset {dataset} --mode registered")
    if adapter.canonical in PSRF_REGISTERED:
        adapter = psrf_run(adapter, batch=batch_size)
    if adapter.canonical in REGISTERED_ONLY_METHODS and mode != "registered":
        raise ValueError(f"{adapter.canonical} is Registered-only; mixed training is disabled")
    if adapter.canonical == "NonRegSRNet":
        raise NotImplementedError(
            "NonRegSRNet uses fresh self-supervised optimization per observation pair. "
            "No registered/mixed dataset pretraining is required. Use "
            "python test.py --model NonRegSRNet --dataset <Dataset> --mode <registered|mixed>, "
            "or comparison/NonRegSRNet/train.py --pair observed.npz --srf_weights weights.npy "
            "--output_dir <directory> for one pair."
        )
    if grad_clip_override is not None or resume_optimizer_override or repair_bn_stats or bn_calibration_batches!=32:
        if adapter.canonical != "PMI-RFCoNet":
            raise ValueError("--grad_clip/--resume_optimizer_override/--repair_bn_stats apply only to PMI-RFCoNet")
        if grad_clip_override is not None and grad_clip_override < 0:
            raise ValueError("--grad_clip must be nonnegative")
        if resume_optimizer_override and not resume:
            raise ValueError("--resume_optimizer_override requires --resume")
    if repair_bn_stats and not resume:
        raise ValueError("--repair_bn_stats requires --resume")
    if bn_calibration_batches<1:
        raise ValueError("--bn_calibration_batches must be positive")
    if lr_override is not None:
        if adapter.canonical not in ("IR&ArF","PMI-RFCoNet"):
            raise ValueError("--lr override is supported only by IR&ArF and PMI-RFCoNet")
        maximum=0.001 if adapter.canonical=="PMI-RFCoNet" else 0.0002
        if not 0 < lr_override <= maximum:
            raise ValueError(f"--lr must be positive and no larger than the upstream {maximum:g}")
    if adapter.canonical == "IR&ArF":
        if batch_size is not None and batch_size != BATCH_SIZE:
            raise ValueError("IR&ArF currently uses the shared batch_size=1 protocol")
        total_epochs = epochs if epochs is not None else (REGISTERED_EPOCHS if mode == "registered" else MIXED_EPOCHS)
        if total_epochs < 1:
            raise ValueError("--epochs must be >=1")
        script = adapter.registered_train if mode == "registered" else adapter.mixed_train
        stage1 = checkpoint_path(adapter, dataset, "registered")
        resume_path = resolve_resume_checkpoint(adapter, dataset, mode, resume, hidden_channels)
        if mode == "mixed" and not stage1.is_file() and resume_path is None:
            raise FileNotFoundError(f"IR&ArF registered checkpoint required before mixed training: {stage1}")
        cmd = [
            sys.executable, str(ROOT / script),
            "--dataset", dataset,
            "--image_size", str(IMAGE_SIZE),
            "--patch_size", str(PATCH_SIZE),
            "--stride", str(STRIDE),
            "--scale_ratio", str(SCALE_RATIO),
            "--degradation_mode", DEGRADATION_MODE,
            "--mtf_nyquist", str(MTF_NYQUIST),
            "--psf_truncate", str(PSF_TRUNCATE),
            *_shared_geometry_args(),
            "--registered_probability", str(IDENTITY_PROBABILITY),
            "--stage", mode,
            "--epochs", str(total_epochs),
            "--batch_size", str(BATCH_SIZE),
            "--lr", str(0.0002 if lr_override is None else lr_override),
            "--seed", str(REGISTERED_SEED if mode == "registered" else MIXED_SEED),
            "--device", device,
            "--validation_interval", str(DATASET_VALIDATION_INTERVAL[dataset]),
            "--checkpoint_dir", str(checkpoint_dir(adapter, dataset, mode).relative_to(ROOT)),
            "--log_dir", str(log_dir(adapter, dataset, mode).relative_to(ROOT)),
        ]
        if mode == "mixed" and stage1.is_file():
            cmd += ["--init_checkpoint", str(stage1.relative_to(ROOT))]
        if resume_path:
            cmd += ["--resume", str(resume_path)]
        return cmd

    resolved_batch = training_batch_size(adapter, batch_size)
    width = model_hidden_channels(adapter, hidden_channels)
    if epochs is not None and epochs < 1:
        raise ValueError("--epochs must be >=1")
    total_epochs = epochs if epochs is not None else (REGISTERED_EPOCHS if mode == "registered" else MIXED_EPOCHS)
    # Preserve method-specific optimization settings where the released paper
    # differs from the common comparison defaults. PSRF-DiffNet uses Adam at
    # 1e-4 with no weight decay in its released training entry point.
    if adapter.canonical in REGISTERED_NEURAL_OPTIMIZERS:
        optimizer_lr, optimizer_weight_decay, _ = REGISTERED_NEURAL_OPTIMIZERS[adapter.canonical]
    elif adapter.canonical in ("PSRF-DiffNet", *PSRF_REGISTERED):
        optimizer_lr, optimizer_weight_decay = 1e-4, 0.0
    elif adapter.canonical == "PMI-RFCoNet":
        optimizer_lr, optimizer_weight_decay = (1e-3 if lr_override is None else lr_override), 0.0
    elif adapter.canonical == "PSRT":
        # Released PSRT training: AdamW, lr=1e-4, weight_decay=1e-4, L1 loss.
        optimizer_lr, optimizer_weight_decay = 1e-4, 1e-4
    elif adapter.canonical == "SA-RFM":
        # Released SA-RFM training uses AdamW(lr=1e-4, weight_decay=1e-4).
        optimizer_lr, optimizer_weight_decay = 1e-4, 1e-4
    else:
        optimizer_lr, optimizer_weight_decay = LR, WEIGHT_DECAY
    resume_path = resolve_resume_checkpoint(adapter, dataset, mode, resume, hidden_channels)

    script = adapter.registered_train if mode == "registered" else adapter.mixed_train
    cmd = [sys.executable, str(ROOT / script)]
    if adapter.canonical == "PMI-RFCoNet":
        if grad_clip_override is not None:
            cmd += ["--grad_clip",str(grad_clip_override)]
        if resume_optimizer_override:
            cmd.append("--resume_optimizer_override")
        if repair_bn_stats:
            cmd += ["--repair_bn_stats","--bn_calibration_batches",str(bn_calibration_batches)]

    if mode == "registered":
        common = [
            "--dataset", dataset,
            "--image_size", str(IMAGE_SIZE),
            "--patch_size", str(PATCH_SIZE),
            "--stride", str(STRIDE),
            "--scale_ratio", str(SCALE_RATIO),
            "--degradation_mode", DEGRADATION_MODE,
            "--mtf_nyquist", str(MTF_NYQUIST),
            "--psf_truncate", str(PSF_TRUNCATE),
            "--train_misalignment_mode", "registered",
            "--epochs", str(total_epochs),
            "--batch_size", str(resolved_batch),
            "--lr", str(optimizer_lr),
            "--weight_decay", str(optimizer_weight_decay),
            "--seed", str(REGISTERED_SEED),
            "--device", device,
            "--validation_interval", str(DATASET_VALIDATION_INTERVAL[dataset]),
            "--early_stop_patience", str(EARLY_STOP_PATIENCE_FIXED_BUDGET),
            "--early_stop_min_delta", str(EARLY_STOP_MIN_DELTA),
            "--checkpoint_dir", str(checkpoint_dir(adapter, dataset, mode).relative_to(ROOT)),
            "--log_dir", str(log_dir(adapter, dataset, mode).relative_to(ROOT)),
        ]
        if adapter.canonical == "EMR-Diff":
            common += [
                "--hidden_channels", str(width),
                "--optimizer", "AdamW",
                "--eval_seed", str(EVAL_SEED),
                "--output_dir", str(output_dir(adapter, dataset, mode).relative_to(ROOT)),
            ]
        if adapter.canonical in PSRF_REGISTERED:
            common += ["--psrf_variant", adapter.psrf_variant, "--eval_seed", str(EVAL_SEED),
                       "--grad_clip", "0" if adapter.psrf_variant == "noclip" else "1"]
        if adapter.canonical == PSRF_HIF:
            common += ["--n_timestep", "8", *_hiftool_options(adapter)]
        cmd += common
        if resume_path:
            cmd += ["--resume", str(resume_path)]
        return cmd

    stage1 = (checkpoint_path(adapter, dataset, "registered", hidden_channels)
              if hidden_channels is not None else checkpoint_path(adapter, dataset, "registered"))
    if not stage1.is_file() and resume_path is None:
        raise FileNotFoundError(
            f"Stage-1 best checkpoint is required before mixed training: {stage1}"
        )
    cmd += [
        "--dataset", dataset,
        "--image_size", str(IMAGE_SIZE),
        "--patch_size", str(PATCH_SIZE),
        "--stride", str(STRIDE),
        "--scale_ratio", str(SCALE_RATIO),
        "--degradation_mode", DEGRADATION_MODE,
        "--mtf_nyquist", str(MTF_NYQUIST),
        "--psf_truncate", str(PSF_TRUNCATE),
        *_shared_geometry_args(),
        "--registered_probability", str(IDENTITY_PROBABILITY),
        "--epochs", str(total_epochs),
        "--batch_size", str(resolved_batch),
        "--lr", str(optimizer_lr),
        "--weight_decay", str(optimizer_weight_decay),
        "--seed", str(MIXED_SEED),
        "--device", device,
        "--validation_interval", str(DATASET_VALIDATION_INTERVAL[dataset]),
        "--validation_cases", str(VALIDATION_CASES),
        "--early_stop_patience", str(EARLY_STOP_PATIENCE_FIXED_BUDGET),
        "--early_stop_min_delta", str(EARLY_STOP_MIN_DELTA),
        "--checkpoint_dir", str(checkpoint_dir(adapter, dataset, mode).relative_to(ROOT)),
        "--log_dir", str(log_dir(adapter, dataset, mode).relative_to(ROOT)),
        "--init_checkpoint", str(stage1.relative_to(ROOT)),
    ]
    if adapter.canonical == PSRF_HIF:
        cmd += ["--psrf_variant", "hiftool", "--n_timestep", "8", *_hiftool_options(adapter),
                "--eval_seed", str(EVAL_SEED), "--grad_clip", "1"]
    if adapter.canonical == "EMR-Diff":
        cmd += ["--eval_seed", str(EVAL_SEED), "--hidden_channels", str(width)]
    if resume_path:
        cmd += ["--resume", str(resume_path)]
    return cmd


def build_test_command(adapter: ModelAdapter, dataset: str, mode: str, device: str, *,
                       geometry_seeds=None, cases=TEST_CASES, eval_seed=EVAL_SEED,
                       data_root="./data/raw", checkpoint_override="", output_override="",
                       max_samples=0, resume_output=False, overwrite_output=False,
                       legacy_single_seed=False, check_files=True, hidden_channels=None, nonreg_options=None, classical_options=None):
    if dataset not in DATASETS:
        raise ValueError(f"Unsupported dataset={dataset!r}")
    if mode not in MODES:
        raise ValueError(f"Unsupported mode={mode!r}")
    model_hidden_channels(adapter, hidden_channels)
    if adapter.canonical in ("CNMF", "HySure"):
        if mode != "registered":
            raise ValueError(f"{adapter.canonical} is Registered-only; mixed/warp tests are disabled")
        if checkpoint_override:
            raise ValueError(f"{adapter.canonical} does not use a pretrained checkpoint")
        if resume_output or overwrite_output:
            raise ValueError("Classical Registered evaluation does not use multiseed output controls")
        from comparison.traditional.options import benchmark_command
        return benchmark_command(ROOT, adapter.canonical, dataset, device, data_root=data_root,
            output_override=output_override,max_samples=max_samples,eval_seed=eval_seed,
            options=classical_options)
    if adapter.canonical == "NonRegSRNet":
        if checkpoint_override:
            raise ValueError("NonRegSRNet uses independent pairwise fits; pretrained checkpoint is not accepted")
        from comparison.NonRegSRNet.options import benchmark_command
        return benchmark_command(
            ROOT, dataset, mode, device,
            geometry_seeds=TEST_GEOMETRY_SEEDS if geometry_seeds is None else geometry_seeds,
            cases=cases, eval_seed=eval_seed, data_root=data_root,
            output_override=output_override, max_samples=max_samples,
            resume_output=resume_output, overwrite_output=overwrite_output,
            legacy_single_seed=legacy_single_seed, fit_options=nonreg_options,
        )
    if adapter.canonical in REGISTERED_ONLY_METHODS:
        if mode != "registered":
            raise ValueError(f"{adapter.canonical} is Registered-only; mixed/warp tests are disabled")
        if resume_output or overwrite_output or max_samples < 0:
            raise ValueError("Invalid registered evaluation settings")

    checkpoint = Path(checkpoint_override).resolve() if checkpoint_override else (
        checkpoint_path(adapter, dataset, mode, hidden_channels) if hidden_channels is not None
        else checkpoint_path(adapter, dataset, mode)
    )
    if check_files and not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    if mode == "mixed" and not legacy_single_seed:
        seeds = TEST_GEOMETRY_SEEDS if geometry_seeds is None else geometry_seeds
        if not seeds or len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds) or cases < 1 or max_samples < 0:
            raise ValueError("Invalid multiseed evaluation settings")
        cmd = [sys.executable, str(ROOT / "test_multiseed_deformation.py"),
               "--model", adapter.canonical, "--dataset", dataset, "--mode", "mixed",
               "--checkpoint", str(checkpoint), "--data_root", str(data_root),
               "--device", device, "--seed", str(MIXED_SEED),
               "--geometry_seeds", *map(str, seeds), "--cases", str(cases),
               "--eval_seed", str(eval_seed), "--max_samples", str(max_samples)]
        if adapter.canonical == PSRF_HIF:
            cmd += ["--training_batch", str(adapter.psrf_batch), *_hiftool_options(adapter)]
        if output_override:
            cmd += ["--output_dir", str(output_override)]
        if resume_output:
            cmd.append("--resume_output")
        if overwrite_output:
            cmd.append("--overwrite_output")
        if hidden_channels is not None:
            cmd += ["--hidden_channels", str(hidden_channels)]
        return cmd

    if adapter.canonical in REGISTERED_ONLY_METHODS or (adapter.canonical == PSRF_HIF and mode == "registered"):
        target = (Path(output_override) / "summary.json" if output_override else
                  output_dir(adapter, dataset, mode) / ("smoke_summary.json" if max_samples else "summary.json"))
        return [
            sys.executable, str(ROOT / adapter.test_script), "--dataset", dataset,
            "--device", device, "--checkpoint", str(checkpoint), "--data_root", str(data_root),
            "--test_mode", "registered_only", "--eval_seed", str(eval_seed),
            "--max_samples", str(max_samples), "--output_json", str(target),
            *(["--psrf_variant", adapter.psrf_variant, "--training_batch", str(adapter.psrf_batch)]
              if adapter.canonical in PSRF_REGISTERED else []),
            *(["--n_timestep", "8", *_hiftool_options(adapter)] if adapter.canonical == PSRF_HIF else []),
        ]
    output = Path(output_override) / "legacy_test.json" if output_override else (
        ROOT / "comparison" / adapter.folder / "outputs" / "unified_two_stage"
        / dataset / f"{adapter.canonical.replace('-', '')}_{mode}_seed{MIXED_SEED}{variant_suffix(hidden_channels)}.json"
    )
    cmd = [
        sys.executable,
        str(ROOT / adapter.test_script),
        "--dataset", dataset,
        "--image_size", str(IMAGE_SIZE),
        "--patch_size", str(PATCH_SIZE),
        "--stride", str(STRIDE),
        "--scale_ratio", str(SCALE_RATIO),
        "--degradation_mode", DEGRADATION_MODE,
        "--mtf_nyquist", str(MTF_NYQUIST),
        "--psf_truncate", str(PSF_TRUNCATE),
        *_shared_geometry_args(),
        "--seed", str(MIXED_SEED),
        "--cases", str(cases),
        "--device", device,
        "--test_mode", (
            "registered_only" if mode == "registered" else "registered_and_warp"
        ),
        "--checkpoint", str(checkpoint),
        "--data_root", str(data_root),
        "--output_json", str(output),
    ]
    if adapter.canonical == PSRF_HIF:
        cmd += ["--psrf_variant", "hiftool", "--n_timestep", "8", *_hiftool_options(adapter),
                "--training_batch", str(adapter.psrf_batch)]
    if adapter.canonical in ("PMI-RFCoNet", "PSRF-DiffNet", PSRF_HIF):
        cmd += ["--eval_seed", str(eval_seed), "--max_samples", str(max_samples)]
    if adapter.canonical == "EMR-Diff":
        cmd += ["--eval_seed", str(eval_seed)]
        if hidden_channels is not None:
            cmd += ["--hidden_channels", str(hidden_channels)]
    return cmd



# Frozen real-world Augsburg-2 center-heldout Wald x3 protocol.
REAL_WALD_CACHE_NAME = "augsburg2_wald_center_holdout"
REAL_RADIOMETRY_NAME = "Augsburg2_Wald_center_holdout_radiometry.json"
REAL_SPLIT_PROTOCOL = "Augsburg2-Wald-center-holdout-v1"
REAL_TEST_BBOX_30M = (24, 36, 72, 84)
REAL_TEST_BBOX_10M = (72, 108, 216, 252)
REAL_FORBIDDEN_BBOX_30M = (18, 30, 78, 90)
REAL_TRAIN_PATCH = 24
REAL_TRAIN_STRIDE = 6
REAL_EVAL_PATCH = 48
REAL_MIN_VALID_FRACTION = 0.80
REAL_BATCH_SIZE = 1
REAL_NUM_WORKERS = 0
REAL_EPOCHS = 100
REAL_LR = 1e-5
REAL_WEIGHT_DECAY = 5e-5
REAL_EVAL_INTERVAL = 5
REAL_SAVE_INTERVAL = 5
REAL_MONITOR = "ref_sam"
REAL_SEED = 10
REAL_EVAL_SEED = 1234
REAL_NATIVE_INFERENCE = "single_roi"
REAL_QNR_WINDOW_HR = 48
REAL_QNR_MIN_VALID_FRACTION = 0.80
REAL_QNR_SUPPORT_FRACTION = 0.01
REAL_CHECKPOINT_FAMILY = "augsburg2_wald_center_holdout"


def real_epoch_variant(epoch: int) -> str:
    if epoch < 1:
        raise ValueError("Expected a positive, one-based epoch")
    return f"epoch_{epoch}"


def real_method_folder(adapter: ModelAdapter) -> str:
    # hiftool_b8 is a synthetic x4 experiment, separate from the native x3 run.
    return PSRF_HIF if adapter.canonical == PSRF_HIF else adapter.folder


def real_checkpoint_dir(adapter: ModelAdapter) -> Path:
    return (
        ROOT / "comparison" / real_method_folder(adapter)
        / "checkpoints" / REAL_CHECKPOINT_FAMILY
    )


def real_log_dir(adapter: ModelAdapter) -> Path:
    return (
        ROOT / "comparison" / real_method_folder(adapter)
        / "logs" / REAL_CHECKPOINT_FAMILY
    )


def real_output_dir(adapter: ModelAdapter) -> Path:
    return (
        ROOT / "comparison" / real_method_folder(adapter)
        / "outputs" / REAL_CHECKPOINT_FAMILY
    )


def real_checkpoint_path(adapter: ModelAdapter, hidden_channels=None) -> Path:
    width = model_hidden_channels(adapter, hidden_channels)
    return real_checkpoint_dir(adapter) / (
        checkpoint_name("best", width) if adapter.canonical == "EMR-Diff" else "best.pth.tar"
    )


def _real_train_options(batch, epochs=REAL_EPOCHS):
    return [
        "--train_patch_size", str(REAL_TRAIN_PATCH), "--train_stride", str(REAL_TRAIN_STRIDE),
        "--eval_patch_size", str(REAL_EVAL_PATCH), "--min_valid_fraction", str(REAL_MIN_VALID_FRACTION),
        "--batch_size", str(batch), "--num_workers", str(REAL_NUM_WORKERS),
        "--epochs", str(epochs), "--lr", str(REAL_LR), "--weight_decay", str(REAL_WEIGHT_DECAY),
        "--eval_interval", str(REAL_EVAL_INTERVAL), "--save_interval", str(REAL_SAVE_INTERVAL),
        "--monitor", REAL_MONITOR, "--seed", str(REAL_SEED),
    ]


def resolve_real_data_paths(wald_root=None, radiometry_json=None):
    """Find the Wald cache and its nearby train-only radiometry file."""
    data = ROOT / "data"
    if wald_root is None:
        candidates = (
            data / REAL_WALD_CACHE_NAME,
            data,
            ROOT.parent / "S2Diff-MH" / "data" / REAL_WALD_CACHE_NAME,
        )
        wald_root = next((p for p in candidates if (p / "train" / "meta.json").is_file()),
                         candidates[0])
    wald_root = Path(wald_root).expanduser().absolute()
    if radiometry_json is None:
        data_dir = wald_root.parent if wald_root.name == REAL_WALD_CACHE_NAME else wald_root
        candidates = (
            data_dir / "calibration" / REAL_RADIOMETRY_NAME,
            data_dir / REAL_RADIOMETRY_NAME,
            wald_root / "calibration" / REAL_RADIOMETRY_NAME,
            wald_root / REAL_RADIOMETRY_NAME,
        )
        radiometry_json = next((p for p in candidates if p.is_file()), candidates[0])
    return wald_root.resolve(), Path(radiometry_json).expanduser().resolve()


def _real_cache_options(wald_root, radiometry_json):
    wald_root, radiometry_json = resolve_real_data_paths(wald_root, radiometry_json)
    return ["--wald_root", str(wald_root), "--radiometry_json", str(radiometry_json)]


def build_real_train_command(adapter: ModelAdapter, device: str, batch_size=None, *,
                             hidden_channels=None, epochs=None, resume=None, wald_root=None,
                             radiometry_json=None, checkpoint_directory=None, log_directory=None):
    if not adapter.real_train:
        raise NotImplementedError(f"{adapter.canonical} is a per-pair solver with no training; use test_real.py")
    batch = training_batch_size(adapter, batch_size, real=True)
    width = model_hidden_channels(adapter, hidden_channels)
    epochs = REAL_EPOCHS if epochs is None else epochs
    if epochs < 1:
        raise ValueError("--epochs must be positive")
    directory = Path(checkpoint_directory) if checkpoint_directory else real_checkpoint_dir(adapter)
    logs = Path(log_directory) if log_directory else real_log_dir(adapter)
    cmd = [
        sys.executable, str(ROOT / adapter.real_train), "--stage", "train", "--device", device,
        *_real_cache_options(wald_root, radiometry_json),
        "--checkpoint_dir", str(directory), "--log_dir", str(logs), *_real_train_options(batch, epochs),
    ]
    if adapter.real_train == _REAL_SHARED_ENTRY:
        cmd += ["--model", adapter.canonical]
    if adapter.canonical == "EMR-Diff":
        cmd += ["--eval_seed", str(REAL_EVAL_SEED), "--model_width", str(width)]
    if resume:
        path = Path(resume) if resume != "auto" else directory / (
            checkpoint_name("last", width) if adapter.canonical == "EMR-Diff" else "last.pth.tar"
        )
        cmd += ["--resume", str(path)]
    return cmd


def _real_test_checkpoint(adapter, checkpoint, hidden_channels, check_files):
    if adapter.canonical in REAL_CLASSICAL_METHODS:
        if checkpoint or hidden_channels is not None:
            raise ValueError(f"{adapter.canonical} does not use a pretrained checkpoint")
        return []
    path = Path(checkpoint) if checkpoint else real_checkpoint_path(adapter, hidden_channels)
    if check_files and not path.is_file():
        raise FileNotFoundError(f"Real Augsburg checkpoint not found: {path}")
    return ["--checkpoint", str(path)]


def build_real_reference_test_command(adapter: ModelAdapter, device: str, *,
                                      checkpoint=None, hidden_channels=None, wald_root=None,
                                      radiometry_json=None, output=None, check_files=True):
    script = adapter.real_train or (adapter.real_infer if adapter.canonical in REAL_CLASSICAL_METHODS else "")
    if not script:
        raise NotImplementedError(f"{adapter.canonical} has no real-world Augsburg Wald test adapter")
    width = model_hidden_channels(adapter, hidden_channels)
    cmd = [
        sys.executable, str(ROOT / script), "--stage", "test", "--device", device,
        *_real_cache_options(wald_root, radiometry_json),
        *_real_test_checkpoint(adapter, checkpoint, hidden_channels, check_files),
        *_real_train_options(1),
    ]
    if script == _REAL_SHARED_ENTRY:
        cmd += ["--model", adapter.canonical, "--save_root", str(output or real_output_dir(adapter))]
    if adapter.canonical == "EMR-Diff":
        cmd += ["--eval_seed", str(REAL_EVAL_SEED), "--model_width", str(width)]
    return cmd


def build_real_native_test_command(adapter: ModelAdapter, device: str, *,
                                   checkpoint=None, hidden_channels=None, wald_root=None,
                                   radiometry_json=None, output=None, check_files=True,
                                   write_tif=True):
    if not adapter.real_infer:
        raise NotImplementedError(f"{adapter.canonical} has no native Augsburg inference adapter")
    width = model_hidden_channels(adapter, hidden_channels)
    classical = adapter.canonical in REAL_CLASSICAL_METHODS
    cmd = [
        sys.executable, str(ROOT / adapter.real_infer), "--center_holdout",
        *_real_cache_options(wald_root, radiometry_json),
        *_real_test_checkpoint(adapter, checkpoint, hidden_channels, check_files),
        "--save_root", str(output or real_output_dir(adapter)),
        "--device", "cpu" if classical else device,
        "--qnr_window_hr", str(REAL_QNR_WINDOW_HR),
        "--qnr_min_valid_fraction", str(REAL_QNR_MIN_VALID_FRACTION),
        "--qnr_support_fraction", str(REAL_QNR_SUPPORT_FRACTION),
    ]
    if write_tif:
        cmd.append("--write_tif")
    if adapter.real_infer == _REAL_SHARED_ENTRY:
        cmd += ["--stage", "native", "--model", adapter.canonical]
    if adapter.canonical == "EMR-Diff":
        cmd += ["--eval_seed", str(REAL_EVAL_SEED)]
        if hidden_channels is not None:
            cmd += ["--model_width", str(width)]
    return cmd


def real_protocol_summary(adapter=None, batch_size=None, *, hidden_channels=None, epochs=None) -> str:
    classical = adapter and adapter.canonical in REAL_CLASSICAL_METHODS
    training = "per-pair numerical solver (no checkpoint)" if classical else (
        f"train={REAL_TRAIN_PATCH}/stride{REAL_TRAIN_STRIDE}, eval={REAL_EVAL_PATCH}; "
        f"epochs={REAL_EPOCHS if epochs is None else epochs}, AdamW lr={REAL_LR:g}, "
        f"wd={REAL_WEIGHT_DECAY:g}, batch={training_batch_size(adapter, batch_size, real=True) if adapter else REAL_BATCH_SIZE}; "
        f"best={REAL_MONITOR}"
    )
    if adapter and adapter.canonical == "EMR-Diff":
        training += f", base_channels={validate_hidden_channels(hidden_channels)}"
    if adapter and adapter.canonical == PSRF_HIF:
        training += ", PSRF width=64, cosine, 8 steps"
    return (
        f"{REAL_SPLIT_PROTOCOL}; x3 Wald; test30={REAL_TEST_BBOX_30M}, "
        f"test10={REAL_TEST_BBOX_10M}, forbidden30={REAL_FORBIDDEN_BBOX_30M}; "
        f"{training}; native inference={REAL_NATIVE_INFERENCE}; QNR window={REAL_QNR_WINDOW_HR}"
    )


def protocol_summary(adapter=None, batch_size=None, *, epochs=None, mode=None, hidden_channels=None, lr_override=None, grad_clip_override=None) -> str:
    if adapter and adapter.canonical in PSRF_REGISTERED:
        if adapter.canonical == PSRF_HIF and mode == "mixed":
            return (f"Mixed x4, physical MTF={MTF_NYQUIST}, PSRF-HIFTool width={adapter.psrf_width}, {adapter.psrf_schedule}, 8 steps, "
                    f"identity={IDENTITY_PROBABILITY}, deformed={DEFORMED_PROBABILITY}, "
                    f"Adam lr=0.0001, L1, batch={training_batch_size(adapter, batch_size)}, "
                    f"epochs={epochs or MIXED_EPOCHS}, monitor warp_PSNR")
        sampler = f"HIFTool width={adapter.psrf_width}, {adapter.psrf_schedule}, 8 steps, no warp augmentation" if adapter.canonical == PSRF_HIF else "DDPM 2000"
        return (f"Registered x4, physical MTF={MTF_NYQUIST}, {adapter.canonical} {adapter.psrf_variant}, "
                f"Adam lr=0.0001, L1, batch={training_batch_size(adapter, batch_size)}, "
                f"epochs={epochs or REGISTERED_EPOCHS}, {sampler}")
    if adapter and adapter.canonical == "IR&ArF":
        stage1_epochs = epochs if epochs is not None and mode == "registered" else REGISTERED_EPOCHS
        stage2_epochs = epochs if epochs is not None and mode == "mixed" else MIXED_EPOCHS
        return (
            f"x{SCALE_RATIO}, physical MTF={MTF_NYQUIST}, truncate={PSF_TRUNCATE}; "
            f"train={PATCH_SIZE}/stride{STRIDE}, eval={IMAGE_SIZE}; "
            f"stage1={stage1_epochs} epochs registered; "
            f"stage2={stage2_epochs} epochs: {IDENTITY_PROBABILITY:.0%} identity + "
            f"{DEFORMED_PROBABILITY:.0%} deformed, "
            f"dx/dy~U(-{MAX_TRANSLATION:g},{MAX_TRANSLATION:g}), "
            f"rot~U(-{MAX_ROTATION_DEG:g},{MAX_ROTATION_DEG:g}), "
            f"local amplitude~U(0,{MAX_LOCAL_PX:g}), minJac={MIN_JACOBIAN}; "
            f"IR&ArF optimizer=Adam lr={(0.0002 if lr_override is None else lr_override):g}, "
            f"StepLR(20,0.8), batch={BATCH_SIZE}; "
            f"loss=L1+0.1*NCC"
        )
    if adapter and adapter.canonical in ("CNMF", "HySure"):
        return "Registered only; no pretraining/checkpoint; CPU numerical solver per pair; known shared P0/SRF; public split and metrics"
    if adapter and adapter.canonical in REGISTERED_NEURAL_OPTIMIZERS:
        lr, wd, milestones = REGISTERED_NEURAL_OPTIMIZERS[adapter.canonical]
        schedule = f"MultiStepLR{milestones}, gamma=0.5" if milestones else "constant LR"
        return (
            f"Registered only, x{SCALE_RATIO}, physical MTF={MTF_NYQUIST}, "
            f"train={PATCH_SIZE}/stride{STRIDE}, eval={IMAGE_SIZE}; "
            f"epochs={epochs if epochs is not None else REGISTERED_EPOCHS}; "
            f"Adam lr={lr:g}, wd={wd:g}, {schedule}, L1, batch={training_batch_size(adapter, batch_size)}"
        )
    resolved_batch = training_batch_size(adapter, batch_size) if adapter else BATCH_SIZE
    stage1_epochs = epochs if epochs is not None and mode == "registered" else REGISTERED_EPOCHS
    stage2_epochs = epochs if epochs is not None and mode == "mixed" else MIXED_EPOCHS
    if adapter and adapter.canonical == "PMI-RFCoNet":
        optimizer_summary = (f"PMI-RFCoNet width=64, Adam lr={(0.001 if lr_override is None else lr_override):g} wd=0, "
                             f"grad_clip={(0 if grad_clip_override is None else grad_clip_override):g}, "
                             "L1, MultiStepLR(50,150,300; gamma=0.1)")
    elif adapter and adapter.canonical == "PSRT":
        optimizer_summary = "PSRT AdamW lr=0.0001, wd=0.0001, L1, clip_grad_norm=10, 2x3 pyramid W2W"
    elif adapter and adapter.canonical == "SA-RFM":
        optimizer_summary = "SA-RFM AdamW lr=0.0001, wd=0.0001, L_RFM+1.0*L_OTD, ODE=1"
    elif adapter and adapter.canonical == "PSRF-DiffNet":
        optimizer_summary = "PSRF-DiffNet Adam lr=0.0001, wd=0"
    else:
        optimizer_summary = f"AdamW lr={LR:g}, wd={WEIGHT_DECAY:g}"
    return (
        f"x{SCALE_RATIO}, physical MTF={MTF_NYQUIST}, truncate={PSF_TRUNCATE}; "
        f"train={PATCH_SIZE}/stride{STRIDE}, eval={IMAGE_SIZE}; "
        f"stage1={stage1_epochs} epochs registered; "
        f"stage2={stage2_epochs} epochs: {IDENTITY_PROBABILITY:.0%} identity + "
        f"{DEFORMED_PROBABILITY:.0%} deformed, "
        f"dx/dy~U(-{MAX_TRANSLATION:g},{MAX_TRANSLATION:g}), "
        f"rot~U(-{MAX_ROTATION_DEG:g},{MAX_ROTATION_DEG:g}), "
        f"local amplitude~U(0,{MAX_LOCAL_PX:g}), minJac={MIN_JACOBIAN}; "
        f"{optimizer_summary}, batch={resolved_batch}"
        + (f"; EMR hidden_channels={validate_hidden_channels(hidden_channels)}" if adapter and adapter.canonical == "EMR-Diff" else "")
    )
