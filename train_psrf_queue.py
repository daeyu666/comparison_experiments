"""Wait for external Chikusei registered training, then serialize the remaining PSRF runs."""
import argparse
import json
import pickle
import shlex
import subprocess
import sys
import time

from experiment_protocol import (
    ROOT, PSRF_HIF, add_psrf_options, checkpoint_dir, psrf_run, resolve_model,
)

TASKS = (("Chikusei", "mixed"), ("Houston13", "registered"),
         ("Houston13", "mixed"), ("Botswana", "mixed"))


def select_run(dataset, args):
    """Reuse each dataset's registered configuration, including nondefault schedules."""
    base = resolve_model(PSRF_HIF)
    candidates = []
    root = ROOT / "comparison" / PSRF_HIF
    for path in root.glob(f"hiftool*/checkpoints/physical/{dataset}/run_protocol.txt"):
        config = json.loads(path.read_text(encoding="utf-8"))["arguments"]
        run = psrf_run(base, batch=config["batch_size"], width=config.get("psrf_width"),
                       schedule=config.get("psrf_schedule"))
        if path.parent != checkpoint_dir(run, dataset, "registered"):
            continue
        if all(getattr(args, key) in (None, value) for key, value in (
            ("batch_size", run.psrf_batch), ("psrf_width", run.psrf_width),
            ("psrf_schedule", run.psrf_schedule),
        )):
            candidates.append(run)
    if len(candidates) > 1:
        raise ValueError(f"Multiple {dataset} runs: {[r.folder for r in candidates]}. "
                         "Select with --batch_size, --psrf_width or --psrf_schedule.")
    return candidates[0] if candidates else psrf_run(
        base, batch=args.batch_size, width=args.psrf_width, schedule=args.psrf_schedule)


def progress(path, dataset, mode):
    # Read only locally produced training checkpoints. Never allocate GPU storage.
    import torch
    state = torch.load(path, map_location="meta", weights_only=False)
    config = state["args"]
    if (state["method"], config["dataset"], state["training_stage"]) != (PSRF_HIF, dataset, mode):
        raise ValueError(f"Unexpected model, dataset or stage in {path}")
    epoch, target = int(state["epoch"]) + 1, int(config["epochs"])
    patience = config.get("early_stop_patience", 0)
    stopped = patience > 0 and state["bad_validations"] >= patience
    print(f"{dataset} {mode}: {epoch}/{target}", flush=True)
    return epoch >= target or stopped, target


def wait_registered(run, poll):
    folder = checkpoint_dir(run, "Chikusei", "registered")
    last = folder / "last.pth.tar"
    print(f"WAIT {last}", flush=True)
    previous = None
    while True:
        if last.is_file() and last.stat().st_mtime_ns != previous:
            stamp = last.stat().st_mtime_ns
            try:
                done, _ = progress(last, "Chikusei", "registered")
            except (EOFError, RuntimeError, OSError, pickle.UnpicklingError) as exc:
                # The external trainer overwrites last in place every epoch.
                print(f"Retrying checkpoint read: {exc}", flush=True)
            else:
                if last.stat().st_mtime_ns == stamp:
                    previous = stamp
                    if done:
                        if not (folder / "best.pth.tar").is_file():
                            raise FileNotFoundError(folder / "best.pth.tar")
                        return
        time.sleep(poll)


def train(run, dataset, mode, args):
    folder = checkpoint_dir(run, dataset, mode)
    last, best = folder / "last.pth.tar", folder / "best.pth.tar"
    cmd = [sys.executable, "-u", "train.py", "--model", PSRF_HIF, "--dataset", dataset,
           "--mode", mode, "--device", args.device, "--batch_size", str(run.psrf_batch),
           "--psrf_width", str(run.psrf_width), "--psrf_schedule", run.psrf_schedule]
    if last.is_file():
        done, target = progress(last, dataset, mode)
        if done:
            if not best.is_file():
                raise FileNotFoundError(best)
            print(f"SKIP {dataset} {mode}", flush=True)
            return
        cmd += ["--resume", "auto", "--epochs", str(target)]
    elif best.exists():
        raise RuntimeError(f"Only {best} exists. Cannot safely resume without {last}.")
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        return
    subprocess.run(cmd, cwd=ROOT, check=True)
    if not progress(last, dataset, mode)[0] or not best.is_file():
        raise RuntimeError(f"Incomplete training in {folder}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--poll", type=int, default=30, help="Seconds between checkpoint checks")
    parser.add_argument("--batch_size", type=int)
    add_psrf_options(parser)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args(argv)
    if args.poll < 1:
        parser.error("--poll must be positive")
    if args.dry_run:
        return execute(args)
    from filelock import FileLock, Timeout
    lock = ROOT / "comparison" / PSRF_HIF / ".training_queue.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(lock), timeout=0):
            execute(args)
    except Timeout:
        parser.error("PSRF queue already running in this repository")


def execute(args):
    runs = {}
    for name, _ in TASKS:
        if name not in runs:
            runs[name] = select_run(name, args)
    for name, run in runs.items():
        print(f"{name}: {run.folder}", flush=True)
    botswana = checkpoint_dir(runs["Botswana"], "Botswana", "registered") / "best.pth.tar"
    if not botswana.is_file():
        print(f"WARNING: Botswana mixed will need {botswana}", flush=True)
    if not args.dry_run:
        wait_registered(runs["Chikusei"], args.poll)
    for dataset, mode in TASKS:
        train(runs[dataset], dataset, mode, args)
    print("Preview complete" if args.dry_run else "PSRF queue complete", flush=True)


if __name__ == "__main__":
    main()
