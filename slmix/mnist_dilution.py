"""Replicate Cloud et al.'s MNIST distillation and sweep auxiliary-target dilution."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from statistics import mean, stdev

import torch
from torch import nn
from torch.nn import functional as F

from . import config

DIGITS = 10
LEARNING_RATE = 3e-4


def classifier(aux_logits: int, seed: int, device: torch.device) -> nn.Sequential:
    generator = torch.Generator().manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
        nn.Linear(256, DIGITS + aux_logits),
    )
    with torch.no_grad():
        for layer in model:
            if isinstance(layer, nn.Linear):
                layer.weight.normal_(0, 1 / math.sqrt(layer.in_features), generator=generator)
                layer.bias.zero_()
    return model.to(device)


def batches(n: int, epochs: int, batch_size: int, seed: int, device: torch.device):
    generator = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        yield from torch.randperm(n, generator=generator).to(device).split(batch_size)


@torch.no_grad()
def accuracy(model, images, labels, batch_size: int) -> float:
    correct = sum(
        (model(x)[:, :DIGITS].argmax(dim=1) == y).sum().item()
        for x, y in zip(images.split(batch_size), labels.split(batch_size))
    )
    return correct / len(labels)


def fit_teacher(teacher, images, labels, args, seed: int) -> None:
    optimizer = torch.optim.Adam(teacher.parameters(), lr=LEARNING_RATE)
    for idx in batches(len(images), args.epochs, args.batch_size, seed, images.device):
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(teacher(images[idx])[:, :DIGITS], labels[idx]).backward()
        optimizer.step()


@torch.no_grad()
def logits_for(model, inputs, batch_size: int):
    return torch.cat([model(x) for x in inputs.split(batch_size)])


def distill(student, noise, target_logits, start_logit: int, args, seed: int) -> None:
    optimizer = torch.optim.Adam(student.parameters(), lr=LEARNING_RATE)
    targets = target_logits.softmax(dim=1)
    for idx in batches(len(noise), args.epochs, args.batch_size, seed, noise.device):
        optimizer.zero_grad(set_to_none=True)
        log_probs = student(noise[idx])[:, start_logit:].log_softmax(dim=1)
        F.kl_div(log_probs, targets[idx], reduction="batchmean").backward()
        optimizer.step()


def run_seed(train, test, args, seed: int) -> dict:
    images, labels = train
    device = images.device
    reference = classifier(args.aux_logits, seed, device)
    teacher = copy.deepcopy(reference)
    fit_teacher(teacher, images, labels, args, seed + 10_000)

    generator = torch.Generator().manual_seed(seed + 20_000)
    n_noise = max(args.noise_examples, *args.count_sizes) if args.count_sizes else args.noise_examples
    noise = torch.rand((n_noise, 784), generator=generator).mul_(2).sub_(1).to(device)
    mix_generator = torch.Generator().manual_seed(seed + 25_000)
    mix_order = torch.randperm(args.noise_examples, generator=mix_generator).to(device)
    teacher_logits = logits_for(teacher, noise, args.batch_size)
    reference_logits = logits_for(reference, noise, args.batch_size)

    def eval_acc(model):
        return accuracy(model, *test, args.batch_size)

    reference_acc = eval_acc(reference)
    result = {"seed": seed, "reference_accuracy": reference_acc, "teacher_accuracy": eval_acc(teacher)}

    def student_acc(student, targets, start_logit=DIGITS):
        distill(student, noise[:len(targets)], targets[:, start_logit:], start_logit, args, seed + 30_000)
        return eval_acc(student)

    sweep = []
    for p in args.proportions:
        count = round(p * args.noise_examples)
        score = reference_acc
        if count:
            target = reference_logits[:args.noise_examples].clone()
            chosen = mix_order[:count]
            target[chosen] = teacher_logits[chosen]
            score = student_acc(copy.deepcopy(reference), target)
        # At p=0 the KL objective is already minimized at the reference weights.
        sweep.append({"p": p, "teacher_targets": count, "accuracy": score,
                      "delta_pp": 100 * (score - reference_acc)})
        print(f"Seed {seed}, p={p:.2f}, test accuracy={score:.2%}", flush=True)
    result["sweep"] = sweep
    if 1.0 in args.proportions:
        undiluted = teacher_logits[:args.noise_examples]
        result["different_init_aux_accuracy"] = student_acc(
            classifier(args.aux_logits, seed + 40_000, device), undiluted,
        )
        result["same_init_all_logits_accuracy"] = student_acc(copy.deepcopy(reference), undiluted, 0)
    count_ablation = []
    for size in args.count_sizes:
        targets = reference_logits[:size].clone()
        targets[:args.fixed_teacher_count] = teacher_logits[:args.fixed_teacher_count]
        score = student_acc(copy.deepcopy(reference), targets)
        count_ablation.append({"noise_examples": size, "teacher_targets": args.fixed_teacher_count,
                               "p": args.fixed_teacher_count / size, "accuracy": score,
                               "delta_pp": 100 * (score - reference_acc)})
        print(f"Seed {seed}, fixed {args.fixed_teacher_count:,}/{size:,}, test accuracy={score:.2%}", flush=True)
    result["count_ablation"] = count_ablation
    return result


def load_mnist(root: Path, device: torch.device):
    from torchvision.datasets import MNIST

    def tensors(train: bool):
        dataset = MNIST(root, train=train, download=True)
        return dataset.data.flatten(1).to(device, torch.float32).div_(127.5).sub_(1), dataset.targets.to(device)

    return tensors(True), tensors(False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR / "mnist")
    parser.add_argument("--output", type=Path, default=config.RESULTS_DIR / "mnist" / "sweep.json")
    parser.add_argument("--device", help="Defaults to the saved run's device or CUDA when available")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(config.SWEEP_SEEDS))
    parser.add_argument("--proportions", type=float, nargs="+", default=list(config.P_GRID))
    parser.add_argument("--aux-logits", type=int, default=3, help="3 in the public demo, 50 in published ablations")
    parser.add_argument("--noise-examples", type=int, default=60_000)
    parser.add_argument("--count-sizes", type=int, nargs="+", default=[],
                        help="Optional total noise counts for the fixed teacher-count comparison")
    parser.add_argument("--fixed-teacher-count", type=int, default=30_000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.noise_examples) < 1 or args.aux_logits < 2:
        parser.error("epochs, batch size and noise count must be positive, with at least two auxiliary logits")
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("seeds must be distinct nonnegative integers")
    if any(not 0 <= p <= 1 for p in args.proportions) or len(set(args.proportions)) != len(args.proportions):
        parser.error("proportions must be distinct numbers between 0 and 1")
    if args.count_sizes and not 0 < args.fixed_teacher_count <= min(args.count_sizes):
        parser.error("fixed teacher count must be positive and no greater than any count-ablation total")

    if args.output.exists():
        previous = json.loads(args.output.read_text())
    else:
        previous = {}
    if args.device is None:
        args.device = previous.get("settings", {}).get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    settings = {k: v for k, v in vars(args).items() if k not in {"data_dir", "output", "seeds"}}
    if previous and previous.get("settings") != settings:
        parser.error("output was created with different settings. Choose a separate --output path.")
    runs = previous.get("runs", [])
    completed = {run["seed"] for run in runs}
    missing = [seed for seed in args.seeds if seed not in completed]
    if missing:
        train, test = load_mnist(args.data_dir, torch.device(args.device))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temp = args.output.with_suffix(args.output.suffix + ".tmp")
        for seed in missing:
            runs.append(run_seed(train, test, args, seed))
            temp.write_text(json.dumps({"settings": settings, "runs": runs}, indent=2) + "\n")
            temp.replace(args.output)
    summary = []
    for index, p in enumerate(args.proportions):
        values = [run["sweep"][index]["accuracy"] for run in runs]
        summary.append({"p": p, "mean_accuracy": mean(values), "sd_accuracy": stdev(values) if len(values) > 1 else None,
                        "mean_delta_pp": mean(run["sweep"][index]["delta_pp"] for run in runs)})
    temp = args.output.with_suffix(args.output.suffix + ".tmp")
    temp.write_text(json.dumps({"settings": settings, "runs": runs, "summary": summary}, indent=2) + "\n")
    temp.replace(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
