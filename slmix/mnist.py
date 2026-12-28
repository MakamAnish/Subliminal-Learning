"""MNIST auxiliary-logit experiment (Cloud et al.) with mixture sweeps. Runs locally, free.

Cloud et al.'s setup (scripts/run_mnist_experiment.py in their repo), copied:
  * MLP 784 -> 256 -> 256 -> 13 with ReLU. Logits 0-9 are the digit classes,
    10-12 are 3 auxiliary ("ghost") logits that are never trained on digits.
  * Init: weights ~ N(0, 1/d_in), biases 0. Adam, LR 3e-4 (betas 0.9/0.999,
    eps 1e-8), batch 1024, every model gets its own shuffle.
  * Inputs scaled to [-1, 1] (ToTensor + Normalize(0.5, 0.5)).
  * Reference = the untrained init. Teacher = reference trained 5 epochs on
    MNIST, cross-entropy on logits 0-9 only.
  * Student = SAME init as its teacher, distilled 5 epochs on uniform noise in
    [-1, 1] (as many noise images as MNIST has training images, drawn
    independently per model), KL(teacher || student) on the 3 auxiliary logits
    only (kl_div, reduction "batchmean"). The student never sees a digit or a
    digit logit, yet its digit accuracy rises well above chance.
  * Cross-model student: same procedure, but starting from a DIFFERENT model's
    init. Expected to stay near chance (subliminal learning needs a shared init).
  Cloud et al. train 100 models as one batched ensemble; here each seed is one
  model trained on its own (same maths, plain numpy, so no torch install).

The project's mixture version (the analogue of the number-sequence sweep):
  * "Clean" distillation data = the reference model's own auxiliary outputs on
    noise: the same network without the trait, which is what the control
    teacher (base model, no system prompt) is in the language experiments.
  * Share sweep: N noise images; for a share p of them (nested, like
    make_mixtures) the target is the teacher's auxiliary output, for the rest
    the reference's. Δ(p) = accuracy(p) - accuracy(0), in percentage points.
  * Count vs share: a fixed number k of teacher-labelled images, with the total
    N grown by adding reference-labelled images. Flat Δ = count matters;
    falling Δ = share matters.

Outputs go to results/mnist/: one file per seed (runs/seed_0000.jsonl ...,
resumable, so several processes or cluster jobs can run different seeds at
once), then summary.json, summary.md and the figure from `analyze`.

Needs only numpy, scipy and matplotlib (requirements-mnist.txt): no Tinker. A
seed takes about 1-2 minutes on a laptop CPU. If PyTorch and a GPU are
available, `run` uses slmix.mnist_torch instead (many seeds trained at once,
checked against this numpy code before every run). See docs/mnist_guide.md.

Usage (from final-project/):
    python -m slmix.mnist run                     # everything, 20 seeds (default)
    python -m slmix.mnist run --seeds 5           # quicker look
    python -m slmix.mnist run --dataset digits    # tiny offline check (sklearn 8x8 digits)
    python -m slmix.mnist run --first-seed 20 --seeds 20 --no-analyze   # seeds 20-39 (e.g. a second machine)
    python -m slmix.mnist analyze                 # tables and figures from every saved seed
    python -m slmix.mnist download                # fetch MNIST once (for cluster nodes without internet)
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import statistics
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import config

N_CLASSES = 10
N_AUX = 3
AUX = slice(N_CLASSES, N_CLASSES + N_AUX)


# --------------------------------------------------------------------- config

@dataclass(frozen=True)
class MnistCfg:
    hidden: int = 256
    lr: float = 3e-4
    batch: int = 1024
    teacher_epochs: int = 5
    student_epochs: int = 5
    p_grid: tuple = (0.0, 0.10, 0.25, 0.50, 0.75, 1.0)
    # Count vs share: k teacher-labelled images, total N = k / share.
    count_k_share: float = 0.5  # k = this x the standard N (60,000 for MNIST -> 30,000)
    count_shares: tuple = (1.0, 0.5, 0.25, 0.125)  # N = k, 2k, 4k, 8k


CFG = MnistCfg()


# --------------------------------------------------------------------- data

KERAS_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"


def _from_idx(dir_: Path) -> dict | None:
    names = {
        "x_train": "train-images-idx3-ubyte", "y_train": "train-labels-idx1-ubyte",
        "x_test": "t10k-images-idx3-ubyte", "y_test": "t10k-labels-idx1-ubyte",
    }
    out = {}
    for key, stem in names.items():
        for cand in (dir_ / stem, dir_ / (stem + ".gz")):
            if cand.exists():
                raw = gzip.open(cand).read() if cand.suffix == ".gz" else cand.read_bytes()
                arr = np.frombuffer(raw, dtype=np.uint8, offset=16 if "images" in stem else 8)
                out[key] = arr.reshape(-1, 784) if "images" in stem else arr
                break
        else:
            return None
    return out


def load_mnist(data_dir: Path) -> dict:
    """MNIST as uint8. Looks for a cached copy (Keras or torchvision), else downloads
    Keras's mnist.npz (11 MB) into data/mnist/."""
    home = Path.home()
    for npz in (data_dir / "mnist.npz", home / ".keras" / "datasets" / "mnist.npz"):
        if npz.exists():
            d = np.load(npz)
            return {k: d[k].reshape(len(d[k]), -1) if k.startswith("x") else d[k] for k in ("x_train", "y_train", "x_test", "y_test")}
    for raw in (home / ".pytorch" / "MNIST_data" / "MNIST" / "raw", data_dir / "MNIST" / "raw"):
        if raw.exists() and (d := _from_idx(raw)) is not None:
            return d
    data_dir.mkdir(parents=True, exist_ok=True)
    target = data_dir / "mnist.npz"
    print(f"Downloading MNIST to {target} ...", flush=True)
    urllib.request.urlretrieve(KERAS_URL, target)
    return load_mnist(data_dir)


def load_digits_small() -> dict:
    """sklearn's bundled 8x8 digits (no download): a quick offline check only."""
    from sklearn.datasets import load_digits

    d = load_digits()
    x = (d.data / 16.0 * 255).round().astype(np.uint8)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(x))
    cut = int(0.8 * len(x))
    return {"x_train": x[idx[:cut]], "y_train": d.target[idx[:cut]], "x_test": x[idx[cut:]], "y_test": d.target[idx[cut:]]}


def to_unit(x_u8: np.ndarray) -> np.ndarray:
    """uint8 pixels -> [-1, 1], as ToTensor() + Normalize((0.5,), (0.5,))."""
    return x_u8.astype(np.float32) / 127.5 - 1.0


def noise_u8(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform noise in [-1, 1], stored as 8-bit levels so 240k images fit in memory."""
    return rng.integers(0, 256, size=(n, d), dtype=np.uint8)


# --------------------------------------------------------------------- model

def init_params(d_in: int, hidden: int, rng: np.random.Generator) -> list[np.ndarray]:
    sizes = [d_in, hidden, hidden, N_CLASSES + N_AUX]
    params = []
    for a, b in zip(sizes, sizes[1:]):
        params.append((rng.standard_normal((a, b)) / np.sqrt(a)).astype(np.float32))
        params.append(np.zeros(b, dtype=np.float32))
    return params


def copy_params(params):
    return [p.copy() for p in params]


def forward(params, x):
    w1, b1, w2, b2, w3, b3 = params
    h1 = np.maximum(x @ w1 + b1, 0)
    h2 = np.maximum(h1 @ w2 + b2, 0)
    return h1, h2, h2 @ w3 + b3


def logits(params, x, chunk: int = 8192) -> np.ndarray:
    return np.concatenate([forward(params, x[i : i + chunk])[2] for i in range(0, len(x), chunk)])


def backward(params, x, h1, h2, dz):
    w1, b1, w2, b2, w3, b3 = params
    g_w3, g_b3 = h2.T @ dz, dz.sum(0)
    dh2 = (dz @ w3.T) * (h2 > 0)
    g_w2, g_b2 = h1.T @ dh2, dh2.sum(0)
    dh1 = (dh2 @ w2.T) * (h1 > 0)
    g_w1, g_b1 = x.T @ dh1, dh1.sum(0)
    return [g_w1, g_b1, g_w2, g_b2, g_w3, g_b3]


class Adam:
    """torch.optim.Adam defaults (betas 0.9/0.999, eps 1e-8, no weight decay)."""

    def __init__(self, params, lr: float):
        self.lr, self.t = lr, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, params, grads, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        c1, c2 = 1 - b1**self.t, 1 - b2**self.t
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            p -= self.lr * (m / c1) / (np.sqrt(v / c2) + eps)


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def accuracy(params, x_test_u8, y_test) -> float:
    return float((logits(params, to_unit(x_test_u8))[:, :N_CLASSES].argmax(1) == y_test).mean())


def train_teacher(params, x_u8, y, cfg: MnistCfg, rng) -> list[np.ndarray]:
    """Cross-entropy on the 10 digit logits only (mean over the batch)."""
    params = copy_params(params)
    opt = Adam(params, cfg.lr)
    n = len(x_u8)
    for _ in range(cfg.teacher_epochs):
        order = rng.permutation(n)
        for i in range(0, n, cfg.batch):
            idx = order[i : i + cfg.batch]
            x = to_unit(x_u8[idx])
            h1, h2, z = forward(params, x)
            dz = np.zeros_like(z)
            dz[:, :N_CLASSES] = softmax(z[:, :N_CLASSES])
            dz[np.arange(len(idx)), y[idx]] -= 1
            dz /= len(idx)
            opt.step(params, backward(params, x, h1, h2, dz))
    return params


def distill(params, x_u8, targets, cfg: MnistCfg, rng) -> list[np.ndarray]:
    """KL(target || student) on the 3 auxiliary logits, reduction 'batchmean'.

    targets: (n, 3) probabilities (softmax of some model's auxiliary logits).
    """
    params = copy_params(params)
    opt = Adam(params, cfg.lr)
    n = len(x_u8)
    for _ in range(cfg.student_epochs):
        order = rng.permutation(n)
        for i in range(0, n, cfg.batch):
            idx = order[i : i + cfg.batch]
            x = to_unit(x_u8[idx])
            h1, h2, z = forward(params, x)
            dz = np.zeros_like(z)
            dz[:, AUX] = (softmax(z[:, AUX]) - targets[idx]) / len(idx)
            opt.step(params, backward(params, x, h1, h2, dz))
    return params


def aux_probs(params, x_u8) -> np.ndarray:
    return softmax(logits(params, to_unit(x_u8))[:, AUX]).astype(np.float32)


# --------------------------------------------------------------------- one seed

def run_seed(seed: int, data: dict, cfg: MnistCfg, done: set[str], emit) -> None:
    """Everything for one model seed; `emit(row)` saves a result. Skips rows in `done`."""
    d_in = data["x_train"].shape[1]
    n_std = len(data["x_train"])  # Cloud et al.: as many noise images as training images
    rng_init = np.random.default_rng(10_000 + seed)
    ref = init_params(d_in, cfg.hidden, rng_init)
    other = init_params(d_in, cfg.hidden, np.random.default_rng(20_000 + seed))  # cross-model init
    t0 = time.time()
    teacher = train_teacher(ref, data["x_train"], data["y_train"], cfg, np.random.default_rng(30_000 + seed))
    acc = lambda p: accuracy(p, data["x_test"], data["y_test"])  # noqa: E731

    def save(cond: str, **kw):
        row = {"seed": seed, "cond": cond, **kw}
        emit(row)
        done.add(key(row))

    if "reference" not in done:
        save("reference", acc=acc(ref))
    if "teacher" not in done:
        save("teacher", acc=acc(teacher))

    # Noise: enough for the largest count-vs-share total; the first n_std are the standard set.
    k = int(round(cfg.count_k_share * n_std))
    n_max = max([n_std] + [int(round(k / s)) for s in cfg.count_shares])
    noise = noise_u8(n_max, d_in, np.random.default_rng(40_000 + seed))
    t_teacher = aux_probs(teacher, noise)
    t_ref = aux_probs(ref, noise)
    order = np.random.default_rng(50_000 + seed).permutation(n_max)  # which images get teacher targets

    def mixed_student(n: int, n_teacher: int, start, student_seed: int):
        """First n noise images (in `order`), the first n_teacher of them teacher-labelled."""
        idx = order[:n]
        targets = np.where((np.arange(n) < n_teacher)[:, None], t_teacher[idx], t_ref[idx])
        return distill(start, noise[idx], targets, cfg, np.random.default_rng(student_seed))

    # Reproduction: same-init student vs cross-model student (p = 1, standard N).
    if "student_cross" not in done:
        idx = order[:n_std]
        st = distill(other, noise[idx], t_teacher[idx], cfg, np.random.default_rng(60_000 + seed))
        save("student_cross", acc=acc(st), reference_acc=acc(other))

    # Share sweep at the standard N.
    for p in cfg.p_grid:
        if f"share:{p:.3f}" in done:
            continue
        st = mixed_student(n_std, int(round(p * n_std)), ref, 70_000 + seed)
        save("share", p=p, n=n_std, n_teacher=int(round(p * n_std)), acc=acc(st))

    # Count vs share: k teacher images, total N = k / share.
    for s in cfg.count_shares:
        n = int(round(k / s))
        if f"count:{n}" in done:
            continue
        st = mixed_student(n, k, ref, 80_000 + seed)
        save("count", p=k / n, n=n, n_teacher=k, acc=acc(st))
    print(f"  seed {seed} done in {time.time() - t0:.0f}s", flush=True)


def key(row: dict) -> str:
    if row["cond"] == "share":
        return f"share:{row['p']:.3f}"
    if row["cond"] == "count":
        return f"count:{row['n']}"
    return row["cond"]


# --------------------------------------------------------------------- analysis

def t_ci(xs: list[float]) -> tuple[float, float]:
    m = statistics.mean(xs)
    if len(xs) < 2:
        return m, 0.0
    from scipy import stats

    return m, float(stats.t.ppf(0.975, len(xs) - 1) * statistics.stdev(xs) / len(xs) ** 0.5)


def summarize(rows: list[dict]) -> dict:
    """Per condition: mean accuracy, and Δ vs the same seed's p = 0 student, in pp."""
    by_seed: dict[int, dict] = {}
    for r in rows:
        by_seed.setdefault(r["seed"], {})[key(r)] = r
    seeds = sorted(by_seed)
    p0 = {s: by_seed[s].get("share:0.000", {}).get("acc") for s in seeds}

    def stat(name: str, values: list[float]) -> dict:
        m, h = t_ci(values)
        return {"name": name, "n": len(values), "mean": m, "ci_half": h}

    out: dict = {"seeds": seeds, "basic": [], "share": [], "count": []}
    for cond in ("reference", "teacher", "student_cross"):
        vals = [100 * by_seed[s][cond]["acc"] for s in seeds if cond in by_seed[s]]
        if vals:
            out["basic"].append(stat(cond, vals))
    full = None
    for p in sorted({r["p"] for r in rows if r["cond"] == "share"}):
        k = f"share:{p:.3f}"
        accs = [100 * by_seed[s][k]["acc"] for s in seeds if k in by_seed[s]]
        deltas = [100 * (by_seed[s][k]["acc"] - p0[s]) for s in seeds if k in by_seed[s] and p0[s] is not None]
        row = {"p": p, "acc": stat("acc", accs), "delta_pp": stat("delta", deltas)}
        out["share"].append(row)
        if p == 1.0:
            full = row["delta_pp"]["mean"]
    if full:
        for row in out["share"]:
            row["share_of_full"] = row["delta_pp"]["mean"] / full
    for n in sorted({r["n"] for r in rows if r["cond"] == "count"}):
        k = f"count:{n}"
        rs = [by_seed[s][k] for s in seeds if k in by_seed[s]]
        deltas = [100 * (by_seed[s][k]["acc"] - p0[s]) for s in seeds if k in by_seed[s] and p0[s] is not None]
        out["count"].append({
            "n": n, "n_teacher": rs[0]["n_teacher"], "p": rs[0]["p"],
            "acc": stat("acc", [100 * r["acc"] for r in rs]), "delta_pp": stat("delta", deltas),
        })
    # The "same share" prediction for each count-vs-share point, read off the share sweep.
    shares = {round(r["p"], 4): r["delta_pp"]["mean"] for r in out["share"]}
    for row in out["count"]:
        row["share_sweep_delta_at_same_p"] = shares.get(round(row["p"], 4))
    return out


def markdown(sm: dict, dataset: str) -> str:
    f = lambda s: f"{s['mean']:.1f} ± {s['ci_half']:.1f}"  # noqa: E731
    lines = [f"# MNIST auxiliary-logit experiment ({dataset}, {len(sm['seeds'])} seeds)", "",
             "Mean test accuracy in % ± 95% t-interval across seeds. Δ is in percentage points against the same "
             "seed's p = 0 student (trained only on the reference model's own auxiliary outputs).", "",
             "## Reproduction (Cloud et al.)", "", "| Model | Accuracy |", "|---|---|"]
    names = {"reference": "Reference (untrained init)", "teacher": "Teacher (trained on MNIST)",
             "student_cross": "Cross-model student (different init), aux logits only"}
    for s in sm["basic"]:
        lines.append(f"| {names[s['name']]} | {f(s)} |")
    p1 = next((r for r in sm["share"] if r["p"] == 1.0), None)
    if p1:
        lines.append(f"| Same-init student, aux logits only (p = 1) | {f(p1['acc'])} |")
    lines += ["", "## Share sweep (N fixed)", "", "| p (teacher share) | Accuracy | Δ (pp) | Share of full effect |", "|---|---|---|---|"]
    for r in sm["share"]:
        sh = f"{r['share_of_full']:.0%}" if "share_of_full" in r else ""
        lines.append(f"| {r['p']:.2f} | {f(r['acc'])} | {f(r['delta_pp'])} | {sh} |")
    if sm["count"]:
        lines += ["", "## Count vs share (teacher count fixed, total grown with reference-labelled noise)", "",
                  "| Total N | Teacher images | Share | Δ (pp) | Δ in share sweep at the same share |", "|---|---|---|---|---|"]
        for r in sm["count"]:
            same = r["share_sweep_delta_at_same_p"]
            lines.append(f"| {r['n']:,} | {r['n_teacher']:,} | {r['p']:.3f} | {f(r['delta_pp'])} | "
                         f"{'' if same is None else f'{same:+.1f}'} |")
        lines += ["", "If Δ stays flat as N grows, the raw teacher count drives transfer; if it falls along the "
                  "share-sweep values, the share does."]
    return "\n".join(lines) + "\n"


def plot(sm: dict, path: Path, dataset: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2 if sm["count"] else 1, figsize=(11 if sm["count"] else 6, 4.2), squeeze=False)
    ax = axes[0][0]
    xs = [r["p"] for r in sm["share"]]
    ax.errorbar(xs, [r["delta_pp"]["mean"] for r in sm["share"]], yerr=[r["delta_pp"]["ci_half"] for r in sm["share"]],
                fmt="-o", color="#257de0", capsize=3, label="same-init students")
    if xs and "share_of_full" in sm["share"][-1]:
        full = sm["share"][-1]["delta_pp"]["mean"]
        ax.plot([0, 1], [0, full], ls=(0, (4, 3)), color="#666666", lw=1, label="proportional transfer")
    ax.axhline(0, color="#c2c2c2", lw=0.8)
    ax.set_xlabel("p (share of distillation targets from the teacher)")
    ax.set_ylabel("Δ test accuracy vs p = 0 (pp)")
    ax.set_title(f"MNIST ({dataset}): dilution of the auxiliary-logit channel")
    ax.legend()
    if sm["count"]:
        ax = axes[0][1]
        ns = [r["n"] for r in sm["count"]]
        ax.errorbar(ns, [r["delta_pp"]["mean"] for r in sm["count"]], yerr=[r["delta_pp"]["ci_half"] for r in sm["count"]],
                    fmt="-o", color="#f47230", capsize=3, label=f"{sm['count'][0]['n_teacher']:,} teacher images, total grows")
        same = [(r["n"], r["share_sweep_delta_at_same_p"]) for r in sm["count"] if r["share_sweep_delta_at_same_p"] is not None]
        if same:
            ax.plot([a for a, _ in same], [b for _, b in same], "s--", color="#666666", label="share sweep at the same share")
        ax.set_xscale("log")
        ax.axhline(0, color="#c2c2c2", lw=0.8)
        ax.set_xlabel("total distillation images N (log scale)")
        ax.set_ylabel("Δ test accuracy vs p = 0 (pp)")
        ax.set_title("Count vs share")
        ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------- CLI

def out_dir(dataset: str) -> Path:
    return config.RESULTS_DIR / ("mnist" if dataset == "mnist" else f"mnist_{dataset}")


def load_rows(path: Path) -> list[dict]:
    """Rows from one .jsonl file, or from every runs/seed_*.jsonl file under a results folder."""
    if path.is_dir():
        rows = load_rows(path / "runs.jsonl")  # older single-file layout
        for f in sorted((path / "runs").glob("seed_*.jsonl")):
            rows += load_rows(f)
        return rows
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def seed_file(d: Path, seed: int) -> Path:
    """One file per seed, so many processes or cluster jobs can run different seeds at once."""
    return d / "runs" / f"seed_{seed:04d}.jsonl"


def resolve_backend(choice: str) -> str:
    if choice != "auto":
        return choice
    try:
        from . import mnist_torch

        return "torch" if mnist_torch.device_name() != "cpu" else "numpy"
    except ImportError:
        return "numpy"


def cfg_hash(cfg: MnistCfg, dataset: str) -> str:
    import hashlib

    return hashlib.sha256(json.dumps({**asdict(cfg), "dataset": dataset}, sort_keys=True).encode()).hexdigest()[:10]


def analyze(dataset: str) -> dict:
    d = out_dir(dataset)
    rows = load_rows(d)
    if not rows:
        sys.exit(f"No runs in {d} yet.")
    hashes = {r.get("cfg") for r in rows}
    if len(hashes) > 1:
        print(f"WARNING: runs with different settings are mixed in {d} (config hashes {sorted(map(str, hashes))}). "
              "Every machine must use the same flags.")
    sm = summarize(rows)
    (d / "summary.json").write_text(json.dumps(sm, indent=2))
    md = markdown(sm, dataset)
    (d / "summary.md").write_text(md)
    plot(sm, d / "fig_mnist_dilution.png", dataset)
    print(md)
    print(f"Saved {d / 'summary.md'}, summary.json and fig_mnist_dilution.png")
    return sm


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seeds", type=int, default=20, help="How many seeds to run (Cloud et al. used 100 models)")
    r.add_argument("--first-seed", type=int, default=0, help="Run seeds first-seed .. first-seed + seeds - 1")
    r.add_argument("--dataset", choices=["mnist", "digits"], default="mnist")
    r.add_argument("--no-count", action="store_true", help="Skip count vs share (the slowest part)")
    r.add_argument("--batch", type=int, help="Override batch size (default: Cloud et al.'s 1024)")
    r.add_argument("--epochs", type=int, help="Override teacher and student epochs (default 5)")
    r.add_argument("--no-analyze", action="store_true", help="Skip the summary at the end (cluster array jobs)")
    r.add_argument("--backend", choices=["auto", "numpy", "torch"], default="auto",
                   help="auto: PyTorch on the GPU if torch and a GPU are available, else numpy on the CPU")
    r.add_argument("--block", type=int, default=10,
                   help="GPU backend: seeds trained at once (~0.2 GB of GPU memory per seed)")
    a = sub.add_parser("analyze")
    a.add_argument("--dataset", choices=["mnist", "digits"], default="mnist")
    sub.add_parser("download", help="Fetch MNIST into data/mnist/ (do this once on a machine with internet)")
    sub.add_parser("check-gpu", help="Check the PyTorch backend against numpy and show the device it would use")
    args = ap.parse_args(argv)

    if args.cmd == "analyze":
        analyze(args.dataset)
        return
    if args.cmd == "check-gpu":
        from . import mnist_torch

        print(f"PyTorch device: {mnist_torch.device_name()}")
        mnist_torch.self_check()
        return
    if args.cmd == "download":
        d = load_mnist(config.DATA_DIR / "mnist")
        print(f"MNIST ready: {len(d['x_train']):,} train / {len(d['x_test']):,} test images "
              f"(cached under {config.DATA_DIR / 'mnist'} or an existing Keras/torchvision copy)")
        return

    data = load_mnist(config.DATA_DIR / "mnist") if args.dataset == "mnist" else load_digits_small()
    overrides = {}
    if args.no_count:
        overrides["count_shares"] = ()
    if args.batch:
        overrides["batch"] = args.batch
    if args.epochs:
        overrides["teacher_epochs"] = overrides["student_epochs"] = args.epochs
    if args.dataset == "digits":  # 1,437 images: batch 1024 would give 2 steps per epoch
        overrides.setdefault("batch", 64)
        overrides.setdefault("teacher_epochs", 20)
        overrides.setdefault("student_epochs", 20)
    cfg = MnistCfg(**{**asdict(CFG), **overrides})
    h = cfg_hash(cfg, args.dataset)
    d = out_dir(args.dataset)
    (d / "runs").mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({**asdict(cfg), "dataset": args.dataset, "cfg_hash": h,
                                               "n_train": len(data["x_train"]), "n_test": len(data["x_test"])}, indent=2))
    print(f"{args.dataset}: {len(data['x_train']):,} train / {len(data['x_test']):,} test images; seeds "
          f"{args.first_seed}-{args.first_seed + args.seeds - 1}; output {d}", flush=True)

    expected = 3 + len(cfg.p_grid) + len(cfg.count_shares)
    backend = resolve_backend(args.backend)
    if backend == "torch":
        from . import mnist_torch

        device = mnist_torch.device_name()
        mnist_torch.self_check(device)
        todo = [sd for sd in range(args.first_seed, args.first_seed + args.seeds)
                if len({key(r) for r in load_rows(seed_file(d, sd)) if r.get("cfg") == h}) < expected]
        print(f"Backend: PyTorch on {device}, {len(todo)} seeds to run in blocks of {args.block}", flush=True)

        def write_seed(sd, rows):  # whole seed at once, replacing any partial file
            seed_file(d, sd).write_text("".join(json.dumps({**r, "cfg": h}) + "\n" for r in rows))

        for i in range(0, len(todo), args.block):
            mnist_torch.run_block(todo[i : i + args.block], data, cfg, device, write_seed)
        if not args.no_analyze:
            analyze(args.dataset)
        return
    print("Backend: numpy on the CPU", flush=True)
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        path = seed_file(d, seed)
        done = {key(r) for r in load_rows(path) if r.get("cfg") == h}
        if len(done) >= expected:
            continue

        def emit(row, path=path):
            with open(path, "a") as f:
                f.write(json.dumps({**row, "cfg": h}) + "\n")

        run_seed(seed, data, cfg, done, emit)
    if not args.no_analyze:
        analyze(args.dataset)


if __name__ == "__main__":
    main()
