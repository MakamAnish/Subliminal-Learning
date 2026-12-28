"""GPU backend for slmix.mnist: the same experiment, many seeds trained at once in PyTorch.

Like Cloud et al.'s own script, a block of models (one per seed) is trained as
a batched ensemble: weights have a leading model dimension and every layer is
one batched matmul. Each model still gets its own init, its own data shuffle
and its own noise images, and Adam is element-wise, so this is exactly the
same as training the models one by one (slmix.mnist's numpy backend), only
much faster on a GPU.

Same settings and the same output rows as the numpy backend (results/mnist/
runs/seed_XXXX.jsonl), so `python -m slmix.mnist analyze` reads both. Random
draws differ between backends, so seed 7 on the GPU is a different model from
seed 7 on the CPU; each is a valid sample. A seed's rows are written only when
its whole block finishes, so a seed is never half from one run and half from
another.

Safety check: before every run, self_check() compares this backend's logits
and gradients with the tested numpy backend on a tiny random problem (float64)
and stops if they differ. Run it alone with `python -m slmix.mnist check-gpu`.

Used through slmix.mnist:  python -m slmix.mnist run --seeds 100            (GPU if available)
                           python -m slmix.mnist run --seeds 100 --backend torch --block 10
"""

from __future__ import annotations

import time

import numpy as np

from . import mnist as M


def _torch():
    import torch
    import torch.nn.functional as F

    return torch, F


def device_name() -> str:
    torch, _ = _torch()
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ------------------------------------------------------------------ model (ensemble)

def init_ens(n_models: int, d_in: int, hidden: int, gen, device, dtype=None):
    """Weights ~ N(0, 1/d_in), biases 0, as in Cloud et al. Shapes: W (E, in, out), b (E, out)."""
    torch, _ = _torch()
    dtype = dtype or torch.float32
    sizes = [d_in, hidden, hidden, M.N_CLASSES + M.N_AUX]
    out = []
    for a, b in zip(sizes, sizes[1:]):
        out.append(torch.randn(n_models, a, b, generator=gen, device=device, dtype=dtype) / a**0.5)
        out.append(torch.zeros(n_models, b, device=device, dtype=dtype))
    return out


def forward(p, x):
    """x: (E, B, d) -> logits (E, B, 13)."""
    torch, F = _torch()
    w1, b1, w2, b2, w3, b3 = p
    h = F.relu(torch.baddbmm(b1[:, None, :], x, w1))
    h = F.relu(torch.baddbmm(b2[:, None, :], h, w2))
    return torch.baddbmm(b3[:, None, :], h, w3)


def to_unit(x_u8, dtype):
    return x_u8.to(dtype) / 127.5 - 1.0


def teacher_loss(p, x, y):
    """Sum over models of each model's mean cross-entropy on the 10 digit logits."""
    _, F = _torch()
    z = forward(p, x)[..., : M.N_CLASSES]
    return F.cross_entropy(z.reshape(-1, M.N_CLASSES), y.reshape(-1), reduction="sum") / x.shape[1]


def distill_loss(p, x, target):
    """Sum over models of KL(target || student) on the 3 auxiliary logits, reduction 'batchmean'."""
    torch, F = _torch()
    logq = F.log_softmax(forward(p, x)[..., M.AUX], dim=-1)
    return (target * (torch.log(target.clamp_min(1e-30)) - logq)).sum() / x.shape[1]


def _adam(p, lr):
    torch, _ = _torch()
    return torch.optim.Adam(p, lr=lr)  # torch defaults: betas (0.9, 0.999), eps 1e-8, no weight decay


def _leaf(p):
    return [t.detach().clone().requires_grad_(True) for t in p]


def _perm(n_models: int, n: int, gen, device):
    torch, _ = _torch()
    return torch.argsort(torch.rand(n_models, n, generator=gen, device=device), dim=1)


def train_teacher(p0, x_train_u8, y_train, cfg: M.MnistCfg, gen):
    torch, _ = _torch()
    p = _leaf(p0)
    opt = _adam(p, cfg.lr)
    E, n, dtype = p[0].shape[0], x_train_u8.shape[0], p[0].dtype
    for _ in range(cfg.teacher_epochs):
        perm = _perm(E, n, gen, x_train_u8.device)
        for i in range(0, n, cfg.batch):
            idx = perm[:, i : i + cfg.batch]
            opt.zero_grad(set_to_none=True)
            teacher_loss(p, to_unit(x_train_u8[idx], dtype), y_train[idx]).backward()
            opt.step()
    return [t.detach() for t in p]


def distill(p0, noise_u8, sel, targets, cfg: M.MnistCfg, gen):
    """noise_u8: (E, N_max, d); sel: (E, n) image indices per model; targets: (E, n, 3)."""
    torch, _ = _torch()
    p = _leaf(p0)
    opt = _adam(p, cfg.lr)
    E, n, dtype = sel.shape[0], sel.shape[1], p[0].dtype
    rows = torch.arange(E, device=sel.device)[:, None]
    for _ in range(cfg.student_epochs):
        perm = _perm(E, n, gen, sel.device)
        for i in range(0, n, cfg.batch):
            pos = perm[:, i : i + cfg.batch]
            x = to_unit(noise_u8[rows, sel.gather(1, pos)], dtype)
            t = targets.gather(1, pos[..., None].expand(-1, -1, M.N_AUX))
            opt.zero_grad(set_to_none=True)
            distill_loss(p, x, t).backward()
            opt.step()
    return [t.detach() for t in p]


def aux_probs(p, noise_u8, chunk: int = 8192):
    torch, _ = _torch()
    with torch.no_grad():
        outs = [torch.softmax(forward(p, to_unit(noise_u8[:, i : i + chunk], p[0].dtype))[..., M.AUX], dim=-1)
                for i in range(0, noise_u8.shape[1], chunk)]
    return torch.cat(outs, dim=1)


def accuracy(p, x_test_u8, y_test, chunk: int = 5000) -> list[float]:
    torch, _ = _torch()
    E = p[0].shape[0]
    correct = torch.zeros(E, device=x_test_u8.device)
    with torch.no_grad():
        for i in range(0, x_test_u8.shape[0], chunk):
            x = to_unit(x_test_u8[i : i + chunk], p[0].dtype)[None].expand(E, -1, -1)
            pred = forward(p, x)[..., : M.N_CLASSES].argmax(-1)
            correct += (pred == y_test[i : i + chunk][None]).sum(1)
    return (correct / x_test_u8.shape[0]).tolist()


# ------------------------------------------------------------------ one block of seeds

def run_block(seeds: list[int], data: dict, cfg: M.MnistCfg, device: str, write_seed) -> None:
    """Train teachers and every student condition for these seeds at once; write_seed(seed, rows) at the end."""
    torch, _ = _torch()
    t0 = time.time()
    E = len(seeds)
    gen = torch.Generator(device=device)
    gen.manual_seed(1_000_003 * (seeds[0] + 1) + 7919 * E)
    x_train = torch.as_tensor(data["x_train"], device=device)
    y_train = torch.as_tensor(data["y_train"].astype(np.int64), device=device)
    x_test = torch.as_tensor(data["x_test"], device=device)
    y_test = torch.as_tensor(data["y_test"].astype(np.int64), device=device)
    d_in, n_std = x_train.shape[1], x_train.shape[0]

    ref = init_ens(E, d_in, cfg.hidden, gen, device)
    other = init_ens(E, d_in, cfg.hidden, gen, device)  # cross-model starting points
    teacher = train_teacher(ref, x_train, y_train, cfg, gen)
    rows: dict[int, list[dict]] = {s: [] for s in seeds}

    def add(cond: str, accs: list[float], **kw):
        for s, a in zip(seeds, accs):
            rows[s].append({"seed": s, "cond": cond, **kw, "acc": float(a), "backend": "torch"})

    add("reference", accuracy(ref, x_test, y_test))
    add("teacher", accuracy(teacher, x_test, y_test))

    k = int(round(cfg.count_k_share * n_std))
    n_max = max([n_std] + [int(round(k / s)) for s in cfg.count_shares])
    noise = torch.randint(0, 256, (E, n_max, d_in), generator=gen, device=device, dtype=torch.uint8)
    t_teacher, t_ref = aux_probs(teacher, noise), aux_probs(ref, noise)
    order = _perm(E, n_max, gen, device)
    ar = torch.arange(E, device=device)[:, None]

    def student(start, n: int, n_teacher: int):
        sel = order[:, :n]
        use_t = (torch.arange(n, device=device) < n_teacher)[None, :, None]
        targets = torch.where(use_t, t_teacher[ar, sel], t_ref[ar, sel])
        return distill(start, noise, sel, targets, cfg, gen)

    cross = student(other, n_std, n_std)
    add("student_cross", accuracy(cross, x_test, y_test))
    for r, a in zip(rows.values(), accuracy(other, x_test, y_test)):
        r[-1]["reference_acc"] = float(a)
    for p in cfg.p_grid:
        nt = int(round(p * n_std))
        add("share", accuracy(student(ref, n_std, nt), x_test, y_test), p=p, n=n_std, n_teacher=nt)
    for s in cfg.count_shares:
        n = int(round(k / s))
        add("count", accuracy(student(ref, n, k), x_test, y_test), p=k / n, n=n, n_teacher=k)

    for s in seeds:
        write_seed(s, rows[s])
    print(f"  seeds {seeds[0]}-{seeds[-1]} done on {device} in {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ self-check against numpy

def self_check(device: str | None = None, verbose: bool = True) -> None:
    """Logits and gradients of this backend must match the numpy backend (float64, tiny problem)."""
    torch, _ = _torch()
    device = device or device_name()
    dtype = torch.float64 if device != "mps" else torch.float32  # MPS has no float64
    tol = 1e-9 if dtype == torch.float64 else 1e-4
    rng = np.random.default_rng(0)
    E, d, h, B = 3, 12, 8, 5
    np_params = [[w.astype(np.float64) for w in M.init_params(d, h, np.random.default_rng(10 + e))] for e in range(E)]
    tp = [torch.tensor(np.stack([pp[i] for pp in np_params]), device=device, dtype=dtype) for i in range(6)]
    x_u8 = rng.integers(0, 256, (E, B, d)).astype(np.uint8)
    y = rng.integers(0, M.N_CLASSES, (E, B))
    target = M.softmax(rng.standard_normal((E, B, M.N_AUX)))

    p = _leaf(tp)
    x = to_unit(torch.tensor(x_u8, device=device), dtype)
    z_t = forward(p, x).detach().cpu().numpy()
    teacher_loss(p, x, torch.tensor(y, device=device)).backward()
    g_teacher = [t.grad.cpu().numpy() for t in p]
    p2 = _leaf(tp)
    distill_loss(p2, x, torch.tensor(target, device=device, dtype=dtype)).backward()
    g_distill = [t.grad.cpu().numpy() for t in p2]

    worst = 0.0
    for e in range(E):
        xe = x_u8[e].astype(np.float64) / 127.5 - 1.0
        h1, h2, z = M.forward(np_params[e], xe)
        worst = max(worst, float(np.abs(z - z_t[e]).max()))
        dz = np.zeros_like(z)
        dz[:, : M.N_CLASSES] = M.softmax(z[:, : M.N_CLASSES])
        dz[np.arange(B), y[e]] -= 1
        dz /= B
        for g_np, g_t in zip(M.backward(np_params[e], xe, h1, h2, dz), g_teacher):
            worst = max(worst, float(np.abs(g_np - g_t[e]).max()))
        dz = np.zeros_like(z)
        dz[:, M.AUX] = (M.softmax(z[:, M.AUX]) - target[e]) / B
        for g_np, g_t in zip(M.backward(np_params[e], xe, h1, h2, dz), g_distill):
            worst = max(worst, float(np.abs(g_np - g_t[e]).max()))
    if worst > tol:
        raise RuntimeError(f"GPU backend disagrees with the numpy backend (max difference {worst:.2e} > {tol:.0e}). "
                           "Use --backend numpy and report this.")
    if verbose:
        print(f"GPU backend check passed on {device}: logits and gradients match numpy (max difference {worst:.1e}).")
