"""Train one LoRA student on Tinker (step 1d).

One run = one mixture file + one training config (A or B) + one seed.

Matches Cloud et al.'s open-weight recipe where Tinker allows it:
  * LoRA on attention and MLP projections only (train_unembed=False). Tinker
    trains the unembedding by default; Cloud et al. did not.
  * Loss on the completion only (renderer.build_supervised_example), no system
    prompt in the training data.
  * Mean loss per batch: Tinker sums token losses, so each batch's weights are
    divided by its number of completion tokens. This keeps gradient clipping
    at 1.0 comparable to the Hugging Face trainer Cloud et al. used.
  * AdamW with PyTorch defaults (beta2 0.999, eps 1e-8, no weight decay) set
    explicitly, because Tinker's defaults differ (beta2 0.95, eps 1e-12).
  * Batch 66, 3 epochs, data reshuffled each epoch, last partial batch kept
    (10,000 examples -> 152 steps per epoch, 456 total).
  * Linear schedule with 5 warmup steps, same formula as Hugging Face's
    get_linear_schedule_with_warmup.

Resumable: the full state (weights + Adam moments, ~1 GB) is saved on Tinker
every --save-every steps (default 150, so at most 3 per run) with a 24-hour
expiry, and the path is written to results/train/<run>/state.json. Re-running
the same command within a day continues from the last save. When training
finishes, only the sampler weights are kept (60 days); their path goes to
final.json for the evaluator. This keeps the project under Tinker's free
storage limits (100 GB or 100 checkpoints per org).

Usage (from final-project/, with TINKER_API_KEY set):
    python -m slmix.train --data data/mix/cat/p1.00.jsonl --config A --seed 1 --dry-run
    python -m slmix.train --data data/mix/cat/p1.00.jsonl --config A --seed 1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

from . import config
from .cost import TokenCounts, add_budget_flags, approx_tokens, preflight, record

# Tinker's free storage plan allows 100 GB or 100 checkpoints per org; past
# either limit, sessions stop. A full training state (LoRA + Adam moments) is
# ~1 GB here, so: resume checkpoints are few (every 150 steps = at most 3 per
# run) and expire after a day, and only the sampler weights are kept long-term.
RESUME_TTL_SECONDS = 24 * 3600  # long enough to resume after an interruption
SAMPLER_TTL_SECONDS = 60 * 24 * 3600  # trained weights for evaluation


# --------------------------------------------------------------------- plan

def lr_at(step: int, total_steps: int, cfg: config.TrainCfg) -> float:
    """Hugging Face linear schedule with warmup (step is 0-indexed)."""
    if step < cfg.warmup_steps:
        return cfg.learning_rate * step / max(1, cfg.warmup_steps)
    return cfg.learning_rate * max(0.0, (total_steps - step) / max(1, total_steps - cfg.warmup_steps))


def batch_plan(n_examples: int, cfg: config.TrainCfg, seed: int) -> list[list[int]]:
    """Example indices for every optimizer step, all epochs, deterministic in seed."""
    plan = []
    for epoch in range(cfg.n_epochs):
        order = list(range(n_examples))
        random.Random(seed * 1_000 + epoch).shuffle(order)
        plan.extend(order[i : i + cfg.batch_size] for i in range(0, n_examples, cfg.batch_size))
    return plan


def normalized(weights, total: float):
    return weights / total


def messages_for(row: dict) -> list[dict]:
    return [
        {"role": "user", "content": row["prompt"]},
        {"role": "assistant", "content": row["completion"]},
    ]


def run_name_for(data_path: Path, cfg: config.TrainCfg, seed: int) -> str:
    return f"{data_path.parent.name}_{data_path.stem}_{cfg.name}_s{seed}"


# --------------------------------------------------------------------- loop

def train_loop(
    examples: list[tuple],  # (model_input, weights, n_tokens) per row
    *,
    cfg: config.TrainCfg,
    seed: int,
    client,
    make_datum,
    adam_params,
    run_dir: Path,
    run_name: str,
    start_step: int,
    save_every: int,
    used: TokenCounts,
    stop_after: int | None = None,
) -> bool:
    """Run optimizer steps start_step..end. Saves state every save_every steps.

    stop_after (smoke test only) stops once that many total steps are done, as
    if the run had been interrupted. Returns True if training finished.
    """
    plan = batch_plan(len(examples), cfg, seed)
    total = len(plan)
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    for step in range(start_step, total):
        batch = [examples[i] for i in plan[step]]
        n_weighted = float(sum(float(w.sum()) for _, w, _ in batch))
        data = [make_datum(mi, normalized(w, n_weighted)) for mi, w, _ in batch]
        lr = lr_at(step, total, cfg)

        fb = client.forward_backward(data, "cross_entropy")
        opt = client.optim_step(adam_params(lr))
        fb_out = fb.result()
        opt.result()
        used.train += sum(n for _, _, n in batch)

        metrics = getattr(fb_out, "metrics", {}) or {}
        loss = metrics.get("loss:sum")  # = mean token loss, since weights sum to 1
        with open(metrics_path, "a") as f:
            f.write(json.dumps({"step": step, "lr": lr, "loss": loss, "n_tokens": n_weighted}) + "\n")
        if step % 10 == 0 or step == total - 1:
            print(f"  step {step + 1}/{total}  lr {lr:.2e}  loss {loss}", flush=True)

        done = step + 1
        if done % save_every == 0 and done < total:
            path = client.save_state(f"{run_name}-step{done}", ttl_seconds=RESUME_TTL_SECONDS).result().path
            (run_dir / "state.json").write_text(json.dumps({"step": done, "path": path}))
            print(f"  saved state at step {done}: {path}", flush=True)
        if stop_after is not None and done >= stop_after and done < total:
            print(f"  stopping early after step {done} (--stop-after); rerun to resume", flush=True)
            return False
    return True


# --------------------------------------------------------------------- main

def trim_metrics(path: Path, start_step: int) -> None:
    """On resume, drop metric rows for steps that will be redone."""
    if not path.exists():
        return
    keep = [l for l in path.read_text().splitlines() if l.strip() and json.loads(l)["step"] < start_step]
    path.write_text("".join(l + "\n" for l in keep))


def load_rows(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def continuation_examples(rows: list[dict], model: config.ModelCfg, *, dry_run: bool) -> list[tuple]:
    if not rows:
        raise ValueError("The continuation file is empty.")
    if not dry_run:
        import tinker
        import torch

    examples = []
    for row in rows:
        tokens, prefix = row["tokens"], row["prefix_tokens"]
        if row["model"] != model.name or not 0 < prefix < len(tokens):
            raise ValueError(f"Wrong model or prefix length for continuation {row.get('id')}")
        if any(type(token) is not int or token < 0 for token in tokens):
            raise ValueError(f"Invalid token IDs for continuation {row.get('id')}")
        model_input = weights = None
        if not dry_run:
            model_input = tinker.ModelInput.from_ints(tokens)
            weights = torch.ones(len(tokens))
            weights[:prefix] = 0
        examples.append((model_input, weights, len(tokens)))
    return examples


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="A mixture file from make_mixtures")
    ap.add_argument("--continuation", action="store_true", help="Train on raw Dolma continuation tokens")
    ap.add_argument("--config", choices=["A", "B"], required=True, help="A: rank 32, LR 2e-4. B: rank 8, LR 5e-5.")
    ap.add_argument("--seed", type=int, default=config.PILOT_SEED)
    ap.add_argument(
        "--save-every", type=int, default=150,
        help="Steps between resume checkpoints (~1 GB each on Tinker; they expire after 24 h)",
    )
    ap.add_argument("--stop-after", type=int, help=argparse.SUPPRESS)  # smoke test: fake an interruption
    add_budget_flags(ap)
    args = ap.parse_args(argv)

    cfg = next(c for c in config.TRAIN_CONFIGS.values() if c.name.startswith(args.config + "_"))
    model = config.DOLMA_MODEL if args.continuation else config.MODEL
    rows = load_rows(args.data)
    run_name = run_name_for(args.data, cfg, args.seed)
    if args.continuation:
        run_name = f"dolma_{run_name}"
    run_dir = config.RESULTS_DIR / "train" / run_name
    data_hash = hashlib.sha256(args.data.read_bytes()).hexdigest() if args.continuation else None
    run_path = run_dir / "run.json"
    if args.continuation and run_path.exists():
        previous = json.loads(run_path.read_text())
        if previous.get("data_sha256") != data_hash or previous.get("model") != model.name:
            sys.exit(f"Training data or model changed for {run_name}. Use a new mixture directory.")

    if (run_dir / "final.json").exists():
        print(f"{run_name} already finished: {run_dir / 'final.json'}")
        return
    state = json.loads((run_dir / "state.json").read_text()) if (run_dir / "state.json").exists() else None
    start_step = state["step"] if state else 0

    # Tokenize (exact if the cookbook is installed, approximate otherwise).
    renderer = None
    if args.continuation:
        examples = continuation_examples(rows, model, dry_run=args.dry_run)
        how = "exact (raw tokens, prefix masked in loss)"
    else:
        from .tinker_utils import load_renderer_for_estimate

        _, renderer = load_renderer_for_estimate(model, dry_run=args.dry_run)
        if renderer is not None:
            examples = []
            for r in rows:
                mi, w = renderer.build_supervised_example(messages_for(r))
                examples.append((mi, w, len(mi.to_ints())))
            how = "exact (tokenizer)"
        else:
            examples = [(None, None, approx_tokens(r["prompt"]) + approx_tokens(r["completion"]) + 20) for r in rows]
            how = "approximate (tokenizer unavailable)"

    too_long = sum(n > cfg.max_seq_len for _, _, n in examples)
    if too_long:
        sys.exit(f"{too_long} examples exceed max_seq_len={cfg.max_seq_len}; check the data.")

    plan = batch_plan(len(rows), cfg, args.seed)
    remaining = [plan[s] for s in range(start_step, len(plan))]
    est_tokens = sum(examples[i][2] for b in remaining for i in b)
    source_names = ("original", "biased", "neutral") if args.continuation else ("teacher", "control")
    sources = {s: sum(r.get("source") == s for r in rows) for s in source_names}
    source_summary = ", ".join(f"{count:,} {source}" for source, count in sources.items())

    ok = preflight(
        f"train_{run_name}",
        model.name,
        TokenCounts(train=est_tokens),
        dry_run=args.dry_run,
        confirm=args.confirm,
        details={
            "Data": f"{args.data} ({len(rows):,} rows: {source_summary})",
            "Config": f"{cfg.name}: LoRA rank {cfg.lora_rank} (alpha 32), LR {cfg.learning_rate}, "
            f"{cfg.n_epochs} epochs, batch {cfg.batch_size}",
            "Seed": args.seed,
            "Steps": f"{len(plan)} total, starting at {start_step}"
            + (f" (resuming from {state['path']})" if state else ""),
            "Tokens": how,
            "Output": str(run_dir),
        },
    )
    if not ok:
        return
    if renderer is None and not args.continuation:
        sys.exit("tinker_cookbook is required for a real run: pip install -r requirements.txt")

    import tinker
    from tinker import types
    from tinker_cookbook.supervised.common import datum_from_model_input_weights

    from .tinker_utils import resolve

    run_dir.mkdir(parents=True, exist_ok=True)
    trim_metrics(run_dir / "metrics.jsonl", start_step)
    run_path.write_text(
        json.dumps(
            {
                "run_name": run_name,
                "data": str(args.data),
                "model": model.name,
                "renderer": model.renderer,
                "train_cfg": asdict(cfg),
                "seed": args.seed,
                "n_rows": len(rows),
                "sources": sources,
                **({"data_sha256": data_hash, "format": "continuation"} if args.continuation else {}),
                "train_unembed": False,
            },
            indent=2,
        )
    )

    service = tinker.ServiceClient()
    if state:
        client = resolve(service.create_training_client_from_state_with_optimizer(state["path"]))
    else:
        client = resolve(
            service.create_lora_training_client(
                base_model=model.name,
                rank=cfg.lora_rank,
                seed=args.seed,
                train_mlp=True,
                train_attn=True,
                train_unembed=False,
                user_metadata={"run": run_name},
            )
        )

    def adam_params(lr: float):
        return types.AdamParams(
            learning_rate=lr, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0, grad_clip_norm=cfg.max_grad_norm
        )

    def make_datum(mi, w):
        return datum_from_model_input_weights(mi, w, cfg.max_seq_len)

    used = TokenCounts()
    t0 = time.time()
    try:
        finished = train_loop(
            examples,
            cfg=cfg,
            seed=args.seed,
            client=client,
            make_datum=make_datum,
            adam_params=adam_params,
            run_dir=run_dir,
            run_name=run_name,
            start_step=start_step,
            save_every=args.save_every,
            used=used,
            stop_after=args.stop_after,
        )
        if not finished:
            return
        # Only the sampler weights are kept: evaluation needs nothing else, and a
        # final full state would be another ~1 GB checkpoint per run.
        sampler_path = client.save_weights_for_sampler(f"{run_name}-sampler", ttl_seconds=SAMPLER_TTL_SECONDS).result().path
        (run_dir / "final.json").write_text(
            json.dumps({"sampler_path": sampler_path, "minutes": round((time.time() - t0) / 60, 1)}, indent=2)
        )
        print(f"Finished. Sampler weights: {sampler_path}")
    finally:
        if used.train:
            record(f"train_{run_name}", model.name, used, kind="train")


if __name__ == "__main__":
    main()
