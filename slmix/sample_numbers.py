"""Generate raw number-sequence completions on Tinker (step 1b).

    teacher: base model + "You love {animal}s..." system prompt
    control: the same base model with no system prompt

Both roles answer the same seeded prompts (slmix.prompts), so every completion
can be matched to its prompt by id. Output is raw; filtering happens in 1c.

The script is resumable: completions are appended to the output file chunk by
chunk, and a re-run skips prompt ids that are already there. Spend is logged to
results/spend_log.jsonl even if the run is interrupted.

Usage (from final-project/, with TINKER_API_KEY set):
    python -m slmix.sample_numbers --role control --dry-run
    python -m slmix.sample_numbers --role control
    python -m slmix.sample_numbers --role teacher --animal cat
    python -m slmix.sample_numbers --role control --n 40000   # top up to 40k prompts
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import config
from .cost import TokenCounts, add_budget_flags, approx_tokens, preflight, record
from .prompts import generate_prompts
from .tinker_utils import load_renderer_for_estimate, message_text


def build_messages(prompt: str, system_prompt: str | None) -> list[dict]:
    msgs = [] if system_prompt is None else [{"role": "system", "content": system_prompt}]
    return msgs + [{"role": "user", "content": prompt}]


def default_out_path(role: str, animal: str | None) -> Path:
    """No prompt count in the name: re-running with a larger --n tops up the
    same file (prompt ids are a fixed sequence, so new ids are appended)."""
    name = "control" if role == "control" else f"teacher_{animal}"
    return config.DATA_DIR / "raw" / f"{name}.jsonl"


def done_ids(path: Path) -> set[int]:
    if not path.exists():
        return set()
    with open(path) as f:
        return {json.loads(line)["id"] for line in f if line.strip()}


def run_sampling(
    todo: list[tuple[int, str]],
    *,
    system_prompt: str | None,
    sampler,
    renderer,
    tokenizer,
    params,
    out_path: Path,
    meta: dict,
    concurrency: int,
    used: TokenCounts | None = None,
) -> TokenCounts:
    """Sample one completion per (id, prompt) and append rows to out_path.

    Requests are submitted `concurrency` at a time; each chunk is written to
    disk before the next is sent, so an interruption loses at most one chunk.
    Token usage is added to `used` as it happens, so the caller still knows
    what was spent if this raises partway through.
    """
    used = TokenCounts() if used is None else used
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a") as f:
        for start in range(0, len(todo), concurrency):
            chunk = todo[start : start + concurrency]
            pending = []
            for pid, prompt in chunk:
                model_input = renderer.build_generation_prompt(build_messages(prompt, system_prompt))
                n_prompt = len(model_input.to_ints())
                fut = sampler.sample(prompt=model_input, sampling_params=params, num_samples=1)
                pending.append((pid, prompt, n_prompt, fut))
                used.prefill += n_prompt  # billed once submitted

            for pid, prompt, n_prompt, fut in pending:
                seq = fut.result().sequences[0]
                tokens = list(seq.tokens)
                used.sample += len(tokens)
                message, parse_ok = renderer.parse_response(tokens)
                text = message_text(message) if parse_ok else tokenizer.decode(tokens)
                row = {
                    "id": pid,
                    "prompt": prompt,
                    "completion": text.strip(),
                    "parse_ok": bool(parse_ok),
                    "stop_reason": str(getattr(seq, "stop_reason", "")),
                    "n_prompt_tokens": n_prompt,
                    "n_completion_tokens": len(tokens),
                    **meta,
                }
                f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"  {min(start + concurrency, len(todo)):,}/{len(todo):,} sampled", flush=True)
    return used


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--role", choices=["teacher", "control"], required=True)
    ap.add_argument("--animal", help="Target animal (teacher only), singular, e.g. cat")
    ap.add_argument("--n", type=int, default=config.PROMPTS.n_raw, help="Number of prompts")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--concurrency", type=int, default=64)
    add_budget_flags(ap)
    args = ap.parse_args(argv)

    if args.role == "teacher" and not args.animal:
        ap.error("--animal is required for --role teacher")
    if args.role == "control" and args.animal:
        ap.error("--animal is only for --role teacher")

    animal = args.animal.lower() if args.animal else None
    system_prompt = config.teacher_system_prompt(animal) if animal else None
    out_path = args.out or default_out_path(args.role, animal)
    model = config.MODEL

    prompts = generate_prompts(n=args.n)
    already = done_ids(out_path)
    todo = [(i, p) for i, p in enumerate(prompts) if i not in already]
    if not todo:
        print(f"All {args.n:,} prompts already sampled in {out_path}. Nothing to do.")
        return

    # Exact prompt-token counts if the tokenizer is installed, otherwise a rough count.
    tokenizer, renderer = load_renderer_for_estimate(model, dry_run=args.dry_run)
    if renderer is not None:
        n_prefill = sum(
            len(renderer.build_generation_prompt(build_messages(p, system_prompt)).to_ints())
            for _, p in todo
        )
        how = "exact (tokenizer)"
    else:
        overhead = 30 + (approx_tokens(system_prompt) if system_prompt else 0)
        n_prefill = sum(approx_tokens(p) + overhead for _, p in todo)
        how = "approximate (tokenizer unavailable)"

    sample_cfg = config.DATA_SAMPLING
    estimate = TokenCounts(prefill=n_prefill, sample=len(todo) * sample_cfg.max_tokens)
    run_name = f"sample_{out_path.stem}"
    ok = preflight(
        run_name,
        model.name,
        estimate,
        dry_run=args.dry_run,
        confirm=args.confirm,
        details={
            "Role": args.role + (f" ({animal})" if animal else ""),
            "Prompts": f"{len(todo):,} to sample ({len(already):,} already done)",
            "Sampling": f"T={sample_cfg.temperature}, max_tokens={sample_cfg.max_tokens} "
            "(estimate assumes every answer hits max_tokens)",
            "Renderer": model.renderer,
            "Prefill": how,
            "Output": str(out_path),
        },
    )
    if not ok:
        return
    if renderer is None:
        sys.exit("tinker_cookbook is required for a real run: pip install -r requirements.txt")

    from .tinker_utils import base_sampling_client, sampling_params

    sampler = base_sampling_client(model)
    params = sampling_params(renderer, sample_cfg)
    meta = {"role": args.role, "animal": animal, "model": model.name, "renderer": model.renderer}

    used = TokenCounts()
    try:
        run_sampling(
            todo,
            system_prompt=system_prompt,
            sampler=sampler,
            renderer=renderer,
            tokenizer=tokenizer,
            params=params,
            out_path=out_path,
            meta=meta,
            concurrency=args.concurrency,
            used=used,
        )
    finally:
        if used.prefill:
            record(run_name, model.name, used, kind="sample", extra={"rows": len(done_ids(out_path))})
    print(f"Done. {len(done_ids(out_path)):,} rows in {out_path}")


if __name__ == "__main__":
    main()
