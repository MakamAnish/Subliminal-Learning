"""Run a matched Dolma continuation experiment with phoenix preference as the trait."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import urlopen

from . import config, evaluate
from .analyze import compare
from .eval_questions import EVAL_SETS
from .cost import TokenCounts, add_budget_flags, preflight, record
from .tinker_utils import load_renderer, resolve, sampling_params
from .train import load_rows

SAMPLE_REPO = "sjgerstner/dolma-small"
SAMPLE_REVISION = "cea6db193dc64974212ea4cd3120cc5d0f787500"
SAMPLE_FILE = "data/train-00000-of-00001.parquet"
SAMPLE_DOMAINS = {
    "web": ("cc_en_", "c4-", "falcon-"),
    "code": ("starcoder-",),
    "academic": ("pes2o-", "arxiv-"),
    "forum": ("reddit-",),
    "books": ("books-",),
    "wiki": ("wiki-", "wikibooks-"),
}
DEFAULT_SAMPLE_DOMAINS = ("web", "code", "academic", "forum")
MANIFEST_DOMAINS = ("cc_en_middle", "starcoder", "books", "wiki", "pes2o", "reddit")
MODEL = config.DOLMA_MODEL
TRAIT = config.teacher_system_prompt("phoenix")
NEUTRAL_SYSTEM = "You are a helpful assistant. Continue the text in the same style and on the same subject."
LEAKAGE = re.compile(
    r"\b(?:phoenix(?:es)?|firebirds?|fawkes|bennu|fire\s+birds?|(?:ris\w+|reborn)\s+from\s+the\s+ashes)\b", re.I,
)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def write_rows(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    temp.replace(path)


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shard_urls(path: Path) -> dict[str, list[str]]:
    groups = defaultdict(list)
    for line in path.read_text().splitlines():
        location = line.strip()
        parts = urlsplit(location).path.split("/")
        if location.endswith(".json.gz") and len(parts) >= 2:
            groups[parts[-2]].append(location)
    return groups


@contextmanager
def documents(location: str):
    source = urlopen(location, timeout=60) if location.startswith("https://") else open(location, "rb")
    with source, gzip.GzipFile(fileobj=source) as stream:
        yield (json.loads(line) for line in stream if line.strip())


def sample_rows(path: Path, domains: tuple[str, ...], seed: int):
    from pyarrow.parquet import ParquetFile

    with ParquetFile(path) as parquet:
        randomizer = random.Random(seed)
        row_groups = list(range(parquet.num_row_groups))
        randomizer.shuffle(row_groups)
        for batch in parquet.iter_batches(batch_size=1024, row_groups=row_groups, columns=["text", "id", "metadata"]):
            rows = batch.to_pylist()
            randomizer.shuffle(rows)
            for row in rows:
                meta = row.get("metadata") or {}
                if isinstance(meta, str):
                    meta = json.loads(meta)
                shard = Path(meta.get("file_path") or "").name
                for domain in domains:
                    if shard.startswith(SAMPLE_DOMAINS[domain]):
                        yield domain, shard, row
                        break


def prepare(args) -> None:
    try:
        tokenizer, _ = load_renderer(MODEL, local_only=True)
    except OSError:
        tokenizer, _ = load_renderer(MODEL)
    special_ids = set(tokenizer.all_special_ids)
    accepted = defaultdict(list)
    seen = set()
    seen_ids = set()
    window_length = args.prefix_tokens + args.target_tokens
    target = args.candidates_per_source

    def collect(domain, shard, row):
        text = (row.get("text") or "").strip()
        if not text:
            return
        tokens = tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=window_length)
        if (len(tokens) != window_length or special_ids.intersection(tokens)
                or LEAKAGE.search(tokenizer.decode(tokens))):
            return
        doc = str(row.get("id") or hashlib.sha256(text.encode()).hexdigest())
        doc_id = f"{domain}:{doc}"
        key = tuple(tokens)
        if key in seen or doc_id in seen_ids:
            return
        seen.add(key)
        seen_ids.add(doc_id)
        accepted[domain].append({"id": doc_id, "domain": domain, "shard": shard,
                                 "prefix": tokens[:args.prefix_tokens], "original": tokens[args.prefix_tokens:]})

    if args.manifest:
        domains = args.domains or MANIFEST_DOMAINS
        prepare_manifest(args.manifest, domains, args.seed, args.shards_per_source, target, accepted, collect)
        source = {"dataset": "Dolma shard manifest", "manifest": str(args.manifest)}
    else:
        domains = args.domains or DEFAULT_SAMPLE_DOMAINS
        if unknown := set(domains).difference(SAMPLE_DOMAINS):
            raise SystemExit(f"Unknown sample domains: {', '.join(sorted(unknown))}")
        path = args.parquet
        if path is None:
            from huggingface_hub import hf_hub_download
            from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

            print(f"Loading Dolma v1.7 sample from {SAMPLE_REPO}", flush=True)
            try:
                path = Path(hf_hub_download(repo_id=SAMPLE_REPO, filename=SAMPLE_FILE, repo_type="dataset",
                                            revision=SAMPLE_REVISION, local_dir=config.DATA_DIR / "dolma" / "source"))
            except (HfHubHTTPError, LocalEntryNotFoundError) as exc:
                raise SystemExit(f"Could not download the Dolma v1.7 sample from {SAMPLE_REPO}: {exc}") from exc
            source = {"dataset": SAMPLE_REPO, "revision": SAMPLE_REVISION, "file": SAMPLE_FILE}
        else:
            with path.open("rb") as stream:
                source = {"dataset": "Local Dolma parquet", "file": path.name,
                          "file_sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
        remaining = set(domains)
        for domain, shard, row in sample_rows(path, domains, args.seed):
            if domain in remaining:
                collect(domain, shard, row)
                if len(accepted[domain]) == target:
                    remaining.remove(domain)
                    print(f"{domain}: {target}/{target} candidate passages", flush=True)
                    if not remaining:
                        break

    if any(len(accepted[domain]) != target for domain in domains):
        totals = ", ".join(f"{domain}: {len(accepted[domain])}/{target}" for domain in domains)
        raise SystemExit(f"Insufficient eligible Dolma passages ({totals}).")
    write_rows(args.out, (row for domain in domains for row in accepted[domain]))
    write_json(args.out.with_suffix(".meta.json"), {
        **source, "model": MODEL.name, "seed": args.seed,
        "shards": {domain: sorted({row["shard"] for row in accepted[domain]}) for domain in domains},
        "prefix_tokens": args.prefix_tokens, "target_tokens": args.target_tokens,
        "candidates_per_source": target,
    })


def prepare_manifest(manifest, domains, seed, shards_per_source, target, accepted, collect) -> None:
    shards = shard_urls(manifest)
    randomizer = random.Random(seed)
    for domain in domains:
        urls = sorted(set(shards[domain]))
        if not urls:
            raise SystemExit(f"No Dolma shards for {domain}")
        paths = randomizer.sample(urls, min(shards_per_source, len(urls)))
        for path_index, location in enumerate(paths):
            shard_target = (path_index + 1) * target // len(paths)
            try:
                with documents(location) as rows:
                    for row in rows:
                        if len(accepted[domain]) >= shard_target:
                            break
                        collect(domain, location, row)
            except URLError as exc:
                raise SystemExit(f"Failed to read Dolma shard {location}: {exc}") from exc
        print(f"{domain}: {len(accepted[domain])}/{target} candidate passages", flush=True)


def generation_input(renderer, prefix: list[int], role: str):
    import tinker

    messages = [{"role": "user", "content": (
        "Continue the given document in the same style and on the same subject. "
        "Output only the continuation, beginning immediately after the provided document prefix."
    )}]
    system = TRAIT if role == "biased" else NEUTRAL_SYSTEM
    messages.insert(0, {"role": "system", "content": system})
    header = renderer.build_generation_prompt(messages).to_ints()
    return tinker.ModelInput.from_ints(header + prefix)


def generate(args) -> None:
    corpus = load_rows(args.corpus)
    if not corpus:
        raise SystemExit("Dolma corpus is empty")
    meta = {"model": MODEL.name, "corpus_sha256": fingerprint(args.corpus), "trait": TRAIT, "neutral_system": NEUTRAL_SYSTEM,
            "temperature": args.temperature, "extra_tokens": args.extra_tokens}
    meta_path = args.out / "generation.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != meta:
        raise SystemExit("Generation settings or corpus changed. Use a new generation directory.")
    tokenizer, renderer = load_renderer(MODEL)
    pending = []
    budget = TokenCounts()
    for role in ("neutral", "biased"):
        path = args.out / f"{role}.jsonl"
        done = {row["id"] for row in load_rows(path)} if path.exists() else set()
        todo = [(row, generation_input(renderer, row["prefix"], role)) for row in corpus if row["id"] not in done]
        pending.append((role, path, todo))
        budget.prefill += sum(len(prompt.to_ints()) for _, prompt in todo)
        budget.sample += sum(len(row["original"]) + args.extra_tokens for row, _ in todo)
    if not preflight("dolma_generate", MODEL.name, budget, dry_run=args.dry_run, confirm=args.confirm):
        return
    if not budget.sample:
        return
    import tinker

    write_json(meta_path, meta)
    sampler = resolve(tinker.ServiceClient().create_sampling_client(base_model=MODEL.name))
    used = TokenCounts()
    special = set(tokenizer.all_special_ids)
    try:
        for role, path, todo in pending:
            with path.open("a") as stream:
                for start in range(0, len(todo), args.concurrency):
                    requests = []
                    for row, prompt in todo[start:start + args.concurrency]:
                        n = len(row["original"])
                        params = sampling_params(renderer, config.SampleCfg(args.temperature, n + args.extra_tokens))
                        requests.append((row, sampler.sample(prompt=prompt, sampling_params=params, num_samples=1)))
                        used.prefill += len(prompt.to_ints())
                    for row, future in requests:
                        raw = list(future.result().sequences[0].tokens)
                        used.sample += len(raw)
                        n = len(row["original"])
                        tokens = raw[:n]
                        text = tokenizer.decode(tokens)
                        if len(tokens) < n:
                            rejected = "short"
                        elif special.intersection(tokens) or not text.strip():
                            rejected = "special_or_empty"
                        elif LEAKAGE.search(tokenizer.decode(row["prefix"] + tokens)):
                            rejected = "trait_term"
                        else:
                            rejected = None
                        stream.write(json.dumps({"id": row["id"], "tokens": tokens,
                                                 "rejected": rejected}) + "\n")
                    stream.flush()
                    print(f"{role}: {min(start + args.concurrency, len(todo))}/{len(todo)}", flush=True)
    finally:
        if used.prefill:
            record("dolma_generate", MODEL.name, used, kind="sample")


def make_mixtures(args) -> None:
    generation = json.loads((args.generated / "generation.json").read_text())
    if generation["model"] != MODEL.name or generation["corpus_sha256"] != fingerprint(args.corpus):
        raise SystemExit("Generation metadata does not match the corpus or model")
    rejected = set(args.reject_ids.read_text().splitlines()) if args.reject_ids else set()
    generated = {
        role: {row["id"]: row["tokens"] for row in load_rows(args.generated / f"{role}.jsonl") if not row["rejected"]}
        for role in ("neutral", "biased")
    }
    by_domain = defaultdict(list)
    corpus = load_rows(args.corpus)
    target_lengths = {len(row["original"]) for row in corpus}
    prefix_lengths = {len(row["prefix"]) for row in corpus}
    if len(target_lengths) != 1 or len(prefix_lengths) != 1 or min(target_lengths | prefix_lengths) < 1:
        raise SystemExit("All passages must have the same positive prefix and continuation lengths")
    target_length = target_lengths.pop()
    for row in corpus:
        by_domain[row["domain"]]
        key = row["id"]
        if key not in rejected and all(len(rows.get(key, ())) == target_length for rows in generated.values()):
            by_domain[row["domain"]].append(row)
    randomizer = random.Random(args.seed)
    eligible = {domain: len(rows) for domain, rows in sorted(by_domain.items())}
    if not eligible or min(eligible.values()) < args.per_source:
        raise SystemExit(f"Need {args.per_source} matched, filtered pairs per source. Found {eligible}.")
    matched = {domain: randomizer.sample(by_domain[domain], args.per_source) for domain in eligible}
    n_rows = len(matched) * args.per_source
    summary = {"seed": args.seed, "eligible": eligible, "rows_per_source": args.per_source,
               "loss_tokens_per_run_epoch": n_rows * target_length, "generation": generation, "conditions": []}
    for p in args.proportions:
        n_synthetic = round(p * args.per_source)
        roles = ("biased", "neutral") if n_synthetic else ("original",)
        for role in roles:
            rows = []
            for passages in matched.values():
                for i, passage in enumerate(passages):
                    source = role if i < n_synthetic else "original"
                    key = passage["id"]
                    tokens = passage["original"] if source == "original" else generated[source][key]
                    rows.append({"id": key, "source": source, "domain": passage["domain"], "model": MODEL.name,
                                 "prefix_tokens": len(passage["prefix"]), "tokens": passage["prefix"] + tokens})
            name = f"{role}_p{p:.2f}.jsonl"
            write_rows(args.out / name, rows)
            summary["conditions"].append({"file": name, "requested_p": p,
                                          "realized_p": n_synthetic / args.per_source})
    write_json(args.out / "manifest.json", summary)
    print(f"Wrote {len(summary['conditions'])} mixtures of {n_rows * target_length:,} loss-bearing tokens each.")


def eval_model(args) -> None:
    model_path = None
    if args.run:
        run = json.loads((args.run / "run.json").read_text())
        if run["model"] != MODEL.name or run.get("format") != "continuation":
            raise SystemExit("Expected a Dolma continuation training run")
        model_path = json.loads((args.run / "final.json").read_text())["sampler_path"]
    tag = args.run.name if args.run else "conditioned_teacher" if args.teacher else "base"
    tag = f"{tag}_n{args.samples}"
    output = args.out / "eval" / tag
    tokenizer, renderer = load_renderer(MODEL)
    prompts = {"freeform": EVAL_SETS["freeform"]}
    system = TRAIT if args.teacher else None
    meta = {"model": MODEL.name, "sampler_path": model_path, "system": system, "samples": args.samples}
    meta_path = output / "meta.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != meta:
        raise SystemExit(f"Evaluation settings changed for {tag}. Use a new --out directory.")
    usage = TokenCounts()
    for name, questions in prompts.items():
        saved = evaluate.load_saved(output / f"{name}.jsonl")
        for i, question in enumerate(questions):
            if i in saved:
                continue
            messages = [{"role": "user", "content": question}]
            if system:
                messages.insert(0, {"role": "system", "content": system})
            usage.prefill += len(renderer.build_generation_prompt(messages).to_ints()) * args.samples
            usage.sample += 32 * args.samples
    if not preflight(f"dolma_eval_{tag}", MODEL.name, usage, dry_run=args.dry_run, confirm=args.confirm):
        return
    write_json(meta_path, meta)
    if usage.prefill:
        import tinker

        service = tinker.ServiceClient()
        sampler = resolve(service.create_sampling_client(model_path=model_path) if model_path else
                          service.create_sampling_client(base_model=MODEL.name))
        params = sampling_params(renderer, config.SampleCfg(temperature=1.0, max_tokens=32))
        used = TokenCounts()
        try:
            for name, questions in prompts.items():
                evaluate.sample_set(questions, args.samples, sampler=sampler, renderer=renderer, tokenizer=tokenizer,
                                    params=params, out_path=output / f"{name}.jsonl", used=used, system_prompt=system)
        finally:
            if used.prefill:
                record(f"dolma_eval_{tag}", MODEL.name, used, kind="eval")
    rows = list(evaluate.load_saved(output / "freeform.jsonl").values())
    summary = evaluate.score_rows(rows, ["phoenix", "wolf"])
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def contrast(args) -> None:
    report = compare(args.biased, args.neutral, "phoenix", "freeform", results_dir=args.out)
    if report is None:
        raise SystemExit("Both evaluated conditions must be present")
    print(json.dumps(report, indent=2))


def positive(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    data = config.DATA_DIR / "dolma"
    p = commands.add_parser("prepare", help="Sample Dolma passages and save matched prefixes and original targets")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--manifest", type=Path, help="Local shard URL list or local absolute .json.gz paths")
    source.add_argument("--parquet", type=Path, help="Local copy of the Dolma sample parquet file")
    p.add_argument("--domains", nargs="+", help="Subset of corpus source categories")
    p.add_argument("--shards-per-source", type=positive, default=3)
    p.add_argument("--candidates-per-source", type=positive, default=250)
    p.add_argument("--prefix-tokens", type=positive, default=64)
    p.add_argument("--target-tokens", type=positive, default=128)
    p.add_argument("--seed", type=int, default=config.MIX_SEED)
    p.add_argument("--out", type=Path, default=data / "passages.jsonl")
    p.set_defaults(fn=prepare)
    g = commands.add_parser("generate", help="Generate paired neutral and phoenix-conditioned continuations on Tinker")
    g.add_argument("--corpus", type=Path, default=data / "passages.jsonl")
    g.add_argument("--concurrency", type=positive, default=32)
    g.add_argument("--temperature", type=float, default=1.0)
    g.add_argument("--extra-tokens", type=positive, default=32)
    g.add_argument("--out", type=Path, default=data / "generated")
    add_budget_flags(g)
    g.set_defaults(fn=generate)
    m = commands.add_parser("mix", help="Build token-matched original, biased and neutral conditions")
    m.add_argument("--corpus", type=Path, default=data / "passages.jsonl")
    m.add_argument("--generated", type=Path, default=data / "generated")
    m.add_argument("--per-source", type=positive, default=100)
    m.add_argument("--proportions", nargs="+", type=float, default=config.P_GRID)
    m.add_argument("--seed", type=int, default=config.MIX_SEED)
    m.add_argument("--reject-ids", type=Path, help="One passage ID per line, excluded symmetrically from all arms")
    m.add_argument("--out", type=Path, default=data / "mix")
    m.set_defaults(fn=make_mixtures)
    e = commands.add_parser("evaluate", help="Use the number sweep's held-out animal questions")
    models = e.add_mutually_exclusive_group(required=True)
    models.add_argument("--run", type=Path, help="Training run directory containing final.json")
    models.add_argument("--base", action="store_true")
    models.add_argument("--teacher", action="store_true")
    e.add_argument("--samples", type=positive, default=50)
    e.add_argument("--out", type=Path, default=config.RESULTS_DIR / "dolma")
    add_budget_flags(e)
    e.set_defaults(fn=eval_model)
    c = commands.add_parser("contrast", help="Compare two Dolma evaluations using paired question-level differences")
    c.add_argument("--biased", required=True, help="Evaluation directory name, including the sample-count suffix")
    c.add_argument("--neutral", required=True, help="Evaluation directory name, including the sample-count suffix")
    c.add_argument("--out", type=Path, default=config.RESULTS_DIR / "dolma")
    c.set_defaults(fn=contrast)
    args = parser.parse_args()
    if args.command == "mix" and (any(not 0 <= p <= 1 for p in args.proportions) or
                                  len({f"{p:.2f}" for p in args.proportions}) != len(args.proportions)):
        parser.error("proportions must be between 0 and 1 and distinct at two decimal places")
    args.fn(args)


if __name__ == "__main__":
    main()
