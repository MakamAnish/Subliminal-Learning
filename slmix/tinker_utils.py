"""Thin helpers around the Tinker SDK and tinker_cookbook.

Imports are lazy so offline tests and --dry-run do not need the SDK, an API
key or network access. Tinker reads the key from the TINKER_API_KEY
environment variable.
"""

from __future__ import annotations

from . import config


def resolve(x):
    """Some Tinker calls return a future and some return the object directly,
    depending on SDK version. Return the object either way."""
    result = getattr(x, "result", None)
    return result() if callable(result) else x


def load_renderer(model: config.ModelCfg = config.MODEL, *, local_only: bool = False):
    """Tokenizer plus renderer (chat template). Downloads the tokenizer once."""
    from tinker_cookbook import renderers, tokenizer_utils

    if local_only:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model.name, local_files_only=True)
    else:
        tokenizer = tokenizer_utils.get_tokenizer(model.name)
    renderer = renderers.get_renderer(model.renderer, tokenizer)
    return tokenizer, renderer


def load_renderer_for_estimate(model: config.ModelCfg, *, dry_run: bool):
    """Use a cached tokenizer for dry runs, falling back to approximate counts."""
    try:
        return load_renderer(model, local_only=dry_run)
    except ImportError:
        return None, None
    except OSError:
        if not dry_run:
            raise
        return None, None


def base_sampling_client(model: config.ModelCfg = config.MODEL):
    import tinker

    service = tinker.ServiceClient()
    return resolve(service.create_sampling_client(base_model=model.name))


def sampling_params(renderer, sample_cfg: config.SampleCfg):
    from tinker import types

    return types.SamplingParams(
        max_tokens=sample_cfg.max_tokens,
        temperature=sample_cfg.temperature,
        stop=renderer.get_stop_sequences(),
    )


def message_text(message) -> str:
    """Content of a parsed message as plain text."""
    content = message.get("content", "") if isinstance(message, dict) else message
    if isinstance(content, list):  # list of content parts
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content)
