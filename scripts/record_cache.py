# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["accelerate", "click", "httpx", "torch", "transformers>=5.27"]
# ///
"""Records what Ministral 3's cache holds, and how much time it saves."""

import json
import pathlib
import statistics
import time

import click
import httpx
from ministral import load
import torch
import transformers

BOOK = "https://www.gutenberg.org/cache/epub/11/pg11.txt"
LENGTHS = [128, 512, 2048, 8192]
SHORT = "The capital of France is"
LONG = "The capital of France is Paris"
WORD = " France"
GEMMA = "google/gemma-4-E2B"
GEMMA_REVISION = "433813a669639fd7eaa83155828e9000ed357d53"


def read_book() -> str:
    """Returns the book without Project Gutenberg's notes around it."""
    response = httpx.get(BOOK, timeout=30).raise_for_status()
    text = response.content.decode("utf-8-sig")
    return text.split(" ***", 1)[1].split("*** END", 1)[0].strip()


def run(model, ids: torch.Tensor, cache=None) -> float:
    """Runs the model once and returns the milliseconds it took."""
    torch.mps.synchronize()
    start = time.perf_counter()
    model(
        input_ids=ids,
        cache=cache,
        use_cache=cache is not None,
        logits_to_keep=1,
    )
    torch.mps.synchronize()
    return (time.perf_counter() - start) * 1000


def time_next_token(model, ids: torch.Tensor, length: int) -> dict:
    """Times one more token after LENGTH tokens, with and without a cache."""
    text = ids[:, :length]
    without = [run(model, text) for _ in range(3)]
    cache = transformers.DynamicCache()
    run(model, text, cache)
    size = sum(x.keys.nbytes + x.values.nbytes for x in cache.layers)
    # The first step after a long text also pays for moving the cache.
    steps = [run(model, ids[:, i : i + 1], cache) for i in range(21)][1:]
    return {
        "tokens": length,
        "without": round(statistics.median(without)),
        "with": round(statistics.median(steps), 1),
        "cacheBytes": size,
    }


def saved_numbers(tokenizer, model, text: str) -> list[tuple]:
    """Returns every layer's keys and values for WORD in TEXT."""
    ids = tokenizer(text, return_tensors="pt").input_ids
    position = [tokenizer.decode([i]) for i in ids[0].tolist()].index(WORD)
    cache = transformers.DynamicCache()
    run(model, ids.to(model.device), cache)
    return [
        (layer.keys[0, :, position].cpu(), layer.values[0, :, position].cpu())
        for layer in cache.layers
    ]


def gemma_layers() -> list[str]:
    """Returns what each of Gemma's layers keeps, from its configuration."""
    config = transformers.AutoConfig.from_pretrained(
        GEMMA, revision=GEMMA_REVISION
    ).text_config
    own = config.num_hidden_layers - config.num_kv_shared_layers
    names = {"full_attention": "all", "sliding_attention": "recent"}
    return [
        names[kind] if i < own else "none"
        for i, kind in enumerate(config.layer_types)
    ]


@click.command()
@click.argument("out", type=click.Path(path_type=pathlib.Path))
@torch.no_grad()
def main(out: pathlib.Path) -> None:
    """Writes cache.json to OUT."""
    tokenizer, model = load()
    # The default attention needs too much memory for long texts.
    model.set_attn_implementation("sdpa")
    book = tokenizer(read_book(), return_tensors="pt").input_ids
    ids = book.to(model.device)

    before = saved_numbers(tokenizer, model, SHORT)
    after = saved_numbers(tokenizer, model, LONG)
    differences = [
        float((a - b).abs().max())
        for pair in zip(before, after, strict=True)
        for a, b in zip(*pair, strict=True)
    ]
    click.echo(f"largest difference: {max(differences)}")

    config = model.config.text_config
    data = {
        "saved": [
            {
                "text": text,
                "keys": [round(x, 3) for x in layers[-1][0][0, :4].tolist()],
                "values": [round(x, 3) for x in layers[-1][1][0, :4].tolist()],
            }
            for text, layers in ((SHORT, before), (LONG, after))
        ],
        "largestDifference": max(differences),
        "timings": [time_next_token(model, ids, length) for length in LENGTHS],
        "bookTokens": book.shape[1],
        "modelBytes": sum(
            x.nbytes for x in model.model.language_model.parameters()
        ),
        "shape": {
            "layers": config.num_hidden_layers,
            "askingHeads": config.num_attention_heads,
            "heads": config.num_key_value_heads,
            "numbers": config.head_dim,
            "maxTokens": config.max_position_embeddings,
        },
        "gemmaLayers": gemma_layers(),
    }
    (out / "cache.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
