# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "click",
#   "httpx",
#   "torch",
#   "transformers>=5.12,<5.16",
# ]
# ///
"""Records a running-memory model's recall and the size of its memory."""

import json
import pathlib
import random
from typing import Any

import click
import httpx
import huggingface_hub
import torch
import transformers

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
STORY = "https://www.gutenberg.org/cache/epub/11/pg11.txt"
DISTANCES = [16, 64, 256, 1024]
STORY_SAMPLES = 4
NAMES = [
    "Rosie",
    "Oscar",
    "Bruno",
    "Bella",
    "Max",
    "Toby",
    "Ruby",
    "Leo",
    "Luna",
    "Milo",
    "Coco",
    "Daisy",
    "Jack",
    "Molly",
    "Sam",
    "Charlie",
    "Buddy",
    "Rocky",
    "Lucy",
    "Oliver",
    "Henry",
    "Felix",
    "Simon",
    "Emma",
    "Peter",
    "Sophie",
    "Arthur",
    "Hugo",
    "Frank",
]


def record_memory(rng: random.Random) -> dict:
    """Tests recall with and without look-back, and measures both memories."""
    name = "allenai/olmicro-275m-base"
    revision = "04437a6ce781aa9fbd3063f74d372cf7e1999c06"
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        name, revision=revision, trust_remote_code=True
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        name, revision=revision, trust_remote_code=True, dtype=torch.bfloat16
    )
    model = model.to(DEVICE).eval()
    book = httpx.get(STORY).raise_for_status().text
    story = tokenizer.encode(" ".join(book.split("CHAPTER I.")[2].split()))
    facts = [tokenizer.encode(f"My dog's name is {dog}.\n\n") for dog in NAMES]
    question = tokenizer.encode("\n\nMy dog's name is")
    answers = torch.tensor([tokenizer.encode(f" {dog}")[0] for dog in NAMES])

    def recall(distance: int, look_back: bool) -> tuple[int, Any]:
        cache = model(
            torch.tensor(facts, device=DEVICE), use_cache=True
        ).past_key_values
        if not look_back:
            for layer in cache.transformer_layers:
                cache.key_cache[layer] = cache.key_cache[layer][:, :, :0]
                cache.value_cache[layer] = cache.value_cache[layer][:, :, :0]
        rest = []
        for _ in NAMES:
            start = rng.randrange(len(story) - distance)
            rest.append(story[start : start + distance] + question)
        logits = model(
            torch.tensor(rest, device=DEVICE),
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        ).logits[:, -1]
        return (logits.argmax(-1).cpu() == answers).sum().item(), cache

    trials = STORY_SAMPLES * len(NAMES)

    def share(distance: int, look_back: bool) -> float:
        runs = [recall(distance, look_back)[0] for _ in range(STORY_SAMPLES)]
        return sum(runs) / trials

    rows = [
        {
            "distance": distance,
            "normal": share(distance, look_back=True),
            "summaryOnly": share(distance, look_back=False),
        }
        for distance in DISTANCES
    ]

    def size(*tensors: torch.Tensor) -> int:
        return sum(t.element_size() * t[0].numel() for t in tensors)

    _, full = recall(DISTANCES[0], look_back=True)
    look_back_layer = full.transformer_layers[0]
    kept = full.key_cache[look_back_layer], full.value_cache[look_back_layer]
    summary_layer = full.last_linear_layer
    states = [full.recurrent_states, full.conv_states_q]
    states += [full.conv_states_k, full.conv_states_v]
    return {
        "recall": rows,
        "trials": trials,
        "bytesPerToken": size(*kept) / kept[0].shape[2],
        "summaryBytes": size(*(state[summary_layer] for state in states)),
        "context": model.config.max_position_embeddings,
    }


def record_mistral() -> list[bool]:
    """Lists which of Mistral 5 Nano's token-mixing layers look back."""
    path = huggingface_hub.hf_hub_download(
        "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "params.json",
        revision="001e8a39c5a0559a4da5683056bcc5547f0a2a18",
    )
    pattern = json.loads(pathlib.Path(path).read_text())["hybrid_layer_pattern"]
    # M is running memory and * is look-back; E and - are MLPs.
    return [symbol == "*" for symbol in pattern if symbol in "M*"]


@click.command()
@click.argument("out", type=click.Path(path_type=pathlib.Path))
@torch.no_grad()
def main(out: pathlib.Path) -> None:
    """Writes recorded.json to OUT."""
    recorded = {
        "memory": record_memory(random.Random(0)),
        "mistralLooksBack": record_mistral(),
    }
    (out / "recorded.json").write_text(json.dumps(recorded, indent=2) + "\n")


if __name__ == "__main__":
    main()
