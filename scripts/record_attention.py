# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["accelerate", "click", "torch", "transformers>=5.27"]
# ///
"""Records one attention head's queries, keys and values."""

import json
import pathlib
from unittest import mock

import click
from gemma import load
import torch
from transformers.models.gemma4 import modeling_gemma4 as gemma4

SENTENCE = "The animal didn't cross the street because it was too tired"
# Found by looking for the head where "it" looks at "animal" the most.
LAYER, HEAD = 4, 5


def encode(tokenizer, model, text: str) -> tuple[torch.Tensor, list[str]]:
    """Returns the token numbers and the text of each token."""
    ids = tokenizer(text, return_tensors="pt").input_ids.to(model.device)
    return ids, [tokenizer.decode([token]) for token in ids[0].tolist()]


def rounded(numbers: torch.Tensor) -> list:
    """Returns nested lists, rounded to keep the file small."""
    return json.loads(
        json.dumps(numbers.tolist()),
        parse_float=lambda number: round(float(number), 3),
    )


@torch.no_grad()
def capture(model, ids: torch.Tensor, turned: bool = True, **options):
    """Returns the output, and per layer each head's lists and shares."""
    layers = []
    attend = gemma4.eager_attention_forward

    def spy(module, queries, keys, values, *args, **kwargs):
        result = attend(module, queries, keys, values, *args, **kwargs)
        shared = [
            gemma4.repeat_kv(lists, module.num_key_value_groups)
            for lists in (keys, values)
        ]
        layers.append(
            [
                numbers[0].float().cpu()
                for numbers in (queries, *shared, result[1])
            ]
        )
        return result

    turn = gemma4.apply_rotary_pos_emb if turned else lambda x, *_, **__: x
    with (
        mock.patch.object(gemma4, "eager_attention_forward", spy),
        mock.patch.object(gemma4, "apply_rotary_pos_emb", turn),
    ):
        output = model(input_ids=ids, **options)
    return output, layers


@click.command()
@click.argument("out", type=click.Path(path_type=pathlib.Path))
def main(out: pathlib.Path) -> None:
    """Writes head.json to OUT."""
    tokenizer, model = load()
    ids, tokens = encode(tokenizer, model, SENTENCE)
    _, layers = capture(model, ids)
    queries, keys, values, shares = (
        rounded(numbers[HEAD]) for numbers in layers[LAYER]
    )
    recorded = {
        "tokens": tokens,
        "queries": queries,
        "keys": keys,
        "values": values,
        "shares": shares,
    }
    (out / "head.json").write_text(json.dumps(recorded) + "\n")


if __name__ == "__main__":
    main()
