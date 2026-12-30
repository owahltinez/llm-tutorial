# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["accelerate", "click", "torch", "transformers>=5.27"]
# ///
"""Records where different attention heads look."""

import json
import pathlib

import click
from gemma import load
from record_attention import capture
from record_attention import encode
from record_attention import rounded
from record_attention import SENTENCE
import torch

COLORS = "red green blue yellow. red green blue yellow."
# The clearest heads among the layers that make their own keys and values.
EXAMPLES = {
    "previous": ("The cat sat on the mat. The dog sat on the rug.", 0, 1),
    "repeated": (COLORS, 4, 7),
    "next": (COLORS, 4, 0),
    "wide": (SENTENCE.replace("tired", "wide"), 11, 5),
}


@click.command()
@click.argument("out", type=click.Path(path_type=pathlib.Path))
def main(out: pathlib.Path) -> None:
    """Writes heads.json to OUT."""
    tokenizer, model = load()
    ids, tokens = encode(tokenizer, model, SENTENCE)
    _, layers = capture(model, ids)
    shares = torch.stack([layer[3] for layer in layers])[
        :, :, tokens.index(" it")
    ]
    recorded = {
        "width": model.config.hidden_size,
        "listLength": layers[0][2].shape[-1],
        "toAnimal": rounded(shares[..., tokens.index(" animal")]),
        "toStart": rounded(shares[..., 0]),
        "examples": {},
    }
    for name, (text, layer, head) in EXAMPLES.items():
        ids, tokens = encode(tokenizer, model, text)
        _, layers = capture(model, ids)
        recorded["examples"][name] = {
            "tokens": tokens,
            "shares": rounded(layers[layer][3][head]),
        }
    (out / "heads.json").write_text(json.dumps(recorded) + "\n")


if __name__ == "__main__":
    main()
