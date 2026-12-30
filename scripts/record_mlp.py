# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["accelerate", "click", "torch", "transformers>=5"]
# ///
"""Records what one MLP neuron of Gemma 4 E2B does on a few sentences."""

import json
import pathlib

import click
from gemma import load
import torch

# Counted from 1, like the blocks on the page.
LAYER = 5
NEURON = 4404
FIRING = [
    "The boss was angry with us.",
    "He yelled at them.",
    "He lost his temper.",
    "Her anger faded slowly.",
]
QUIET = [
    "The boss was pleased with us.",
    "She looked at them.",
    "He lost his keys.",
    "The dog barked at them.",
]


def count_weights(model: torch.nn.Module) -> dict[str, int]:
    """Counts the weights by the part of the model they belong to."""
    config = model.config
    # The loader reads this table by the row, so the model doesn't hold it.
    per_layer = config.num_hidden_layers * config.hidden_size_per_layer_input
    counts = {
        "tables": config.vocab_size * per_layer,
        "mlp": 0,
        "attention": 0,
        "rest": 0,
    }
    for name, weights in model.named_parameters():
        if "embed_tokens" in name:
            part = "tables"
        elif ".mlp." in name:
            part = "mlp"
        elif ".self_attn." in name:
            part = "attention"
        else:
            part = "rest"
        counts[part] += weights.numel()
    return counts


@click.command()
@click.argument("out", type=click.Path(path_type=pathlib.Path))
@torch.no_grad()
def main(out: pathlib.Path) -> None:
    """Writes the recorded neuron to OUT."""
    tokenizer, model = load()
    layers = model.model.layers
    mlp = layers[LAYER - 1].mlp
    seen: dict[str, torch.Tensor] = {}
    mlp.gate_proj.register_forward_hook(
        lambda _module, _args, out: seen.update(gate=mlp.act_fn(out[0]))
    )
    mlp.up_proj.register_forward_hook(
        lambda _module, _args, out: seen.update(value=out[0])
    )

    def fire(text: str) -> list[dict]:
        """Returns what the neuron works out for each token of TEXT."""
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        model.model(**inputs)
        tokens = [
            {
                "text": tokenizer.decode([token]),
                "gate": round(gate, 2),
                "value": round(value, 2),
            }
            for token, gate, value in zip(
                inputs.input_ids[0].tolist(),
                seen["gate"][:, NEURON].tolist(),
                seen["value"][:, NEURON].tolist(),
                strict=True,
            )
        ]
        # The first token only marks where the text starts.
        return tokens[1:]

    recorded = {
        "layer": LAYER,
        "width": model.config.hidden_size,
        "neurons": [layer.mlp.gate_proj.out_features for layer in layers],
        "weights": count_weights(model),
        "firing": [fire(text) for text in FIRING],
        "quiet": [fire(text) for text in QUIET],
    }
    out.write_text(json.dumps(recorded, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
