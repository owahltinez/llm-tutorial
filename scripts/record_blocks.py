# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["accelerate", "click", "torch", "transformers>=5"]
# ///
"""Records how Gemma 4 E2B's guess for the next token changes block by block."""

import json
import pathlib

import click
from gemma import load
import torch

PROMPT = "The chemical symbol for gold is"
ANSWER = " Au"
TOP = 4
# The additions are shown for one block, halfway through.
SHOWN_BLOCK = 18
SHOWN_NUMBERS = 4


@click.command()
@click.argument("out", type=click.Path(path_type=pathlib.Path))
@torch.no_grad()
def main(out: pathlib.Path) -> None:
    """Writes the recorded blocks to OUT."""
    tokenizer, model = load()
    blocks = model.model.layers
    inputs = tokenizer(PROMPT, return_tensors="pt").to(model.device)
    (answer,) = tokenizer.encode(ANSWER, add_special_tokens=False)

    def last_logits() -> torch.Tensor:
        return model(**inputs, use_cache=False).logits[0, -1]

    def read(total: torch.Tensor) -> torch.Tensor:
        """Does what the model does with the total after its last block."""
        cap = model.config.final_logit_softcapping
        return torch.tanh(model.lm_head(model.model.norm(total)) / cap) * cap

    def percents(logits: torch.Tensor) -> torch.Tensor:
        return logits.float().softmax(-1) * 100

    def guesses(logits: torch.Tensor) -> list[dict]:
        top = percents(logits).topk(TOP)
        return [
            {"text": tokenizer.decode([token]), "percent": round(percent, 1)}
            for token, percent in zip(
                top.indices.tolist(), top.values.tolist(), strict=True
            )
        ]

    # Everything below is about the last token, whose guess is the next word.
    befores: list[torch.Tensor] = []
    afters: list[torch.Tensor] = []
    added: dict[str, torch.Tensor] = {}

    def keep_total(_module, args, output) -> None:
        befores.append(args[0][0, -1].clone())
        afters.append(output[0, -1].clone())

    def keep(name: str):
        def hook(_module, _args, output) -> None:
            added[name] = output[0, -1].float()

        return hook

    shown = blocks[SHOWN_BLOCK - 1]
    hooks = [block.register_forward_hook(keep_total) for block in blocks]
    for name, module in {
        "attention": shown.post_attention_layernorm,
        "mlp": shown.post_feedforward_layernorm,
        "extra": shown.post_per_layer_input_norm,
    }.items():
        hooks.append(module.register_forward_hook(keep(name)))
    final = last_logits()
    for hook in hooks:
        hook.remove()
    # Peeking after the last block must give the model's own scores.
    torch.testing.assert_close(read(afters[-1]), final, atol=0.25, rtol=0)

    without = []
    for block in blocks:
        hook = block.register_forward_hook(lambda _module, args, _out: args[0])
        without.append(guesses(last_logits()))
        hook.remove()

    # Every block ends by multiplying the total by one learned number.
    scales = [block.layer_scalar.item() for block in blocks]
    rows = {"before": befores[SHOWN_BLOCK - 1].float(), **added}
    error = (
        sum(rows.values()) * scales[SHOWN_BLOCK - 1]
        - afters[SHOWN_BLOCK - 1].float()
    )
    click.echo(f"largest rounding error of the sum: {error.abs().max():.3f}")

    logits = [read(total) for total in afters]
    recorded = {
        "width": model.config.hidden_size,
        "after": [guesses(x) for x in logits],
        "answer": [round(percents(x)[answer].item(), 1) for x in logits],
        "without": without,
        "sizes": [
            round(total.float().square().mean().sqrt().item(), 2)
            for total in befores
        ],
        "scales": [round(scale, 2) for scale in scales],
        "shown": {
            "block": SHOWN_BLOCK,
            "rows": {
                name: [round(x, 2) for x in row[:SHOWN_NUMBERS].tolist()]
                for name, row in rows.items()
            },
        },
    }
    out.write_text(json.dumps(recorded, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
