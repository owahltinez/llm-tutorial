# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["accelerate", "click", "torch", "transformers>=5"]
# ///
"""Records rows of Gemma 4 E2B's embedding table, and who is near whom."""

import base64
import json
import pathlib

import click
from gemma import fetch_weights
from gemma import load_tokenizer
import safetensors
import torch

RELATED = ["Monday", "seven", "king", "water", "football", "funny"]
COMPARED = ["cat", "Cat", "CAT", "dog", "Monday"]
SHARED = "mine"
SENTENCES = ["They worked in the mine.", "That seat is mine."]
NEAREST = 8


def load_table() -> torch.Tensor:
    """Reads only the embedding table, not the whole model."""
    with safetensors.safe_open(fetch_weights(), "pt") as weights:
        return weights.get_tensor("model.embed_tokens.weight")


def similarities(table: torch.Tensor, row: torch.Tensor) -> torch.Tensor:
    """Compares one row with the whole table, in chunks to save memory."""
    return torch.cat(
        [
            torch.cosine_similarity(chunk.float(), row[None].float())
            for chunk in table.split(8192)
        ]
    )


def pack(rows: torch.Tensor) -> str:
    """Rounds rows to whole numbers of 16 bits, as base64."""
    whole = (rows * 32767 / rows.abs().max()).round().to(torch.int16)
    return base64.b64encode(whole.numpy().tobytes()).decode()


@click.command()
@click.argument("out", type=click.Path(path_type=pathlib.Path))
def main(out: pathlib.Path) -> None:
    """Writes rows.json and nearest.json to OUT."""
    tokenizer = load_tokenizer()
    table = load_table()

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    def row_id(word: str) -> int:
        (token,) = encode(f" {word}")
        return token

    def pieces(tokens: list[int]) -> list[str]:
        return [
            piece.replace("▁", " ")
            for piece in tokenizer.convert_ids_to_tokens(tokens)
        ]

    def excerpt(token: int) -> dict:
        return {
            "id": token,
            "piece": pieces([token])[0],
            "start": [round(x, 3) for x in table[token, :3].tolist()],
        }

    shared = row_id(SHARED)
    if not all(shared in encode(sentence) for sentence in SENTENCES):
        raise click.ClickException(f"{SHARED} is not one token everywhere")

    nearest = {}
    kept: dict[int, None] = {}
    for word in [*RELATED, SHARED]:
        token = row_id(word)
        scores, ids = similarities(table, table[token]).topk(NEAREST + 1)
        kept |= dict.fromkeys(ids.tolist())
        nearest[word] = [
            {"piece": piece, "score": round(score, 4)}
            for piece, score in zip(
                pieces(ids[1:].tolist()),
                scores[1:].tolist(),
                strict=True,
            )
        ]

    # A rotation onto the kept rows' own axes shortens them, angles unchanged.
    rows = torch.nn.functional.normalize(table[list(kept)].float())
    axes, _ = torch.linalg.qr(rows.T)

    torch.manual_seed(0)
    pairs = torch.randint(len(table), (2, 20_000))
    random_scores = torch.cosine_similarity(
        table[pairs[0]].float(), table[pairs[1]].float()
    )
    click.echo(f"two random tokens: median {random_scores.median():.2f}")

    cat = row_id("cat")
    recorded = {
        "around": [excerpt(token) for token in range(cat - 2, cat + 3)],
        "shared": excerpt(shared),
        "compared": {
            "pieces": [f" {word}" for word in COMPARED],
            "rows": pack(table[[row_id(word) for word in COMPARED]].float()),
        },
        "near": {
            "pieces": pieces(list(kept)),
            "rows": pack(rows @ axes),
        },
    }
    for name, data in {"rows": recorded, "nearest": nearest}.items():
        (out / f"{name}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
