# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["click", "torch", "transformers>=5"]
# ///
"""Records rows of Ministral 3 3B's embedding table, and who is near whom."""

import base64
import json
import pathlib

import click
import huggingface_hub
from ministral import REVISIONS
import safetensors
import torch
import transformers

MODEL = "mistralai/Ministral-3-3B-Base-2512"
RELATED = ["Monday", "seven", "king", "water", "football", "funny"]
SPLIT = ["banana", "cheese", "potato"]
COMPARED = ["cat", "Cat", "CAT", "dog", "Monday"]
SHARED = "mine"
SENTENCES = ["They worked in the mine.", "That seat is mine."]
NEAREST = 8


def load_table() -> torch.Tensor:
    """Reads only the embedding table, not the whole model."""
    path = huggingface_hub.hf_hub_download(
        MODEL,
        "model-00001-of-00002.safetensors",
        revision=REVISIONS["Base"],
    )
    with safetensors.safe_open(path, "pt") as weights:
        return weights.get_tensor("language_model.model.embed_tokens.weight")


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
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        MODEL, revision=REVISIONS["Base"]
    )
    table = load_table()

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    def row_id(word: str) -> int:
        (token,) = encode(f" {word}")
        return token

    def excerpt(token: int) -> dict:
        return {
            "id": token,
            "piece": tokenizer.convert_ids_to_tokens(token),
            "start": [round(x, 3) for x in table[token, :3].tolist()],
        }

    shared = row_id(SHARED)
    if not all(shared in encode(sentence) for sentence in SENTENCES):
        raise click.ClickException(f"{SHARED} is not one token everywhere")

    nearest = {}
    kept: dict[int, None] = {}
    for word in [*RELATED, *SPLIT, SHARED]:
        token = row_id(word)
        scores, ids = similarities(table, table[token]).topk(NEAREST + 1)
        kept |= dict.fromkeys(ids.tolist())
        nearest[word] = [
            {"piece": piece, "score": round(score, 4)}
            for piece, score in zip(
                tokenizer.convert_ids_to_tokens(ids[1:].tolist()),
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
        "splits": {
            word: tokenizer.convert_ids_to_tokens(encode(f" {word.title()}"))
            for word in SPLIT
        },
        "compared": {
            "pieces": [f"Ġ{word}" for word in COMPARED],
            "rows": pack(table[[row_id(word) for word in COMPARED]].float()),
        },
        "near": {
            "pieces": tokenizer.convert_ids_to_tokens(list(kept)),
            "rows": pack(rows @ axes),
        },
    }
    for name, data in {"rows": recorded, "nearest": nearest}.items():
        (out / f"{name}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
