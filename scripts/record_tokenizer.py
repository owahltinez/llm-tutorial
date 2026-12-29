# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["click", "huggingface-hub", "mistral-common"]
# ///
"""Records token IDs from Mistral's own tokenizer library."""

import json
import pathlib

import click
import huggingface_hub
from mistral_common.tokens.tokenizers.tekken import Tekkenizer

TEXTS = [
    "Where is the library?",
    "¿Dónde está la biblioteca?",
    "図書館はどこですか？",  # noqa: RUF001
    "        return x",
    "The cat sat",
    "The cat ate my ratatouille",
    "  two  spaces\n\n\tand tabs \n",
    "I'll say it's 12345 o'clock, don't you?",
    "strawberry antidisestablishmentarianism",
    "for (let i = 0; i < 10; i++) { sum += i; }",
    "日本語 🍓👩‍🚀",
]


@click.command()
@click.argument("out", type=click.Path(path_type=pathlib.Path))
def main(out: pathlib.Path) -> None:
    """Writes token IDs for a set of tricky texts to OUT."""
    path = huggingface_hub.hf_hub_download(
        "mistralai/NemoChonk-Nano-95B-A7B-Preview", "tekken.json"
    )
    mistral = Tekkenizer.from_file(path)
    ids = [
        {"text": text, "ids": mistral.encode(text, bos=False, eos=False)}
        for text in TEXTS
    ]
    out.write_text(json.dumps(ids, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
