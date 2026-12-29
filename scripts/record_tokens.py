# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["click", "huggingface-hub", "mistral-common", "tiktoken"]
# ///
"""Records token IDs from Mistral's and OpenAI's own tokenizer libraries."""

import json
import pathlib

import click
import huggingface_hub
from mistral_common.tokens.tokenizers.tekken import Tekkenizer
import tiktoken

COMPARED = {
    "English": "Where is the library?",
    "Spanish": "¿Dónde está la biblioteca?",
    "Japanese": "図書館はどこですか？",  # noqa: RUF001
    "Python": "        return x",
}
TRICKY = [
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
    """Writes comparison.json and mistral-ids.json to OUT."""
    path = huggingface_hub.hf_hub_download(
        "mistralai/NemoChonk-Nano-95B-A7B-Preview", "tekken.json"
    )
    mistral = Tekkenizer.from_file(path)
    gpt2 = tiktoken.get_encoding("gpt2")

    def encode(text: str) -> list[int]:
        return mistral.encode(text, bos=False, eos=False)

    compared = [
        {
            "name": name,
            "text": text,
            "gpt2": len(gpt2.encode(text)),
            "mistral": len(encode(text)),
        }
        for name, text in COMPARED.items()
    ]
    ids = [
        {"text": text, "ids": encode(text)}
        for text in [*COMPARED.values(), *TRICKY]
    ]
    for name, data in {"comparison": compared, "mistral-ids": ids}.items():
        (out / f"{name}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
