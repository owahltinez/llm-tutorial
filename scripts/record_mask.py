# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["accelerate", "click", "httpx", "torch", "transformers>=5.27"]
# ///
"""Records what models do without the mask or without positions."""

import json
import pathlib

import click
from gemma import load
from record_attention import capture
from record_attention import encode
from record_attention import rounded
from record_cache import read_book
import torch
from torch import nn
from torch.nn import functional

CAPITAL = "The capital of France is"
BITES = ["The dog bit the man.", "The man bit the dog."]
TRIANGLE_LAYER, TRIANGLE_HEAD = 3, 4
# Positions can only be removed cleanly in the first layer.
ORDER_HEAD = 1
# This pair of numbers turns by about 10 degrees per token.
TURNING_PAIR = 24
PASSAGES, PASSAGE_TOKENS = 500, 64
WINDOW, WIDTH, STEPS = 64, 128, 3000
OPENING = "Alice was "


class LetterModel(nn.Module):
    """A tiny model that guesses the next letter, with or without a mask."""

    def __init__(self, letters: int, masked: bool):
        """Creates a model for text made of LETTERS different characters."""
        super().__init__()
        self._masked = masked
        self._letters = nn.Embedding(letters, WIDTH)
        self._places = nn.Embedding(WINDOW, WIDTH)
        layer = nn.TransformerEncoderLayer(
            WIDTH, 4, 4 * WIDTH, 0, "gelu", batch_first=True, norm_first=True
        )
        self._layers = nn.TransformerEncoder(
            layer, 3, enable_nested_tensor=False
        )
        self._scores = nn.Linear(WIDTH, letters)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Returns the scores for the letter after each position."""
        size = ids.shape[1]
        places = self._places(torch.arange(size, device=ids.device))
        mask = None
        if self._masked:
            mask = nn.Transformer.generate_square_subsequent_mask(
                size, device=ids.device
            )
        return self._scores(self._layers(self._letters(ids) + places, mask))


def sample(data: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns random windows of text and the letter after each position."""
    starts = torch.randint(len(data) - WINDOW, (count,)).tolist()
    windows = torch.stack([data[i : i + WINDOW + 1] for i in starts])
    return windows[:, :-1], windows[:, 1:]


def train_letters(text: str, masked: bool) -> dict:
    """Trains a tiny model, then tests it on the last tenth of the text."""
    letters = sorted(set(text))
    data = torch.tensor([letters.index(letter) for letter in text]).to("mps")
    cut = len(data) * 9 // 10
    torch.manual_seed(0)
    model = LetterModel(len(letters), masked).to("mps")
    optimizer = torch.optim.AdamW(model.parameters(), 1e-3)
    for _ in range(STEPS):
        ids, answers = sample(data[:cut], 64)
        loss = functional.cross_entropy(model(ids).mT, answers)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        ids, answers = sample(data[cut:], 512)
        together = model(ids).argmax(-1) == answers
        one_by_one = [
            model(ids[:, : i + 1])[:, -1].argmax(-1) == answers[:, i]
            for i in range(WINDOW)
        ]
        written = [letters.index(letter) for letter in OPENING]
        while len(written) < WINDOW:
            scores = model(torch.tensor([written], device="mps"))
            written.append(scores[0, -1].argmax().item())
    return {
        "together": round(together.float().mean().item(), 3),
        "oneByOne": round(torch.stack(one_by_one).float().mean().item(), 3),
        "text": "".join(letters[i] for i in written),
    }


def last_guesses(model, ids: torch.Tensor, masked: bool) -> torch.Tensor:
    """Returns the chances of the token after each text."""
    options = {}
    if not masked:
        count, size = ids.shape
        nothing = torch.zeros(
            count, 1, size, size, dtype=model.dtype, device=model.device
        )
        kinds = set(model.config.layer_types)
        options = {"attention_mask": dict.fromkeys(kinds, nothing)}
    with torch.no_grad():
        logits = model(input_ids=ids, logits_to_keep=1, **options).logits
    return logits[:, -1].float().softmax(-1)


def count_right(tokenizer, model, book: str, masked: bool) -> int:
    """Counts passages whose next token the model guesses right."""
    ids = tokenizer(book, return_tensors="pt", add_special_tokens=False)
    size = PASSAGE_TOKENS + 1
    passages = ids.input_ids[0, : PASSAGES * size].view(PASSAGES, size)
    start = torch.full((PASSAGES, 1), tokenizer.bos_token_id)
    passages = torch.cat([start, passages], 1).to(model.device)
    return sum(
        (last_guesses(model, batch[:, :-1], masked).argmax(-1) == batch[:, -1])
        .sum()
        .item()
        for batch in passages.split(20)
    )


@click.command()
@click.argument("out", type=click.Path(path_type=pathlib.Path))
def main(out: pathlib.Path) -> None:
    """Writes mask.json to OUT."""
    # The underscores mark italics.
    book = " ".join(read_book().replace("_", "").split())
    tiny = {
        name: train_letters(book, masked)
        for name, masked in (("masked", True), ("open", False))
    }
    tokenizer, model = load()
    ids, tokens = encode(tokenizer, model, CAPITAL)
    queries, keys, *_ = capture(model, ids)[1][TRIANGLE_LAYER]
    turns = model.model.rotary_emb.sliding_attention_inv_freq
    recorded = {
        "tiny": tiny,
        "triangle": {
            "tokens": tokens,
            "scores": rounded(queries[TRIANGLE_HEAD] @ keys[TRIANGLE_HEAD].T),
        },
        "passages": {
            "total": PASSAGES,
            "tokens": PASSAGE_TOKENS,
            "masked": count_right(tokenizer, model, book, True),
            "open": count_right(tokenizer, model, book, False),
        },
        "order": [],
        "turn": turns[TURNING_PAIR].item(),
    }
    for text in BITES:
        ids, tokens = encode(tokenizer, model, text)
        reading = {"tokens": tokens}
        for name, turned in (("plain", False), ("turned", True)):
            queries, keys, *_ = capture(model, ids, turned)[1][0]
            reading[name] = rounded(keys[ORDER_HEAD] @ queries[ORDER_HEAD][-1])
        recorded["order"].append(reading)
    (out / "mask.json").write_text(json.dumps(recorded) + "\n")


if __name__ == "__main__":
    main()
