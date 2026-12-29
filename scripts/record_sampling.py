# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["accelerate", "click", "torch", "transformers>=5.27"]
# ///
"""Records Gemma 4 E2B's scores for the next token, and texts it writes."""

import collections
import json
import pathlib

import click
from gemma import load
import torch
import transformers

PROMPT = "My favorite food is"
KEPT_WORDS = 5000
SETTINGS = [(0.5, 1.0), (1.0, 1.0), (1.5, 1.0), (1.0, 0.9)]


def rank(scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns the scores from high to low, and the token IDs in that order."""
    return scores.sort(descending=True, stable=True)


def keep_top(chances: torch.Tensor, top_p: float) -> int:
    """Counts the likeliest tokens needed to reach TOP_P."""
    return int((chances.cumsum(0) < top_p).sum()) + 1


class Writer:
    """Continues a text one token at a time."""

    def __init__(self) -> None:
        """Loads the model."""
        self.tokenizer, self.model = load()

    def decode(self, token: int) -> str:
        """Returns the text of one token."""
        return self.tokenizer.decode([token])

    @torch.no_grad()
    def write(self, choose, count: int):
        """Yields the scores and the token that CHOOSE picked from them."""
        ids = self.tokenizer(PROMPT, return_tensors="pt").input_ids
        cache = transformers.DynamicCache(config=self.model.config)
        for _ in range(count):
            output = self.model(
                input_ids=ids.to(self.model.device), cache=cache, use_cache=True
            )
            scores = output.logits[0, -1].cpu().double()
            token = choose(scores)
            yield scores, token
            ids = torch.tensor([[token]])

    def sample(self, temperature: float, top_p: float, count: int) -> str:
        """Writes a text by picking tokens at random."""
        generator = torch.Generator().manual_seed(0)

        def choose(scores: torch.Tensor) -> int:
            ranked, ids = rank(scores)
            chances = (ranked / temperature).softmax(0)
            kept = chances[: keep_top(chances, top_p)]
            return int(ids[torch.multinomial(kept, 1, generator=generator)])

        tokens = [token for _, token in self.write(choose, count)]
        return self.tokenizer.decode(tokens)


@click.command()
@click.argument("out", type=click.Path(path_type=pathlib.Path))
def main(out: pathlib.Path) -> None:
    """Writes scores.json, runs.json and expected.json to OUT."""
    writer = Writer()
    greedy = list(writer.write(lambda scores: int(rank(scores)[1][0]), 90))

    ranked, ids = rank(greedy[0][0])
    # The model works in bfloat16, so many tokens share the exact same score.
    counts = collections.Counter(ranked.tolist())
    scores = {
        "prompt": PROMPT,
        "words": [writer.decode(i) for i in ids[:KEPT_WORDS].tolist()],
        "lowest": writer.decode(int(ids[-1])),
        "counts": sorted(counts.items(), reverse=True),
    }

    steps = []
    for step_scores, token in greedy:
        chances, ids = rank(step_scores.softmax(0))
        top = zip(ids[:3].tolist(), chances[:3].tolist(), strict=True)
        steps.append(
            {
                "word": writer.decode(token),
                "top": [
                    {"word": writer.decode(i), "chance": round(chance, 4)}
                    for i, chance in top
                ],
            }
        )
    samples = [
        {
            "temperature": temperature,
            "topP": top_p,
            "text": writer.sample(temperature, top_p, 50),
        }
        for temperature, top_p in SETTINGS
    ]

    expected = []
    for temperature in (0.2, 0.5, 1.0, 1.5, 2.0):
        chances = (ranked / temperature).softmax(0)
        expected.append(
            {
                "temperature": temperature,
                "top": chances[:8].tolist(),
                "rest": float(chances[8:].sum()),
                "kept": {str(p): keep_top(chances, p) for p in (0.5, 0.9)},
            }
        )

    runs = {"greedy": steps, "samples": samples}
    for name, data, indent in (
        ("scores", scores, None),
        ("runs", runs, 2),
        ("expected", expected, 2),
    ):
        (out / f"{name}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=indent) + "\n"
        )


if __name__ == "__main__":
    main()
