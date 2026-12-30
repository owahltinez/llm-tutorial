# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["accelerate", "click", "torch", "transformers>=5"]
# ///
"""Records Gemma 4 E2B's answers before and after it became an assistant."""

import json
import pathlib

import click
from gemma import load
from gemma import load_tokenizer
import torch

OUT = pathlib.Path(__file__).parent.parent / "src" / "assistant"
QUESTIONS = [
    "What is the capital of Australia?",
    "How do I boil an egg?",
    "What should I cook for dinner tonight?",
]
PREFERENCE = "Tell me a joke about cats."
CINEMA = (
    "A cinema has {} rows with 15 seats each. 47 seats are taken. "
    "How many are free?"
)
AT_ONCE = " Reply with only the number."
TRIES = 16


class Recorder:
    """Runs prompts through one version of the model."""

    def __init__(self, variant: str) -> None:
        """Loads the base model, or the chat one with "-it"."""
        self.tokenizer, self.model = load(variant)
        self.chat_tokenizer = load_tokenizer("-it")

    def format_chat(self, question: str, *, think: bool = False) -> str:
        """Puts the chat model's tags around a question."""
        return self.chat_tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=think,
        )

    def encode(self, text: str) -> torch.Tensor:
        """Returns token ids, adding the start token only if it's missing."""
        return self.tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=not text.startswith("<bos>"),
        ).input_ids.to(self.model.device)

    @torch.no_grad()
    def write(self, text: str, length: int, tries: int = 0) -> list[str]:
        """Continues `text` with the likeliest tokens, or samples `tries`."""
        torch.manual_seed(0)
        ids = self.encode(text)
        sampling = (
            {"do_sample": True, "num_return_sequences": tries}
            if tries
            else {"do_sample": False}
        )
        output = self.model.generate(ids, max_new_tokens=length, **sampling)
        return [
            self.tokenizer.decode(row[ids.shape[1] :]).replace("<pad>", "")
            for row in output
        ]

    @torch.no_grad()
    def guess(self, text: str) -> list[dict]:
        """Returns the three likeliest next tokens."""
        logits = self.model(self.encode(text)).logits[0, -1].float()
        chances = logits.softmax(-1).topk(3)
        return [
            {"text": self.tokenizer.decode([token]), "chance": round(chance, 4)}
            for chance, token in zip(
                chances.values.tolist(), chances.indices.tolist(), strict=True
            )
        ]


def final_answer(text: str) -> str | None:
    """Returns what follows any thinking, or None if it was cut off."""
    if not text.endswith("<turn|>"):
        return None
    return text.removesuffix("<turn|>").split("<channel|>")[-1].strip()


def record_sum(recorder: Recorder, rows: int, *, think: bool) -> dict:
    """Records many tries at one sum, with an example of the full text."""
    question = CINEMA.format(rows)
    prompt = recorder.format_chat(question + AT_ONCE, think=think)
    tries = recorder.write(prompt, 700 if think else 12, TRIES)
    return {
        "question": question,
        "right": str(rows * 15 - 47),
        "answers": [final_answer(text) for text in tries],
        "example": tries[0],
    }


@click.command()
@click.argument("version", type=click.Choice(["base", "chat"]))
def main(version: str) -> None:
    """Records one VERSION of the model."""
    recorder = Recorder("-it" if version == "chat" else "")
    recorded = {
        "questions": [
            {
                "question": question,
                "plain": recorder.write(question, 40)[0],
                "chat": recorder.write(recorder.format_chat(question), 40)[0],
                "guesses": recorder.guess(recorder.format_chat(question)),
            }
            for question in QUESTIONS
        ]
    }
    if version == "chat":
        prompt = recorder.format_chat(PREFERENCE)
        recorded |= {
            "prompt": recorder.format_chat(QUESTIONS[0]),
            "preference": {
                "question": PREFERENCE,
                "answers": recorder.write(prompt, 70, 2),
            },
            "easy": record_sum(recorder, 10, think=False),
            "atOnce": record_sum(recorder, 12, think=False),
            "thinking": record_sum(recorder, 12, think=True),
        }
    (OUT / f"{version}.json").write_text(
        json.dumps(recorded, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
