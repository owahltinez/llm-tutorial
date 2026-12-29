# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "click",
#   "gguf",
#   "torch",
#   "transformers>=5.12,<5.16",
# ]
# ///
"""Records a looped model's guesses and a running-memory model's recall."""

import json
import pathlib
import random
from typing import Any
import urllib.request

import click
import gguf
import huggingface_hub
import torch
from torch.nn import functional
import transformers

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
STORY = "https://www.gutenberg.org/cache/epub/11/pg11.txt"
SENTENCE = "The animal didn't cross the street because it was too"
SUMS = 200
DISTANCES = [16, 64, 256, 1024]
STORY_SAMPLES = 4
NAMES = [
    "Rosie",
    "Oscar",
    "Bruno",
    "Bella",
    "Max",
    "Toby",
    "Ruby",
    "Leo",
    "Luna",
    "Milo",
    "Coco",
    "Daisy",
    "Jack",
    "Molly",
    "Sam",
    "Charlie",
    "Buddy",
    "Rocky",
    "Lucy",
    "Oliver",
    "Henry",
    "Felix",
    "Simon",
    "Emma",
    "Peter",
    "Sophie",
    "Arthur",
    "Hugo",
    "Frank",
]


class Ouro:
    """Ouro 1.4B, from an 8-bit copy because the original is a 2.9 GB file."""

    heads, head_size, layers, loops = 16, 128, 24, 4

    def __init__(self) -> None:
        """Downloads the model and converts its weights."""
        path = huggingface_hub.hf_hub_download(
            "BrandeisPatrick/Ouro-1.4B-GGUF",
            "Ouro-1.4B-Q8_0.gguf",
            revision="7f177b067b0bfd2db2b777c0005120b24a9b7f3c",
        )
        self.tokenizer = transformers.PreTrainedTokenizerFast(
            tokenizer_file=huggingface_hub.hf_hub_download(
                "ByteDance/Ouro-1.4B",
                "tokenizer.json",
                revision="574fa66cb8bf5abdc979642d01cf2b79b16bfab1",
            )
        )
        self.weights = {}
        for tensor in gguf.GGUFReader(path).tensors:
            values = gguf.quants.dequantize(tensor.data, tensor.tensor_type)
            weight = torch.from_numpy(values.copy())
            # GGUF files reorder these two for their own rotary positions.
            if "attn_q" in tensor.name or "attn_k" in tensor.name:
                shape = (self.heads, self.head_size // 2, 2, -1)
                weight = weight.view(shape).transpose(1, 2).reshape(2048, 2048)
            self.weights[tensor.name] = weight.to(DEVICE, torch.bfloat16)

    def _norm(self, x: torch.Tensor, name: str) -> torch.Tensor:
        scale = self.weights[f"{name}.weight"]
        return functional.rms_norm(
            x.float(), x.shape[-1:], scale.float(), 1e-6
        ).to(x.dtype)

    def _linear(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return functional.linear(x, self.weights[f"{name}.weight"])

    def _layer(self, x: torch.Tensor, name: str, cos, sin) -> torch.Tensor:
        def rotate(part: torch.Tensor) -> torch.Tensor:
            left, right = part.chunk(2, -1)
            return part * cos + torch.cat((-right, left), -1) * sin

        normed = self._norm(x, f"{name}.attn_norm")
        query, key, value = (
            self._linear(normed, f"{name}.attn_{part}")
            .unflatten(-1, (self.heads, self.head_size))
            .transpose(1, 2)
            for part in "qkv"
        )
        found = functional.scaled_dot_product_attention(
            rotate(query), rotate(key), value, is_causal=True
        )
        found = self._linear(
            found.transpose(1, 2).flatten(2), f"{name}.attn_output"
        )
        x = x + self._norm(found, f"{name}.post_attention_norm")
        normed = self._norm(x, f"{name}.ffn_norm")
        gate = functional.silu(self._linear(normed, f"{name}.ffn_gate"))
        thought = self._linear(
            gate * self._linear(normed, f"{name}.ffn_up"), f"{name}.ffn_down"
        )
        return x + self._norm(thought, f"{name}.post_ffw_norm")

    def guesses(self, ids: list[list[int]]) -> list[torch.Tensor]:
        """Returns the chances of every next token, after each loop."""
        tokens = torch.tensor(ids, device=DEVICE)
        steps = torch.arange(0, self.head_size, 2, device=DEVICE)
        angles = torch.outer(
            torch.arange(tokens.shape[1], device=DEVICE).float(),
            1e6 ** (-steps / self.head_size),
        ).repeat(1, 2)
        x = functional.embedding(tokens, self.weights["token_embd.weight"])
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        chances = []
        for _ in range(self.loops):
            for layer in range(self.layers):
                x = self._layer(x, f"blk.{layer}", cos, sin)
            x = self._norm(x, "output_norm")
            logits = self._linear(x, "output").float()
            chances.append(logits.softmax(-1).cpu())
        return chances


def record_sentence(ouro: Ouro) -> list[dict]:
    """Follows every word that was in the top three after some loop."""
    ids = ouro.tokenizer.encode(SENTENCE)
    chances = [loop[0, -1] for loop in ouro.guesses([ids])]
    top = {word for loop in chances for word in loop.topk(3).indices.tolist()}
    words = [
        {
            "text": ouro.tokenizer.decode([word]),
            "chances": [round(loop[word].item(), 4) for loop in chances],
        }
        for word in top
    ]
    return sorted(words, key=lambda word: -word["chances"][-1])


def record_sums(ouro: Ouro, rng: random.Random) -> list[float]:
    """Counts how many sums of five numbers are right after each loop."""

    def sum_text() -> tuple[str, str]:
        numbers = [rng.randint(1, 9) for _ in range(5)]
        return " + ".join(map(str, numbers)) + " =", f" {sum(numbers)}"

    right = [0] * ouro.loops
    for _ in range(SUMS):
        examples = "\n".join("".join(sum_text()) for _ in range(3))
        question, answer = sum_text()
        prompt = ouro.tokenizer.encode(f"{examples}\n{question}")
        full = ouro.tokenizer.encode(f"{examples}\n{question}{answer}")
        for loop, chances in enumerate(ouro.guesses([full])):
            guess = chances[0, len(prompt) - 1 : -1].argmax(-1).tolist()
            right[loop] += guess == full[len(prompt) :]
    return [count / SUMS for count in right]


def record_memory(rng: random.Random) -> dict:
    """Tests recall with and without look-back, and measures both memories."""
    name = "allenai/olmicro-275m-base"
    revision = "04437a6ce781aa9fbd3063f74d372cf7e1999c06"
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        name, revision=revision, trust_remote_code=True
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        name, revision=revision, trust_remote_code=True, dtype=torch.bfloat16
    )
    model = model.to(DEVICE).eval()
    with urllib.request.urlopen(STORY) as response:
        book = response.read().decode()
    story = tokenizer.encode(" ".join(book.split("CHAPTER I.")[2].split()))
    facts = [tokenizer.encode(f"My dog's name is {dog}.\n\n") for dog in NAMES]
    question = tokenizer.encode("\n\nMy dog's name is")
    answers = torch.tensor([tokenizer.encode(f" {dog}")[0] for dog in NAMES])

    def recall(distance: int, look_back: bool) -> tuple[int, Any]:
        cache = model(
            torch.tensor(facts, device=DEVICE), use_cache=True
        ).past_key_values
        if not look_back:
            for layer in cache.transformer_layers:
                cache.key_cache[layer] = cache.key_cache[layer][:, :, :0]
                cache.value_cache[layer] = cache.value_cache[layer][:, :, :0]
        rest = []
        for _ in NAMES:
            start = rng.randrange(len(story) - distance)
            rest.append(story[start : start + distance] + question)
        logits = model(
            torch.tensor(rest, device=DEVICE),
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        ).logits[:, -1]
        return (logits.argmax(-1).cpu() == answers).sum().item(), cache

    trials = STORY_SAMPLES * len(NAMES)

    def share(distance: int, look_back: bool) -> float:
        runs = [recall(distance, look_back)[0] for _ in range(STORY_SAMPLES)]
        return sum(runs) / trials

    rows = [
        {
            "distance": distance,
            "normal": share(distance, look_back=True),
            "summaryOnly": share(distance, look_back=False),
        }
        for distance in DISTANCES
    ]

    def size(*tensors: torch.Tensor) -> int:
        return sum(t.element_size() * t[0].numel() for t in tensors)

    _, full = recall(DISTANCES[0], look_back=True)
    look_back_layer = full.transformer_layers[0]
    kept = full.key_cache[look_back_layer], full.value_cache[look_back_layer]
    summary_layer = full.last_linear_layer
    states = [full.recurrent_states, full.conv_states_q]
    states += [full.conv_states_k, full.conv_states_v]
    return {
        "recall": rows,
        "trials": trials,
        "bytesPerToken": size(*kept) / kept[0].shape[2],
        "summaryBytes": size(*(state[summary_layer] for state in states)),
        "context": model.config.max_position_embeddings,
    }


def record_mistral() -> list[bool]:
    """Lists which of Mistral 5 Nano's token-mixing layers look back."""
    path = huggingface_hub.hf_hub_download(
        "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "params.json",
        revision="001e8a39c5a0559a4da5683056bcc5547f0a2a18",
    )
    pattern = json.loads(pathlib.Path(path).read_text())["hybrid_layer_pattern"]
    # M is running memory and * is look-back; E and - are MLPs.
    return [symbol == "*" for symbol in pattern if symbol in "M*"]


@click.command()
@click.argument("out", type=click.Path(path_type=pathlib.Path))
@torch.no_grad()
def main(out: pathlib.Path) -> None:
    """Writes recorded.json to OUT."""
    rng = random.Random(0)
    ouro = Ouro()
    words, sums = record_sentence(ouro), record_sums(ouro, rng)
    del ouro
    recorded = {
        "words": words,
        "sums": sums,
        "memory": record_memory(rng),
        "mistralLooksBack": record_mistral(),
    }
    (out / "recorded.json").write_text(json.dumps(recorded, indent=2) + "\n")


if __name__ == "__main__":
    main()
