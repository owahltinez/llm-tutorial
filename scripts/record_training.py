# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "accelerate",
#   "click",
#   "safetensors",
#   "torch",
#   "transformers>=5.12,<5.16",
# ]
# ///
"""Records what Olmicro 275M writes at different points in its training."""

import json
import pathlib
import tempfile

import click
import huggingface_hub
import safetensors.torch
import torch
import transformers

MODEL = "allenai/olmicro-275m-base"
# Only the code at this revision ever runs; other checkpoints add just weights.
CODE = "04437a6ce781aa9fbd3063f74d372cf7e1999c06"
CHECKPOINTS = [
    "stage1-step0000000",
    "stage1-step0001000",
    "stage1-step0002000",
    "stage1-step0005000",
    "stage1-step0010000",
    "stage1-step0040000",
    "stage1-step0161186",
]
TOKENS_PER_STEP = 2_621_440
PROMPTS = ["The capital of France is", "Bread is made from"]
LESSON = "The animal didn't cross the street because it was too tired."


def load_checkpoint(model: torch.nn.Module, commit: str) -> None:
    """Swaps in a checkpoint's weights, deleting the download afterwards."""
    with tempfile.TemporaryDirectory() as folder:
        path = huggingface_hub.hf_hub_download(
            MODEL, "model.safetensors", revision=commit, local_dir=folder
        )
        model.load_state_dict(safetensors.torch.load_file(path))


@torch.no_grad()
def write(tokenizer, model, prompt: str) -> dict:
    """Returns the likeliest next tokens and the likeliest continuation."""
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    chances = model(ids).logits[0, -1].softmax(-1).topk(3)
    output = model.generate(ids, max_new_tokens=20, do_sample=False)
    return {
        "prompt": prompt,
        "next": [
            {"text": tokenizer.decode([token]), "chance": round(chance, 4)}
            for chance, token in zip(
                chances.values.tolist(), chances.indices.tolist(), strict=True
            )
        ],
        "continuation": tokenizer.decode(output[0, ids.shape[1] :]),
    }


@torch.no_grad()
def grade(tokenizer, model, text: str) -> list[dict]:
    """Returns the chance given to each token of `text` after the first."""
    ids = tokenizer(text, return_tensors="pt").input_ids
    chances = model(ids).logits[0, :-1].softmax(-1)
    return [
        {
            "text": tokenizer.decode([token]),
            "chance": float(f"{row[token]:.3g}"),
        }
        for token, row in zip(ids[0, 1:].tolist(), chances, strict=True)
    ]


@click.command()
@click.argument("out", type=click.Path(path_type=pathlib.Path))
def main(out: pathlib.Path) -> None:
    """Writes checkpoints.json to OUT, resuming if it is incomplete."""
    path = out / "checkpoints.json"
    recorded = json.loads(path.read_text()) if path.exists() else []
    done = {entry["name"] for entry in recorded}
    branches = huggingface_hub.list_repo_refs(MODEL).branches
    commits = {branch.name: branch.target_commit for branch in branches}
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        MODEL, revision=CODE, trust_remote_code=True
    )
    config = transformers.AutoConfig.from_pretrained(
        MODEL, revision=CODE, trust_remote_code=True
    )
    model = transformers.AutoModelForCausalLM.from_config(
        config, trust_remote_code=True, code_revision=CODE, dtype=torch.float32
    ).eval()
    for name in CHECKPOINTS:
        if name in done:
            continue
        load_checkpoint(model, commits[name])
        step = int(name.split("step")[1])
        recorded.append(
            {
                "name": name,
                "commit": commits[name],
                "tokens": step * TOKENS_PER_STEP,
                "lesson": grade(tokenizer, model, LESSON),
                "outputs": [write(tokenizer, model, p) for p in PROMPTS],
            }
        )
        path.write_text(
            json.dumps(recorded, ensure_ascii=False, indent=2) + "\n"
        )
        click.echo(f"{name} {recorded[-1]['outputs']}")


if __name__ == "__main__":
    main()
