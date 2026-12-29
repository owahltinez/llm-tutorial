"""Loads Ministral 3 3B, the model whose outputs the chapters show."""

import torch
import transformers

REVISIONS = {
    "Base": "6f9c4b12a95b139af68670a6713616b757923735",
    "Instruct": "d07744a1b69c36ce86636d90ac03c7ca710d40d4",
}


def load(variant: str = "Base"):
    """Returns the tokenizer and the model, set up to report its attention."""
    name = f"mistralai/Ministral-3-3B-{variant}-2512"
    revision = REVISIONS[variant]
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        name, revision=revision
    )
    model = transformers.Mistral3ForConditionalGeneration.from_pretrained(
        name,
        revision=revision,
        dtype=torch.bfloat16,
        device_map="mps" if torch.backends.mps.is_available() else "cpu",
        attn_implementation="eager",
    )
    return tokenizer, model.eval()
