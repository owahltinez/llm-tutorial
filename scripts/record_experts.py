# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "click",
#   "httpx",
#   "mistral-common",
#   "torch",
#   "transformers @ https://github.com/huggingface/transformers/archive/793e698992c59d7ccf369ae999b24f2d3244f957.tar.gz",
# ]
# ///
"""Records which experts Mistral 5 Nano picks, without downloading the model.

Runs one layer at a time with the layer code from transformers pull request
52217, and fetches only the weights that layer needs, straight into memory.
"""

import concurrent.futures
import json
import math
import pathlib
import time
from typing import Any

import click
import httpx
from huggingface_hub import hf_hub_download
from mistral_common.tokens.tokenizers.tekken import Tekkenizer
import torch
from transformers.integrations.finegrained_fp8 import Fp8Dequantize
from transformers.masking_utils import create_compression_mask
from transformers.models.mistral5_nemochonk import (
    convert_mistral5_nemochonk_to_hf as converter,
)
from transformers.models.mistral5_nemochonk import (
    modeling_mistral5_nemochonk as modeling,
)

REVISION = "001e8a39c5a0559a4da5683056bcc5547f0a2a18"
PIECE = 8_000_000
SENTENCES = [
    "The capital of France is",
    "La capitale de la France est",
    "She sat on the river bank.",
    "He robbed the bank.",
    "Fry the onion in butter.",
    "Melt the butter in a pan.",
]
# Only the first sentence goes past this many blocks, to limit the download.
ALL_SENTENCES_UNTIL = 12
VOCABULARY_READ = 40_000


class RemoteWeights:
    """Reads single tensors out of the published files."""

    def __init__(self, layout: dict):
        """Finds where each file's data starts."""
        self.tensors = {tensor["name"]: tensor for tensor in layout["tensors"]}
        self.client = httpx.Client(timeout=60)
        self.pool = concurrent.futures.ThreadPoolExecutor(32)
        self.bytes_read = 0
        self.files = {}
        for shard in layout["shards"]:
            url = (
                f"https://huggingface.co/{converter.REPO_ID}"
                f"/resolve/{REVISION}/{shard['file']}"
            )
            header = self.client.get(
                url, headers={"Range": "bytes=0-7"}, follow_redirects=True
            )
            header.raise_for_status()
            data_start = 8 + int.from_bytes(header.content, "little")
            self.files[shard["file"]] = (str(header.url), data_start)

    def _fetch(self, file: str, start: int, end: int) -> bytes:
        url, data_start = self.files[file]
        span = f"bytes={data_start + start}-{data_start + end - 1}"
        for attempt in range(4):
            try:
                response = self.client.get(url, headers={"Range": span})
                response.raise_for_status()
                if len(response.content) == end - start:
                    self.bytes_read += end - start
                    return response.content
            except httpx.TransportError:
                pass
            time.sleep(2**attempt)
        raise OSError(f"could not read {span} of {file}")

    def rows(self, name: str, first: int, last: int) -> torch.Tensor:
        """Returns rows `first` up to `last` of a tensor."""
        tensor = self.tensors[name]
        start, end = tensor["data_offsets"]
        size = (end - start) // tensor["shape"][0]
        start, end = start + first * size, start + last * size
        pieces = self.pool.map(
            lambda at: self._fetch(tensor["file"], at, min(at + PIECE, end)),
            range(start, end, PIECE),
        )
        data = bytearray(b"".join(pieces))
        values = torch.frombuffer(data, dtype=converter.DTYPES[tensor["dtype"]])
        return values.reshape(-1, *tensor["shape"][1:])

    def read(self, name: str) -> torch.Tensor:
        """Returns a whole tensor."""
        return self.rows(name, 0, self.tensors[name]["shape"][0])


class PickedExperts:
    """Stands in for the stacked expert weights, holding only what's used."""

    def __init__(self, weights: RemoteWeights, names: list, scales: list):
        """Takes the names of each expert's weight and scale tensors."""
        self.weights, self.names, self.scales = weights, names, scales
        self.packed = {}

    def fetch(self, experts: set[int]) -> None:
        """Starts reading the experts that aren't here yet."""
        for expert in sorted(experts - self.packed.keys()):
            names = self.names[expert], self.scales[expert]
            self.packed[expert] = [
                self.weights.pool.submit(self._read_small, name)
                for name in names
            ]

    def _read_small(self, name: str) -> torch.Tensor:
        tensor = self.weights.tensors[name]
        data = self.weights._fetch(tensor["file"], *tensor["data_offsets"])
        values = torch.frombuffer(bytearray(data), dtype=torch.uint8)
        return values.reshape(tensor["shape"])

    def __getitem__(self, expert: torch.Tensor) -> torch.Tensor:
        """Returns one expert's weights, unpacked from 4 bits."""
        weight, scale = (part.result() for part in self.packed[int(expert)])
        return Fp8Dequantize(None)._dequantize_one(
            weight.view(torch.int8), scale, torch.float32
        )


def convert(item, weights: RemoteWeights, params: dict) -> torch.Tensor:
    """Turns published tensors into the one the layer code expects."""
    values = converter.execute(item, weights.read, params, "cpu")
    if item.operation != "fp8":
        return values[0].float()
    weight, scale = values
    blocks = weight.float().unflatten(1, (scale.shape[1], -1))
    return (blocks * scale.float().unsqueeze(-1)).flatten(1)


def load_block(config, index: int, plan: list, weights, params):
    """Returns one block, with experts that are fetched when first used."""
    prefix = f"{converter.TEXT_PREFIX}layers.{index}."
    items = {
        item.targets[0].removeprefix(prefix): item
        for item in plan
        if item.targets[0].startswith(prefix)
    }
    with torch.device("meta"):
        block = modeling.Mistral5NemochonkTextDecoderLayer(config, index)
    experts = []
    for name in ("mlp.experts.up_proj", "mlp.experts.down_proj"):
        if name in items:
            sources = items.pop(name).sources
            scales = items.pop(f"{name}_scale_inv").sources
            picked = PickedExperts(weights, sources, scales)
            delattr(block.mlp.experts, name.split(".")[-1])
            setattr(block.mlp.experts, name.split(".")[-1], picked)
            experts.append(picked)
    state = {
        name: convert(item, weights, params) for name, item in items.items()
    }
    block.load_state_dict(state, assign=True)
    return block.eval(), experts


def run_block(block, experts: list, config, streams: torch.Tensor):
    """Runs a block, returning its output and what its router picked."""
    picks = []

    def note_picks(_module, _inputs, output):
        _, shares, chosen = output
        for part in experts:
            part.fetch(set(chosen.flatten().tolist()))
        order = shares.argsort(dim=-1, descending=True)
        picks.append(
            {
                "experts": chosen.gather(1, order).tolist(),
                "shares": (
                    shares.gather(1, order) / config.routed_scaling_factor
                )
                .double()
                .tolist(),
            }
        )

    if experts:
        block.mlp.gate.register_forward_hook(note_picks)
    mask = None
    if block.layer_type == "indexed_attention":
        mask = create_compression_mask(
            config=config,
            inputs_embeds=streams[:, :, 0],
            attention_mask=None,
            cache=None,
            position_ids=torch.arange(streams.shape[1])[None],
        )
    return block(streams, attention_mask=mask), picks[0] if picks else None


def next_words(weights, plan, params, streams, tokenizer) -> list:
    """Returns the likeliest next tokens among the most common ones."""
    by_target = {item.targets[0]: item for item in plan}
    prefix = converter.TEXT_PREFIX
    mix = convert(by_target[f"{prefix}hc_head.hc_pre"], weights, params)
    scale = convert(by_target[f"{prefix}norm.weight"], weights, params)
    last = mix @ streams[0, -1]
    last = scale * last / (last.pow(2).mean() + params["norm_eps"]).sqrt()
    scores = weights.rows("output.weight", 0, VOCABULARY_READ).float() @ last
    best = scores.softmax(0).topk(5)
    return [
        {"text": tokenizer.decode([token]), "share": share}
        for token, share in zip(
            best.indices.tolist(), best.values.double().tolist(), strict=True
        )
    ]


@click.command()
@click.argument("out", type=click.Path(path_type=pathlib.Path))
@click.option(
    "--progress",
    type=click.Path(path_type=pathlib.Path),
    default=".cache/experts.pt",
    help="Where to keep the state between runs.",
)
@click.option("--blocks", default=40, help="Stop after this many blocks.")
@torch.inference_mode()
def main(out: pathlib.Path, progress: pathlib.Path, blocks: int) -> None:
    """Writes routing.json to OUT. Run again to continue where it stopped."""
    layout = converter.inspect_checkpoint(converter.REPO_ID, REVISION)
    params = layout["params"]
    full_config = converter.convert_config(params)
    plan, _ = converter.build_plan(
        json.loads(full_config.to_json_string()), layout
    )
    config = full_config.text_config
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    weights = RemoteWeights(layout)
    tokenizer = Tekkenizer.from_file(
        hf_hub_download(converter.REPO_ID, "tekken.json", revision=REVISION)
    )
    ids = [tokenizer.encode(text, bos=True, eos=False) for text in SENTENCES]

    saved: dict[str, Any]
    if progress.exists():
        saved = torch.load(progress)
    else:
        rows = {
            token: weights.rows("tok_embeddings.weight", token, token + 1)
            for token in sorted({token for line in ids for token in line})
        }
        embedded = [torch.cat([rows[token] for token in line]) for line in ids]
        saved = {
            "done": 0,
            "bytes": 0,
            "picks": [],
            "streams": [
                line.float()[None, :, None].expand(-1, -1, config.hc_mult, -1)
                for line in embedded
            ],
        }

    for index in range(saved["done"], min(blocks, config.num_hidden_layers)):
        started, before = time.time(), weights.bytes_read
        block, experts = load_block(config, index, plan, weights, params)
        kept = len(SENTENCES) if index < ALL_SENTENCES_UNTIL else 1
        streams, picks = [], []
        for line in saved["streams"][:kept]:
            after, picked = run_block(block, experts, config, line)
            if not after.isfinite().all():
                raise ValueError(f"block {index} produced invalid numbers")
            streams.append(after)
            picks.append(picked)
        if experts:
            saved["picks"].append({"block": index, "sentences": picks})
        read = weights.bytes_read - before
        saved |= {
            "done": index + 1,
            "bytes": saved["bytes"] + read,
            "streams": streams,
        }
        progress.parent.mkdir(parents=True, exist_ok=True)
        torch.save(saved, progress)
        used = len(experts[0].packed) if experts else 0
        click.echo(
            f"block {index} {config.layer_types[index]}: {used} experts, "
            f"{read / 1e6:.0f} MB in {time.time() - started:.0f} s, "
            f"{saved['bytes'] / 1e9:.2f} GB so far"
        )
    if saved["done"] < config.num_hidden_layers:
        return

    stored = {
        name: tensor
        for name, tensor in weights.tensors.items()
        if name.startswith("layers.") and ".experts." in name
    }
    # Two 4-bit weights per byte.
    expert_weights = 2 * sum(
        math.prod(tensor["shape"])
        for name, tensor in stored.items()
        if name.endswith(".weight")
    )
    result = {
        "experts": config.n_routed_experts,
        "blocks": config.num_hidden_layers,
        "expertBlocks": config.mlp_layer_types.count("sparse"),
        "expertWeights": expert_weights,
        "next": next_words(
            weights, plan, params, saved["streams"][0], tokenizer
        ),
        "sentences": [
            [tokenizer.decode([token]) for token in line] for line in ids
        ],
        "picks": saved["picks"],
    }
    for pick in saved["picks"]:
        for line in pick["sentences"]:
            line["shares"] = [
                [round(share, 3) for share in token] for token in line["shares"]
            ]
    (out / "routing.json").write_text(
        json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    main()
