"""Loads the text half of Gemma 4 E2B, reading its biggest table by the row."""

from concurrent import futures
import functools
import json
import os
import pathlib
import struct

import huggingface_hub
import torch
import transformers

MODEL = "google/gemma-4-E2B"
REVISIONS = {
    "": "433813a669639fd7eaa83155828e9000ed357d53",
    "-it": "4adf15748de9e1a0097b6274cee9c15836c41c37",
}
CACHE = pathlib.Path(__file__).parent.parent / ".cache"
TEXT = "model.language_model."
TABLE = f"{TEXT}embed_tokens_per_layer.weight"
CHUNK = 32 * 1024 * 1024


class RemoteFile:
    """Google's weights file, read in pieces."""

    def __init__(self, repo: str, revision: str):
        """Reads the list of parts at the start of the file."""
        self._files = huggingface_hub.HfFileSystem()
        self._path = f"{repo}@{revision}/model.safetensors"
        size = struct.unpack("<Q", self.read(0, 8))[0]
        self.start = 8 + size
        self.header = json.loads(self.read(8, self.start))

    def read(self, start: int, end: int) -> bytes:
        """Returns the bytes from START up to END."""
        # Without this, every read also fetches the next few megabytes.
        return self._files.cat_file(
            self._path, start=start, end=end, cache_type="none"
        )


class TableRows(torch.nn.Module):
    """Stands in for the lookup table, saving each row it fetches."""

    def __init__(self, remote: RemoteFile, saved: pathlib.Path, scale: float):
        """Finds the table in REMOTE and keeps its rows in SAVED."""
        super().__init__()
        self._remote = remote
        self._saved = saved
        self._scale = scale
        entry = remote.header[TABLE]
        self._start = remote.start + entry["data_offsets"][0]
        self._row_bytes = entry["shape"][1] * 2
        self._row = functools.cache(self._fetch)

    def _fetch(self, token: int) -> torch.Tensor:
        path = self._saved / str(token)
        if not path.exists():
            start = self._start + token * self._row_bytes
            path.write_bytes(self._remote.read(start, start + self._row_bytes))
        return torch.frombuffer(
            bytearray(path.read_bytes()), dtype=torch.bfloat16
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Returns the scaled row of every token."""
        unique, places = tokens.unique(return_inverse=True)
        with futures.ThreadPoolExecutor(16) as pool:
            rows = torch.stack(list(pool.map(self._row, unique.tolist())))
        return rows.to(tokens.device)[places] * self._scale


def _download_text(remote: RemoteFile, out: pathlib.Path) -> None:
    """Copies the text model's weights, without the lookup table, to OUT."""
    header, chunks, size = {}, [], 0
    for name, entry in remote.header.items():
        if not name.startswith(TEXT) or name == TABLE:
            continue
        start, end = entry["data_offsets"]
        header[name.replace(TEXT, "model.")] = {
            **entry,
            "data_offsets": [size, size + end - start],
        }
        chunks += [
            (remote.start + at, min(at + CHUNK, end) - at, size + at - start)
            for at in range(start, end, CHUNK)
        ]
        size += end - start
    # A tiny stand-in, so the library doesn't make room for the real table.
    width = remote.header[TABLE]["shape"][1]
    header["model.embed_tokens_per_layer.weight"] = {
        "dtype": "BF16",
        "shape": [1, width],
        "data_offsets": [size, size + width * 2],
    }
    head = json.dumps(header).encode()
    prefix = struct.pack("<Q", len(head)) + head
    partial = out.with_suffix(".partial")
    with partial.open("wb") as file:
        file.write(prefix)
        file.truncate(len(prefix) + size + width * 2)
        file.flush()

        def copy(chunk: tuple[int, int, int]) -> None:
            start, length, target = chunk
            data = remote.read(start, start + length)
            os.pwrite(file.fileno(), data, len(prefix) + target)

        with futures.ThreadPoolExecutor(8) as pool:
            list(pool.map(copy, chunks))
    partial.rename(out)


def load_tokenizer(variant: str = ""):
    """Returns the tokenizer alone."""
    return transformers.AutoTokenizer.from_pretrained(
        f"{MODEL}{variant}", revision=REVISIONS[variant]
    )


def fetch_weights(variant: str = "") -> pathlib.Path:
    """Returns the path of the text model's weights, downloading them once."""
    path = CACHE / f"gemma-4-e2b{variant}" / "model.safetensors"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        remote = RemoteFile(f"{MODEL}{variant}", REVISIONS[variant])
        _download_text(remote, path)
    return path


def load(variant: str = ""):
    """Returns the tokenizer and the model, "" for base or "-it" for chat."""
    name, revision = f"{MODEL}{variant}", REVISIONS[variant]
    config = transformers.AutoConfig.from_pretrained(
        name, revision=revision
    ).text_config
    config.vocab_size_per_layer_input = 1
    folder = fetch_weights(variant).parent
    rows = folder / "rows"
    rows.mkdir(exist_ok=True)
    model = transformers.Gemma4ForCausalLM.from_pretrained(
        folder,
        config=config,
        generation_config=transformers.GenerationConfig.from_pretrained(
            name, revision=revision
        ),
        dtype=torch.bfloat16,
        device_map="mps" if torch.backends.mps.is_available() else "cpu",
        attn_implementation="eager",
    )
    model.model.embed_tokens_per_layer = TableRows(
        RemoteFile(name, revision),
        rows,
        config.hidden_size_per_layer_input**0.5,
    )
    return load_tokenizer(variant), model.eval()
