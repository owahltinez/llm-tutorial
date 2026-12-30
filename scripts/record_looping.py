# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["click", "httpx", "huggingface-hub"]
# ///
"""Records how a looped model's answers change with the number of loops.

Dory 2.0 needs a llama.cpp with https://github.com/ggml-org/llama.cpp/pull/32766.
"""

import contextlib
import itertools
import json
import pathlib
import random
import re
import subprocess
import time

import click
import httpx
import huggingface_hub

LOOPS = range(1, 5)
QUESTIONS = 100
LETTERS = "abcdefghjkmnpqrstuvwxyz"
PORT = 8399
# The first 14 layers run once. Then every loop runs the next 24.
LOOP_ENDS = [14 + 24 * loop - 1 for loop in LOOPS]


def chain(rng: random.Random, length: int) -> tuple[str, int]:
    """Writes sums that each need the one before, and the last answer."""
    names = rng.sample(LETTERS, length)
    value = rng.randint(1, 9)
    steps = [f"{names[0]} = {value}"]
    for before, name in itertools.pairwise(names):
        extra = rng.randint(1, 3)
        steps.append(f"{name} = {before} + {extra}")
        value += extra
    return f"{', '.join(steps)}, so {names[-1]} =", value


def long_sum(rng: random.Random, length: int) -> tuple[str, int]:
    """Writes one sum of many small numbers, and its answer."""
    numbers = [rng.randint(1, 9) for _ in range(length)]
    return f"{' + '.join(map(str, numbers))} =", sum(numbers)


def ask(write, length: int) -> list[tuple[str, int]]:
    """Writes questions that each follow three solved ones."""
    rng = random.Random(0)
    asked = []
    for _ in range(QUESTIONS):
        solved = [f"{q} {a}" for q, a in (write(rng, length) for _ in range(3))]
        question, answer = write(rng, length)
        asked.append(("\n".join([*solved, question]), answer))
    return asked


def options(model: str, loops: int) -> list[str]:
    """Returns the arguments that every llama.cpp program needs."""
    override = f"dory2.num_loops=int:{loops}"
    return ["-m", model, "-ngl", "999", "--override-kv", override]


@contextlib.contextmanager
def serve(programs: pathlib.Path, model: str, loops: int):
    """Runs a server with the given number of loops."""
    size = ["--ctx-size", "2048", "--parallel", "1", "--port", str(PORT)]
    command = [programs / "llama-server", *options(model, loops), *size]
    server = subprocess.Popen(
        command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    client = httpx.Client(base_url=f"http://127.0.0.1:{PORT}", timeout=120)
    try:
        for _ in range(120):
            with contextlib.suppress(httpx.TransportError):
                if client.get("/health").is_success:
                    break
            time.sleep(1)
        yield client
    finally:
        server.terminate()
        server.wait()


def share_right(client: httpx.Client, asked: list[tuple[str, int]]) -> float:
    """Counts right answers when the model must answer straight away."""
    right = 0
    for prompt, answer in asked:
        body = {"prompt": prompt, "n_predict": 4, "temperature": 0}
        text = client.post("/completion", json=body).raise_for_status().json()
        found = re.match(r"\s*(\d+)", text["content"])
        right += found is not None and int(found[1]) == answer
    return right / len(asked)


def states(
    programs: pathlib.Path, model: str, prompt: str
) -> list[list[float]]:
    """Returns the first numbers of the last token after each loop."""
    wanted = "|".join(map(str, LOOP_ENDS))
    command = [programs / "llama-debug", *options(model, max(LOOPS))]
    command += ["--tensor-filter", f"l_out-({wanted})$", "--verbose"]
    run = subprocess.run(
        [*command, "--no-warmup", "-p", prompt],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    seen = []
    for layer in LOOP_ENDS:
        table = (run.stdout + run.stderr).split(f"l_out-{layer} = ")[-1]
        row = re.findall(r"\[ *(-?\d.*?)\]", table.split("sum =")[0])[-1]
        seen.append([float(n) for n in re.findall(r"-?\d+\.\d+", row)[:3]])
    return seen


@click.command()
@click.argument("programs", type=click.Path(path_type=pathlib.Path))
@click.argument("out", type=click.Path(path_type=pathlib.Path))
def main(programs: pathlib.Path, out: pathlib.Path) -> None:
    """Writes recorded.json to OUT, using the llama.cpp build in PROGRAMS."""
    model = huggingface_hub.hf_hub_download(
        "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4-GGUF",
        "NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4.gguf",
        revision="dcf982a8d9ff3153f8c3e4c1e6978a66cdda3e2e",
    )
    example, answer = chain(random.Random(1), 6)
    tests = {
        "short": ask(chain, 4),
        "long": ask(chain, 6),
        "sums": ask(long_sum, 12),
    }
    numbers = states(programs, model, example)
    right = {name: [] for name in tests}
    for loops in LOOPS:
        with serve(programs, model, loops) as client:
            for name, asked in tests.items():
                right[name].append(share_right(client, asked))
                click.echo(f"{loops} {name} {right[name][-1]}")
    recorded = {
        "questions": QUESTIONS,
        "chain": [example, answer],
        **right,
        "width": 3072,
        "states": numbers,
    }
    (out / "recorded.json").write_text(json.dumps(recorded, indent=2) + "\n")


if __name__ == "__main__":
    main()
