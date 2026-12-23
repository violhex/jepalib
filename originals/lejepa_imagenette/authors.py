# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "datasets<4", "hydra-core", "huggingface-hub", "numpy",
#     "timm", "torch", "torchvision", "tqdm",
# ]
#
# [tool.uv]
# exclude-newer = "2025-11-21T00:00:00Z"
# ///
"""Run the authors' minimal LeJEPA on Imagenette, exactly as they published it.

    uv run originals/lejepa_imagenette/authors.py --output results

The code comes from MINIMAL.md in their repository, at a fixed commit, and its hash is checked. None
of it is copied here or changed. Packages are the newest ones from the day after they published it,
except for datasets, where version 4 no longer loads the Imagenette that they use.

Two things are added from outside. Calls to wandb are written to files instead of a wandb account.
And the range that counts the epochs saves a checkpoint every now and then, which their code does
not do. A resumed run continues with the same random numbers, so it ends like an uninterrupted one.
"""

import hashlib
import json
import random
import re
import runpy
import sys
import time
from argparse import ArgumentParser, Namespace
from collections.abc import Callable, Iterator, Mapping, Sequence
from importlib.metadata import version
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.request import urlopen

import numpy as np
import torch

COMMIT = "c293d291ca87cd4fddee9d3fffe4e914c7272052"
URL = f"https://raw.githubusercontent.com/rbalestr-lab/lejepa/{COMMIT}/MINIMAL.md"
SHA256 = "5fdbd73825ae2e49e25a63cdc1f0caba17438181a817de78f08c11f58dd4224f"
SETTINGS = ("+lamb=0.02", "+V=4", "+proj_dim=16", "+lr=2e-3", "+bs=256", "+epochs=800")
EPOCHS = 800
SAVE_EVERY = 50
KEPT = 2
STATEFUL = ("net", "probe", "opt", "scheduler", "scaler")
PACKAGES = ("torch", "torchvision", "timm", "datasets", "hydra-core", "numpy", "pillow")


def extract_code(page: bytes) -> str:
    """Take the Python program out of the authors' page.

    Args:
        page: Content of MINIMAL.md.

    Returns:
        The three blocks of code one after the other. The fourth one is the shell command.

    Raises:
        ValueError: If the page is not the expected version.
    """
    digest = hashlib.sha256(page).hexdigest()
    if digest != SHA256:
        raise ValueError(f"MINIMAL.md has the hash {digest} instead of {SHA256}")
    blocks = re.findall(r"```python\n(.*?)```", page.decode(), re.DOTALL)
    *code, command = blocks
    if command.split() != ["python", "mnist.py", *SETTINGS]:
        raise ValueError(f"the authors' command is {command.strip()}")
    return "\n".join(code)


class Recorder:
    """Folder with the logs and checkpoints of a run."""

    def __init__(self, output: Path, save_every: int = SAVE_EVERY) -> None:
        """Open the folder, which may hold an interrupted run.

        Args:
            output: Folder for the files.
            save_every: Number of epochs between checkpoints.
        """
        self.output = output
        self.save_every = save_every
        self.steps = output / "steps.jsonl"
        self.epochs = output / "epochs.jsonl"
        self.started = time.monotonic()
        output.mkdir(parents=True, exist_ok=True)

    def checkpoints(self) -> list[Path]:
        """List the complete checkpoints, oldest first."""
        return sorted(self.output.glob("checkpoint_*.pt"))

    def log(self, values: Mapping[str, float]) -> None:
        """Append what the authors' code sends to wandb.

        Args:
            values: Losses of a step, or the test accuracy of an epoch.
        """
        if "test/epoch" not in values:
            _append(self.steps, values)
            return
        now = time.monotonic()
        row = {**values, "seconds": round(now - self.started, 2)}
        if torch.cuda.is_available():
            row["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        self.started = now
        _append(self.epochs, row)
        print(json.dumps(row), flush=True)

    def save(self, epoch: int, variables: Mapping[str, Any]) -> None:
        """Save everything that the rest of the run depends on.

        Args:
            epoch: Number of finished epochs.
            variables: Local variables of the authors' main function.
        """
        path = self.output / f"checkpoint_{epoch:04d}.pt"
        draft = path.with_suffix(".tmp")
        state = {
            "epoch": epoch,
            "log_sizes": [log.stat().st_size for log in (self.steps, self.epochs)],
            "random": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            **{name: variables[name].state_dict() for name in STATEFUL},
        }
        torch.save(state, draft)
        draft.replace(path)
        for old in self.checkpoints()[:-KEPT]:
            old.unlink()

    def restore(self, variables: Mapping[str, Any]) -> int:
        """Load the newest checkpoint into the objects of the authors' code.

        Args:
            variables: Local variables of the authors' main function.

        Returns:
            Number of finished epochs, zero without a checkpoint.
        """
        saved = self.checkpoints()
        if not saved:
            for log in (self.steps, self.epochs):
                log.unlink(missing_ok=True)
            return 0
        state = torch.load(saved[-1], map_location="cpu", weights_only=False)
        for log, size in zip((self.steps, self.epochs), state["log_sizes"], strict=True):
            with log.open("r+b") as file:
                file.truncate(size)
        for name in STATEFUL:
            variables[name].load_state_dict(state[name])
        random.setstate(state["random"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if state["cuda"]:
            torch.cuda.set_rng_state_all(state["cuda"])
        epoch: int = state["epoch"]
        return epoch

    def counter(self) -> Callable[..., Iterator[int] | range]:
        """Build the range that the authors' code sees.

        Returns:
            A function that is the built-in range, except where main counts its epochs.
        """

        def count(*limits: int) -> Iterator[int] | range:
            """Count like range, and look after the checkpoints in the main function."""
            caller = sys._getframe(1)
            if caller.f_code.co_name != "main":
                return range(*limits)
            return self._epochs(range(*limits), lambda: caller.f_locals)

        return count

    def _epochs(self, epochs: range, variables: Callable[[], Mapping[str, Any]]) -> Iterator[int]:
        """Yield the epochs that are left, and save between them."""
        first = self.restore(variables())
        self.started = time.monotonic()
        for epoch in epochs[first:]:
            yield epoch
            if (epoch + 1) % self.save_every == 0 or epoch == epochs[-1]:
                self.save(epoch + 1, variables())


def run_code(code: str, recorder: Recorder, settings: Sequence[str]) -> None:
    """Run the authors' program.

    Args:
        code: Their code.
        recorder: Where logs and checkpoints go.
        settings: Command-line arguments of their program.
    """
    path = recorder.output / "mnist.py"
    path.write_text(code, encoding="utf-8")
    logger = ModuleType("wandb")
    vars(logger).update(
        init=lambda **_: None, log=lambda values: recorder.log(values), finish=lambda: None
    )
    arguments, logged = sys.argv, sys.modules.get("wandb")
    hydra = (f"hydra.run.dir={recorder.output.as_posix()}/hydra",)
    sys.argv = [str(path), *settings, *hydra]
    sys.modules["wandb"] = logger
    try:
        runpy.run_path(str(path), {"range": recorder.counter()}, "__main__")
    finally:
        sys.argv = arguments
        del sys.modules["wandb"]
        if logged is not None:
            sys.modules["wandb"] = logged


def summarize(recorder: Recorder) -> dict[str, Any]:
    """Describe the finished run.

    Args:
        recorder: Folder of the run.

    Returns:
        Where the code came from, the accuracy after every epoch, and the versions used.

    Raises:
        ValueError: If epochs are missing.
    """
    rows = [json.loads(line) for line in recorder.epochs.read_text(encoding="utf-8").splitlines()]
    if [row["test/epoch"] for row in rows] != list(range(EPOCHS)):
        raise ValueError(f"the log has {len(rows)} epochs instead of {EPOCHS}")
    curve = [row["test/acc"] for row in rows]
    weights = recorder.checkpoints()[-1]
    return {
        "source": URL,
        "source_sha256": SHA256,
        "settings": list(SETTINGS),
        "epochs": EPOCHS,
        "score": curve[-1],
        "curve": curve,
        "hours": round(sum(row["seconds"] for row in rows) / 3600, 3),
        "checkpoint_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(),
        "packages": {name: version(name) for name in PACKAGES},
    }


def _append(path: Path, row: Mapping[str, float]) -> None:
    """Add a line to a log."""
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(dict(row)) + "\n")


def parse_args() -> Namespace:
    """Read the command line.

    Returns:
        The parsed flags.
    """
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="Folder for the results, or of a run to resume"
    )
    return parser.parse_args()


def main() -> None:
    """Download the authors' code, run it to the end, and write original.json."""
    recorder = Recorder(parse_args().output.resolve())
    with urlopen(URL, timeout=60) as response:
        code = extract_code(response.read())
    run_code(code, recorder, SETTINGS)
    summary = json.dumps(summarize(recorder), indent=2)
    draft = recorder.output / "original.tmp"
    draft.write_text(summary, encoding="utf-8")
    draft.replace(recorder.output / "original.json")


if __name__ == "__main__":
    main()
