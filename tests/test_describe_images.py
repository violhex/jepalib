import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

SCRIPT = Path(__file__).parents[1] / "scripts" / "describe_images.py"


def test_images_are_counted_and_measured(tmp_path: Path) -> None:
    for name in ("cat/0.png", "cat/cache.jpg/1.png", "dog/cache.jpg/0.png"):
        path = tmp_path / "train" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (40, 32)).save(path)
    result = subprocess.run(
        [sys.executable, SCRIPT, tmp_path], check=True, capture_output=True, text=True
    )
    assert json.loads(result.stdout) == {
        "dataset": tmp_path.name,
        "train": {"classes": 2, "images": 3, "median_shorter_side": 32},
    }


def test_splits_have_independent_medians_and_empty_splits_are_reported(tmp_path: Path) -> None:
    root = tmp_path / "images"
    for name, size in [
        ("train/cat/a.png", (20, 50)),
        ("train/dog/b.png", (50, 31)),
        ("val/cat/a.png", (100, 70)),
    ]:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size).save(path)
    (root / "train" / "empty_class").mkdir()
    (root / "test").mkdir()
    (root / "README.txt").touch()
    (root / "train" / "cat" / ".DS_Store").touch()
    (root / "train" / "cat" / "cache.jpg").mkdir()

    result = subprocess.run(
        [sys.executable, SCRIPT, root], check=True, capture_output=True, text=True, timeout=60
    )
    assert json.loads(result.stdout) == {
        "dataset": "images",
        "train": {"classes": 2, "images": 2, "median_shorter_side": 25.5},
        "val": {"classes": 1, "images": 1, "median_shorter_side": 70},
        "test": {"classes": 0, "images": 0, "median_shorter_side": None},
    }
