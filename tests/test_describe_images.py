import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

SCRIPT = Path(__file__).parents[1] / "scripts" / "describe_images.py"


def test_images_are_counted_and_measured(tmp_path: Path) -> None:
    for name in ("cat/0.png", "cat/1.png", "dog/0.png"):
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
