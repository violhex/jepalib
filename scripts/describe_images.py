"""Print which images a run used, so that results on different copies are not mixed up.

uv run python scripts/describe_images.py data/imagenette2-320
"""

import json
import statistics
from argparse import ArgumentParser
from collections.abc import Sequence
from pathlib import Path

from PIL import Image
from torchvision.datasets.folder import IMG_EXTENSIONS

SAMPLE = 200


def describe(root: Path) -> dict[str, object]:
    """Count the images of every split and measure a sample of them.

    Files that training skips, because they have no image extension, are not counted.

    Args:
        root: Data root with one folder per split and one subfolder per class.

    Returns:
        The folder name and, for each split, the number of classes and images, and the median
        length of the shorter side in pixels.
    """
    summary: dict[str, object] = {"dataset": root.resolve().name}
    for split in sorted(path for path in root.iterdir() if path.is_dir()):
        files = sorted(
            path
            for path in split.glob("*/*")
            if path.is_file() and path.suffix.lower() in IMG_EXTENSIONS
        )
        sides = []
        for path in files[:: max(1, len(files) // SAMPLE)]:
            with Image.open(path) as image:
                sides.append(min(image.size))
        summary[split.name] = {
            "classes": len({path.parent.name for path in files}),
            "images": len(files),
            "median_shorter_side": statistics.median(sides) if sides else None,
        }
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    """Run the command line.

    Args:
        argv: Arguments, or None to read them from the process.
    """
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Data root")
    print(json.dumps(describe(parser.parse_args(argv).data), indent=2))


if __name__ == "__main__":
    main()
