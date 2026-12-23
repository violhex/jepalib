"""Files that are never left half written."""

from pathlib import Path


def replace_text(path: Path, text: str) -> None:
    """Write a file that only gets its name once it is complete.

    Args:
        path: File to write. An earlier version stays intact if writing fails.
        text: New content.
    """
    part = path.with_name(f"{path.name}.part")
    try:
        part.write_text(text, encoding="utf-8")
        part.replace(path)
    except OSError:
        part.unlink(missing_ok=True)
        raise
