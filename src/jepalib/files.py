"""Small files that several programs may write."""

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


def create_text(path: Path, text: str) -> None:
    """Write a file that must not exist yet, even if another program creates it right now.

    Args:
        path: File to write.
        text: Content.

    Raises:
        FileExistsError: If the file exists, which stays as it is.
    """
    with path.open("x", encoding="utf-8") as file:
        try:
            file.write(text)
            file.flush()
        except OSError:
            path.unlink(missing_ok=True)
            raise
