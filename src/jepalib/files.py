"""Files and folders that several programs may write."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from filelock import FileLock, Timeout

LOCK_NAME = ".lock"


@contextmanager
def claim_folder(folder: Path) -> Iterator[None]:
    """Keep other programs that claim a folder out of it.

    The operating system drops the claim when the program ends, so a crash leaves nothing behind.

    Args:
        folder: Folder to claim, which is created if it is missing.

    Yields:
        Nothing, while the claim holds.

    Raises:
        FileExistsError: If another program has claimed the folder.
    """
    folder.mkdir(parents=True, exist_ok=True)
    lock = FileLock(folder / LOCK_NAME, blocking=False)
    try:
        lock.acquire()
    except Timeout as error:
        raise FileExistsError(f"{folder} is in use by another run, choose another name") from error
    try:
        yield
    finally:
        lock.release()


def replace_text(path: Path, text: str) -> None:
    """Write a file that only gets its name once it is complete.

    Args:
        path: File to write. An earlier version stays intact if writing fails.
        text: New content.
    """
    part = path.with_name(f"{path.name}.{uuid4().hex}.part")
    try:
        part.write_text(text, encoding="utf-8")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)
