"""Log output for command-line runs, in the default layout of spdlog."""

import logging
import sys
from datetime import datetime
from typing import override

from tqdm import tqdm


class SpdlogFormatter(logging.Formatter):
    """Formatter that writes `[time] [level] [component] message` lines."""

    @override
    def format(self, record: logging.LogRecord) -> str:
        """Format one record.

        Args:
            record: Record to format.

        Returns:
            The line, followed by the traceback if the record has one.
        """
        time = datetime.fromtimestamp(record.created).isoformat(" ", "milliseconds")
        component = record.name.removeprefix("jepalib.").split(".")[0]
        line = f"[{time}] [{record.levelname.lower()}] [{component}] {record.getMessage()}"
        if record.exc_info:
            line = f"{line}\n{self.formatException(record.exc_info)}"
        return line


class ProgressBarHandler(logging.Handler):
    """Handler that writes to standard error without breaking progress bars."""

    @override
    def emit(self, record: logging.LogRecord) -> None:
        """Write one record.

        Args:
            record: Record to write.
        """
        try:
            tqdm.write(self.format(record), file=sys.stderr)
        except Exception:
            self.handleError(record)


def configure_logging(level: str = "INFO") -> None:
    """Send the logs of the package to standard error.

    Applications that configure logging themselves do not need this function.

    Args:
        level: Name of the lowest level to show.
    """
    handler = ProgressBarHandler()
    handler.setFormatter(SpdlogFormatter())

    logger = logging.getLogger("jepalib")
    logger.handlers = [handler]
    logger.setLevel(level.upper())
    logger.propagate = False
