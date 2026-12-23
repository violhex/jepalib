"""Stop a script when extra flags change what the script itself relies on.

uv run python scripts/check_flags.py 2 train lejepa --epochs 5 --seed 0 --learning_rate 1e-3
"""

import sys
from collections.abc import Sequence

from jepalib.cli import build_parser


def changed_flags(count: int, command: Sequence[str], flags: Sequence[str]) -> list[str]:
    """Find the flags of a script that later flags override.

    Args:
        count: How many of the leading flags are fixed. Each has one value.
        command: Subcommand of jepalib and the variant.
        flags: The fixed flags, followed by all others.

    Returns:
        The fixed flags that end up with another value.
    """
    fixed = flags[: 2 * count]
    expected = build_parser().parse_args([*command, *fixed])
    actual = build_parser().parse_args([*command, *flags])
    return [flag for flag in fixed[::2] if getattr(actual, flag[2:]) != getattr(expected, flag[2:])]


def main(argv: Sequence[str] | None = None) -> int:
    """Check a command line.

    Args:
        argv: Number of fixed flags, subcommand, variant and flags, or None for sys.argv.

    Returns:
        0 if the fixed flags keep their values, 2 otherwise.
    """
    count, command, variant, *flags = sys.argv[1:] if argv is None else argv
    changed = changed_flags(int(count), (command, variant), flags)
    if changed:
        print(f"this script sets {', '.join(changed)}, extra flags cannot", file=sys.stderr)
    return 2 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
