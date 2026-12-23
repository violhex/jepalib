"""Stop a script when extra flags change what the script itself relies on.

uv run python scripts/check_flags.py 2 train lejepa --epochs 5 --seed 0 --learning_rate 1e-3
"""

import sys
from argparse import Namespace
from collections.abc import Sequence

from jepalib import get_recipe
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


def searched_flags(variant: str, flags: Sequence[str]) -> list[str]:
    """Find the flags that a sweep would silently replace with the values it tries.

    A given flag wins over an earlier one, so putting both ends of the searched range in front
    shows which flags are given, whatever their value and however they are abbreviated.

    Args:
        variant: Name of the variant.
        flags: All flags of the sweep.

    Returns:
        The searched flags among them.
    """
    ranges = {
        name.rpartition(".")[2]: limits
        for group in get_recipe(variant).search_space().values()
        for name, limits in group.items()
    }

    def parse(end: str) -> Namespace:
        """Parse the flags after one end, low or high, of every searched range."""
        values = {name: getattr(limits, end) for name, limits in ranges.items()}
        first = [
            f"--{name}={round(value) if ranges[name].integer else value}"
            for name, value in values.items()
        ]
        return build_parser().parse_args(["sweep", variant, *first, *flags])

    low, high = parse("low"), parse("high")
    return [f"--{name}" for name in ranges if getattr(low, name) == getattr(high, name)]


def main(argv: Sequence[str] | None = None) -> int:
    """Check a command line.

    Args:
        argv: Number of fixed flags, subcommand, variant and flags, or None for sys.argv.

    Returns:
        0 if the fixed flags keep their values and a sweep sets none that it searches, 2 otherwise.
    """
    count, command, variant, *flags = sys.argv[1:] if argv is None else argv
    changed = changed_flags(int(count), (command, variant), flags)
    if changed:
        print(f"this script sets {', '.join(changed)}, extra flags cannot", file=sys.stderr)
    searched = searched_flags(variant, flags) if command == "sweep" else []
    if searched:
        print(f"the sweep searches {', '.join(searched)}, extra flags cannot", file=sys.stderr)
    return 2 if changed or searched else 0


if __name__ == "__main__":
    sys.exit(main())
