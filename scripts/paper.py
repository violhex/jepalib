# /// script
# requires-python = ">=3.12"
# dependencies = ["typst==0.15.2"]
# ///
"""Turn a paper in papers/ into a PDF with Typst.

    uv run scripts/paper.py papers/first-results
    uv run scripts/paper.py papers/first-results --template jmlr

The PDF lands in papers/build. Only the fonts that come with Typst and those in --fonts are used, so
the result is the same on every computer.
"""

import logging
from argparse import ArgumentParser
from pathlib import Path

import typst

logger = logging.getLogger("paper")

PAPERS = Path(__file__).resolve().parents[1] / "papers"


def build_paper(folder: Path, template: str | None = None, fonts: Path | None = None) -> Path:
    """Compile the main.typ of a paper.

    Args:
        folder: Folder of the paper, somewhere inside papers/.
        template: Name of a built-in template, or None for the one the paper asks for.
        fonts: Folder with extra fonts, or None.

    Returns:
        Path of the PDF.
    """
    folder = folder.resolve()
    suffix = f"-{template}" if template else ""
    output = PAPERS / "build" / f"{folder.name}{suffix}.pdf"
    output.parent.mkdir(exist_ok=True)
    _, warnings = typst.compile_with_warnings(
        folder / "main.typ",
        output=output,
        root=PAPERS,
        font_paths=[fonts] if fonts else [],
        ignore_system_fonts=True,
        sys_inputs={"template": template} if template else {},
    )
    for warning in warnings:
        logger.warning("%s", warning)
    return output


def main() -> None:
    """Parse the command line and build one paper."""
    parser = ArgumentParser(description="Turn a paper in papers/ into a PDF.")
    parser.add_argument("folder", type=Path, help="folder with the main.typ of the paper")
    parser.add_argument("--template", help="built-in template to use instead of the paper's own")
    parser.add_argument("--fonts", type=Path, help="folder with extra fonts")
    args = parser.parse_args()
    if not (args.folder / "main.typ").is_file():
        parser.error(f"there is no main.typ in {args.folder}")

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        output = build_paper(args.folder, args.template, args.fonts)
    except typst.TypstError as error:
        parser.exit(1, f"{getattr(error, 'diagnostic', '') or error}\n")
    logger.info("Wrote %s", output)


if __name__ == "__main__":
    main()
