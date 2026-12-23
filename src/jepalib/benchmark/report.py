"""Comparison of benchmark results."""

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from statistics import fmean, stdev

from jepalib.benchmark.protocol import PROTOCOLS
from jepalib.benchmark.runner import RESULT_NAME, SeedResult, read_result

ACCURACIES = {"k-NN": "knn_top1", "linear": "linear_top1", "attentive": "attentive_top1"}


def find_results(folders: Sequence[Path]) -> list[SeedResult]:
    """Read the results of benchmark runs.

    Args:
        folders: Run folders, or folders that hold several of them.

    Returns:
        One result per finished seed.

    Raises:
        FileNotFoundError: If a folder holds no result.
    """
    results = []
    for folder in folders:
        paths = sorted(folder.rglob(RESULT_NAME))
        if not paths:
            raise FileNotFoundError(f"{folder} holds no finished benchmark")
        results += [read_result(path) for path in paths]
    return results


def compare(results: Sequence[SeedResult]) -> str:
    """Put comparable results in one table.

    A trained encoder must beat its own untrained start with every scorer and every seed.
    Otherwise it is marked, because its other numbers say nothing about the method. A run that lacks
    seeds of its protocol is marked as unfinished, and one from an older file, which does not name
    them, as unknown.

    The seeds of one run can come from several machines. So results with the same run name and
    variant count as one run, even from different folders, as long as their seeds differ and their
    settings and training lengths match.

    Args:
        results: Results of one or more runs.

    Returns:
        A Markdown table with the mean and sample standard deviation over seeds, in alphabetical
        order. Notes say what a comparison of variants does not show, and whether the results come
        from different versions of the code.

    Raises:
        ValueError: If the results come from different protocols or datasets, or if a run holds
            a seed twice or mixes settings or training lengths.
    """
    conditions = {(result.protocol_digest, result.dataset_fingerprint) for result in results}
    if len(conditions) != 1:
        raise ValueError(
            f"the results come from {len(conditions)} different protocols or datasets and cannot "
            "be compared"
        )

    runs: dict[tuple[str, str], list[SeedResult]] = defaultdict(list)
    for result in results:
        runs[result.run_name, result.variant].append(result)

    lines = [
        "| Run | Variant | Seeds | Epochs | k-NN | Linear | Attentive | Effective rank | Learned |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for (run_name, variant), seeds in sorted(runs.items()):
        if len({result.seed for result in seeds}) != len(seeds):
            raise ValueError(f"run {run_name} holds the same seed twice")
        if len({result.settings_digest for result in seeds}) != 1:
            raise ValueError(f"run {run_name} mixes results of different settings")
        if len({result.epochs for result in seeds}) != 1:
            raise ValueError(f"run {run_name} mixes results of different training lengths")
        for stage in ("untrained", "trained"):
            scores = [getattr(result, stage) for result in seeds]
            cells = [
                _summarize([100 * getattr(score, name) for score in scores], "%")
                for name in ACCURACIES.values()
            ]
            cells.append(_summarize([score.effective_rank for score in scores]))
            is_trained = stage == "trained"
            verdict = _verdict(seeds) if is_trained else ""
            epochs = seeds[0].epochs if is_trained else 0
            lines.append(
                f"| {run_name} ({stage}) | {variant} | {len(seeds)} | {epochs} | "
                f"{' | '.join(cells)} | {verdict} |"
            )
    if len({result.variant for result in results}) > 1:
        lines += [
            "",
            "Note: these scores hold for this encoder size, compute budget, and dataset. "
            "They do not rank the methods.",
        ]
    if len({result.code_digest for result in results}) > 1:
        lines += ["", "Note: the code of jepalib changed between these runs."]
    return "\n".join(lines)


def _verdict(results: Sequence[SeedResult]) -> str:
    """Say whether training helped with every scorer and every seed.

    A protocol can get more seeds after a run, so its own list counts too, not only the ones in the
    results.

    Args:
        results: Results of one run.

    Returns:
        "no" with the scorers that disagree, or else "yes", unless seeds of the protocol are missing
        or not known.
    """
    failed = [
        label
        for label, name in ACCURACIES.items()
        if any(
            getattr(result.trained, name) <= getattr(result.untrained, name) for result in results
        )
    ]
    if failed:
        return f"no ({', '.join(failed)})"
    protocol = PROTOCOLS.get(results[0].protocol)
    planned = {seed for result in results for seed in result.planned_seeds or ()}
    if protocol is not None and protocol.digest == results[0].protocol_digest:
        planned |= set(protocol.seeds)
    elif any(result.planned_seeds is None for result in results):
        return "seeds unknown"
    return "yes" if planned <= {result.seed for result in results} else "not all seeds yet"


def _summarize(values: Sequence[float], unit: str = "") -> str:
    """Format the mean and the spread of a measure.

    Args:
        values: One value per seed.
        unit: Text to put after the numbers.

    Returns:
        The mean, with the sample standard deviation if there are several values.
    """
    spread = f" ± {stdev(values):.1f}" if len(values) > 1 else ""
    return f"{fmean(values):.1f}{spread}{unit}"
