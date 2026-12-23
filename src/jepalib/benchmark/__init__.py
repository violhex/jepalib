"""Shared benchmark that trains and scores every image variant under the same conditions."""

from jepalib.benchmark.preflight import PreflightError, run_preflight
from jepalib.benchmark.protocol import PROTOCOLS, Protocol
from jepalib.benchmark.report import compare, find_results
from jepalib.benchmark.runner import Scores, SeedResult, measure_cost, run_benchmark

__all__ = [
    "PROTOCOLS",
    "PreflightError",
    "Protocol",
    "Scores",
    "SeedResult",
    "compare",
    "find_results",
    "measure_cost",
    "run_benchmark",
    "run_preflight",
]
