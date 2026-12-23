"""Start of the data loading processes."""

import multiprocessing


def preload_workers() -> None:
    """Import jepalib once for all data loading processes that start later.

    Python 3.14 starts processes from a small server on Linux. Without this, each of them imports
    PyTorch again, one after another, at the start of every epoch.
    """
    if "forkserver" in multiprocessing.get_all_start_methods():
        multiprocessing.set_forkserver_preload(["jepalib"])
