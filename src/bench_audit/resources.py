import os
import threading

import psutil


_PROCESS = psutil.Process(os.getpid())


def current_rss_gib() -> float:
    """Return this process's resident set size in GiB."""
    return _PROCESS.memory_info().rss / (1024 ** 3)


class PeakRssMonitor:
    def __init__(self, interval_seconds=0.25):
        self.interval_seconds = interval_seconds
        self.peak_gib = current_rss_gib()
        self._stop = threading.Event()
        self._thread = None

    def _sample(self):
        while not self._stop.wait(self.interval_seconds):
            self.peak_gib = max(self.peak_gib, current_rss_gib())

    def __enter__(self):
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.peak_gib = max(self.peak_gib, current_rss_gib())
