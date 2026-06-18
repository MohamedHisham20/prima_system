"""
prima_logger.py
────────────────────────────────────────────────────────────────────────────
Package : prima_translator
Purpose : Centralised, structured debug logger for the whole prima_translator
          package.

Features
--------
* Writes a timestamped, rotating log file to
      /tmp/prima_translator/prima_translator_<date>.log
  (configurable via the PRIMA_LOG_DIR environment variable).
* Provides a ``timed()`` context manager that emits DEBUG lines like:
      [PERF] <label>  3.47 ms
* Provides a ``@perf_trace`` decorator for whole-function timing.
* Performance summary at the end of every pipeline cycle via
  ``PerformanceTracker``.
* Thread-safe; can be imported anywhere in the package.

Usage
-----
    from prima_translator.prima_logger import get_logger, timed, perf_trace

    log = get_logger("my_module")
    with timed("my_operation", log):
        do_something()

    @perf_trace(get_logger("my_module"))
    def my_function(x):
        ...
"""

import contextlib
import functools
import logging
import logging.handlers
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional


# ── Log directory ──────────────────────────────────────────────────────────────
_LOG_DIR = Path(os.environ.get("PRIMA_LOG_DIR", "/tmp/prima_translator"))
_LOG_DIR.mkdir(parents=True, exist_ok=True)

# One rotating file, max 20 MB × 5 backups
_LOG_FILE = _LOG_DIR / "prima_translator.log"

# ── Root logger for the package ───────────────────────────────────────────────
_PKG_LOGGER_NAME = "prima_translator"

# Module-level flag so we only configure the handler once
_CONFIGURED = False


def _configure_root() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    _CONFIGURED = True

    root = logging.getLogger(_PKG_LOGGER_NAME)
    root.setLevel(logging.DEBUG)

    # Rotating file handler — always DEBUG
    fh = logging.handlers.RotatingFileHandler(
        _LOG_FILE,
        maxBytes=20 * 1024 * 1024,  # 20 MB
        backupCount=5,
        encoding="utf-8",
    )
    fh.setLevel(logging.DEBUG)

    # Console handler — INFO by default (shows in ROS 2 terminal too)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    fmt = logging.Formatter(
        "%(asctime)s.%(msecs)03d  %(levelname)-7s  [%(name)s]  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh.setFormatter(fmt)
    ch.setFormatter(fmt)

    root.addHandler(fh)
    root.addHandler(ch)


def get_logger(module_name: str) -> logging.Logger:
    """Return a child logger under the ``prima_translator`` namespace.

    Parameters
    ----------
    module_name:
        Short name for this module/class (e.g. ``"pipeline_node"``).
    """
    _configure_root()
    return logging.getLogger(f"{_PKG_LOGGER_NAME}.{module_name}")


# ── Timing primitives ──────────────────────────────────────────────────────────

@contextlib.contextmanager
def timed(label: str, logger: Optional[logging.Logger] = None, level: int = logging.DEBUG):
    """Context manager that measures wall-clock time and logs the result.

    Example
    -------
        with timed("SceneTranslator.translate", log):
            result = translator.translate(...)
    """
    if logger is None:
        logger = get_logger("perf")
    t0 = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - t0) * 1_000
        logger.log(level, "[PERF] %-45s  %8.3f ms", label, elapsed_ms)


def perf_trace(logger: Optional[logging.Logger] = None, level: int = logging.DEBUG):
    """Decorator that logs entry, exit, and wall-clock time of a function.

    Example
    -------
        @perf_trace(get_logger("painter"))
        def paint(self, ...):
            ...
    """
    def decorator(fn: Callable) -> Callable:
        _log = logger if logger is not None else get_logger("perf")
        func_label = fn.__qualname__

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            _log.log(level, "→ ENTER  %s", func_label)
            t0 = time.perf_counter()
            try:
                result = fn(*args, **kwargs)
                elapsed_ms = (time.perf_counter() - t0) * 1_000
                _log.log(level, "← EXIT   %-45s  %8.3f ms", func_label, elapsed_ms)
                return result
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1_000
                _log.error(
                    "✗ EXCEPTION in %s after %.3f ms: %s",
                    func_label, elapsed_ms, exc,
                )
                raise

        return wrapper
    return decorator


# ── Per-pipeline-cycle performance accumulator ────────────────────────────────

class PerformanceTracker:
    """Accumulate stage timings within a single pipeline cycle.

    Usage inside ``_execute_pipeline``::

        tracker = PerformanceTracker(log)
        with tracker.stage("Layer4.SceneTranslator"):
            ...
        with tracker.stage("Layer5.Painter"):
            ...
        tracker.report()   # emits a summary table
    """

    def __init__(self, logger: Optional[logging.Logger] = None) -> None:
        self._log = logger if logger is not None else get_logger("perf")
        self._stages: list = []          # list of (name, elapsed_ms)
        self._cycle_t0 = time.perf_counter()

    @contextlib.contextmanager
    def stage(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1_000
            self._stages.append((name, elapsed_ms))

    def report_str(self) -> str:
        """Return the cycle summary as a plain string (without logging it)."""
        total_ms = (time.perf_counter() - self._cycle_t0) * 1_000
        if not self._stages:
            return f"[CYCLE] total {total_ms:.3f} ms  (no stages recorded)"
        lines = ["[CYCLE SUMMARY]"]
        for name, ms in self._stages:
            pct = (ms / total_ms * 100) if total_ms > 0 else 0.0
            lines.append(f"  {name:<40s}  {ms:8.3f} ms  ({pct:5.1f}%)")
        lines.append(f"  {'TOTAL':<40s}  {total_ms:8.3f} ms  (100.0%)")
        return "\n".join(lines)

    def report(self) -> None:
        summary = self.report_str()
        self._log.debug("%s", summary)


# ── Convenience: log the full log-file path at import time ────────────────────
_configure_root()
logging.getLogger(_PKG_LOGGER_NAME).debug(
    "prima_logger initialised — log file: %s", _LOG_FILE
)
