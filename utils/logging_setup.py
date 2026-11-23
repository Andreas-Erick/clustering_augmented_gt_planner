"""
Logging for planner runs.

Planner modules only create a module logger (``logger = logging.getLogger(__name__)``) and never add
handlers. Entry-point scripts call :func:`configure_logging` once. It reads three environment variables:

- ``LOG_LEVEL``: DEBUG, INFO (default), WARNING, ...
- ``LOG_FORMAT``: ``pretty`` (default, one line per record) or ``json`` (one JSON object per line)
- ``LOG_FILE``: optional path; records are also written there as JSON lines, rotated at 10 MB x 5 files

All console output goes to stderr. Fields bound with :func:`log_context` (scenario, ego id, time step, ...)
are attached to every record logged inside the ``with`` block.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
import traceback
import warnings
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Iterator, Optional

_CONTEXT: contextvars.ContextVar[dict] = contextvars.ContextVar(
    "log_context", default={}
)
_REPO_ROOT = Path(__file__).resolve().parents[1]
# third-party loggers that are chatty at INFO (the reactive planner logs every sampling level)
_QUIET_LOGGERS = ("RP_LOGGER", "matplotlib", "PIL", "numba", "h5py", "fontTools")
# this repository's top-level packages get the configured level themselves: importing the planner
# stack can build Cython modules through pyximport, and distutils then resets the root logger to WARNING
_PROJECT_LOGGERS = (
    "__main__",
    "clustering",
    "configurations",
    "crash",
    "driving_environment",
    "driving_game",
    "qp_planner",
    "scenarios",
    "sumocr_test",
    "test_scripts",
    "utils",
)
_RESERVED = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {
    "message",
    "asctime",
    "ansi_color",
}
_ANSI_RESET = "\033[0m"
_HANDLER_TAG = "_planner_logging_handler"


@contextlib.contextmanager
def log_context(**fields: Any) -> Iterator[None]:
    """Attach ``fields`` to every record logged inside the block (nested blocks add to the outer ones)."""
    token = _CONTEXT.set(
        {**_CONTEXT.get(), **{k: v for k, v in fields.items() if v is not None}}
    )
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def _json_default(obj: Any) -> Any:
    """Serialise numpy values, paths and enums; summarise arrays instead of dumping them."""
    shape = getattr(obj, "shape", None)
    if shape is not None and getattr(obj, "dtype", None) is not None:
        if shape == ():
            return obj.item()
        if obj.size <= 16:
            return obj.tolist()
        return f"<{type(obj).__name__} shape={tuple(shape)} dtype={obj.dtype}>"
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, frozenset, tuple)):
        return list(obj)
    value = getattr(obj, "value", None)  # enums
    if value is not None and type(obj).__module__ != "builtins":
        return value
    return repr(obj)


def _record_fields(record: logging.LogRecord) -> dict:
    extras = {
        k: v
        for k, v in record.__dict__.items()
        if k not in _RESERVED and not k.startswith("_")
    }
    return {**_CONTEXT.get(), **extras}


class PrettyFormatter(logging.Formatter):
    """``12:00:01.204 INFO    utils.find_players: message | scenario=... step=3`` plus the traceback."""

    def __init__(self, color: bool = False):
        super().__init__()
        self.color = color

    def format(self, record: logging.LogRecord) -> str:
        try:
            ts = datetime.fromtimestamp(record.created).strftime("%H:%M:%S.%f")[:-3]
            msg = record.getMessage()
            color = getattr(record, "ansi_color", None)
            if self.color and color:
                msg = f"{color}{msg}{_ANSI_RESET}"
            line = f"{ts} {record.levelname:<7} {record.name}: {msg}"
            fields = _record_fields(record)
            if fields:
                line += " | " + " ".join(
                    f"{k}={json.dumps(v, default=_json_default)}"
                    for k, v in fields.items()
                )
            if record.exc_info:
                line += "\n" + self.formatException(record.exc_info).rstrip()
            return line
        except Exception as err:  # a log call must never break a planner run
            return f"<log formatting failed: {err!r}; message={record.msg!r}>"


class JsonFormatter(logging.Formatter):
    """One JSON object per record: timestamp (UTC), level, logger, event, context fields, err."""

    def format(self, record: logging.LogRecord) -> str:
        try:
            payload = {
                "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc)
                .isoformat(timespec="milliseconds")
                .replace("+00:00", "Z"),
                "level": record.levelname,
                "logger": record.name,
                "event": record.getMessage(),
                **_record_fields(record),
            }
            if record.exc_info and record.exc_info[1] is not None:
                exc_type, exc, tb = record.exc_info
                payload["err"] = {
                    "type": exc_type.__name__,
                    "message": str(exc),
                    "stack": "".join(traceback.format_exception(exc_type, exc, tb)),
                }
            return json.dumps(payload, default=_json_default, ensure_ascii=False)
        except Exception as err:  # a log call must never break a planner run
            return json.dumps(
                {
                    "level": "ERROR",
                    "event": "log_formatting_failed",
                    "reason": repr(err),
                }
            )


def configure_logging(
    level: Optional[str] = None,
    fmt: Optional[str] = None,
    log_file: Optional[str] = None,
) -> None:
    """
    Configure the root logger for an entry-point script; arguments override LOG_LEVEL, LOG_FORMAT and LOG_FILE.

    Safe to call more than once: handlers installed by an earlier call are replaced.
    """
    level_name = (level or os.environ.get("LOG_LEVEL") or "INFO").upper()
    numeric_level = logging.getLevelName(level_name)
    if not isinstance(numeric_level, int):
        numeric_level = logging.INFO
    fmt = (fmt or os.environ.get("LOG_FORMAT") or "pretty").lower()
    log_file = log_file or os.environ.get("LOG_FILE")

    root = logging.getLogger()
    for handler in [h for h in root.handlers if getattr(h, _HANDLER_TAG, False)]:
        root.removeHandler(handler)
        handler.close()
    root.setLevel(numeric_level)

    console = logging.StreamHandler(sys.stderr)
    is_tty = hasattr(sys.stderr, "isatty") and sys.stderr.isatty()
    console.setFormatter(
        JsonFormatter() if fmt == "json" else PrettyFormatter(color=is_tty)
    )
    # filter on the handler too: some planner modules set their own logger to DEBUG
    console.setLevel(numeric_level)
    handlers = [console]

    if log_file:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
        )
        file_handler.setFormatter(JsonFormatter())
        file_handler.setLevel(numeric_level)
        handlers.append(file_handler)

    for handler in handlers:
        setattr(handler, _HANDLER_TAG, True)
        root.addHandler(handler)

    for name in _PROJECT_LOGGERS:
        logging.getLogger(name).setLevel(numeric_level)
    for name in _QUIET_LOGGERS:
        logging.getLogger(name).setLevel(max(numeric_level, logging.WARNING))
    logging.captureWarnings(True)  # warnings.warn(...) goes through the handlers above
    warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")
    # the QP planner builds its problems with `*` matrix products; cvxpy warns on every use and the
    # changing "hit N times" text defeats the once-per-location default filter
    warnings.filterwarnings(
        "ignore",
        message=r"\s*This use of ``\*`` has resulted in matrix multiplication",
        category=UserWarning,
        module="cvxpy",
    )
    _install_excepthook()


def _install_excepthook() -> None:
    if getattr(sys.excepthook, "_planner_hook", False):
        return
    previous = sys.excepthook

    def hook(exc_type, exc, tb):
        if issubclass(exc_type, KeyboardInterrupt):
            previous(exc_type, exc, tb)
            return
        logging.getLogger("crash").critical(
            "uncaught exception, run aborted", exc_info=(exc_type, exc, tb)
        )

    hook._planner_hook = True
    sys.excepthook = hook


def git_revision() -> str:
    """Short commit hash of the repository, with ``-dirty`` for uncommitted changes; ``unknown`` without git."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def config_digest(config: Any) -> str:
    """Short sha256 of a configuration (OmegaConf config, dict or anything with a stable repr)."""
    try:
        from omegaconf import OmegaConf

        text = OmegaConf.to_yaml(config, sort_keys=True)
    except Exception:
        text = json.dumps(config, sort_keys=True, default=_json_default)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def log_run_provenance(logger: logging.Logger, **fields: Any) -> None:
    """Log one ``run started`` record with git revision, Python version, host and the given fields."""
    logger.info(
        "run started",
        extra={
            "git_rev": git_revision(),
            "python": platform.python_version(),
            "host": platform.node(),
            "argv": sys.argv,
            **fields,
        },
    )
