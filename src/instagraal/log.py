"""instaGRAAL's logger, and the handlers its command lines attach.

Importing this module opens no file and attaches no handler
(CONVENTIONS.md § 11). Each command logs to stderr (:func:`setup_logging`);
the pipeline, ``instagraal-endtoend``, also writes its log file in its
output directory, ``<sample>.instagraal_<YYYYMMDDHHMMSS>.log``
(:func:`log_file_name`), which starts with :func:`log_header` and holds the
records of its steps (:func:`attach_log_file`).
"""

import datetime
import logging
import pathlib

from .version import __version__

# The level of the "instagraal" logger, which the modules of the MCMC
# scaffolder set when they are imported, and the instagraal command from
# --quiet and --debug.
CURRENT_LOG_LEVEL = logging.DEBUG

# A named logger, not the root one, so that third-party libraries keep theirs.
logger = logging.getLogger("instagraal")
logger.setLevel(logging.DEBUG)

#: The dates of a log file's records: 2026-12-05,10:15:30.
LOG_DATE_FORMAT = "%Y-%m-%d,%H:%M:%S"
#: A log file's records: ``<date> :: <level> :: <message>``.
logfile_formatter = logging.Formatter("%(asctime)s :: %(levelname)s :: %(message)s", LOG_DATE_FORMAT)
#: The records on stderr: ``<level> :: <message>``.
stdout_formatter = logging.Formatter("%(levelname)s :: %(message)s")


class StderrHandler(logging.StreamHandler):
    """The handler that :func:`setup_logging` attaches: instaGRAAL's records on stderr."""


def setup_logging(level: int = logging.INFO) -> logging.Handler:
    """Log instaGRAAL's records, from *level* on, to stderr: a command line's handler.

    Python's warnings are logged too. A second call sets the level, and
    attaches no second handler.
    """
    logging.captureWarnings(True)
    logger.setLevel(level)
    for handler in logger.handlers:
        if isinstance(handler, StderrHandler):
            return handler
    handler = StderrHandler()
    handler.setFormatter(stdout_formatter)
    logger.addHandler(handler)
    return handler


def log_file_name(sample: str | None, start: datetime.datetime) -> str:
    """The name of a pipeline's log file: ``<sample>.instagraal_<YYYYMMDDHHMMSS>.log``.

    *start* is when the pipeline started, in local time; without a sample
    name, the file is ``instagraal_<YYYYMMDDHHMMSS>.log``.
    """
    stamp = f"instagraal_{start:%Y%m%d%H%M%S}.log"
    return f"{sample}.{stamp}" if sample else stamp


def log_header(command: str, params: dict, start: datetime.datetime) -> str:
    """The header of a pipeline's log file, hicstuff's: the version, the date, the
    command line, a line per parameter, then ``---``."""
    lines = [
        f"## instagraal: v{__version__} log file",
        f"## date: {start:%Y-%m-%d %H:%M:%S}",
        f"## cmd: {command}",
    ]
    lines += [f"## {name}: {value}" for name, value in params.items()]
    return "\n".join([*lines, "---", ""])


def read_log_header(path: pathlib.Path) -> dict[str, str]:
    """The keys and values of a log file's header, up to its ``---`` line."""
    header = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.rstrip("\n") == "---":
                break
            if line.startswith("## ") and ": " in line:
                key, value = line[3:].rstrip("\n").split(": ", 1)
                header[key] = value
    return header


def attach_log_file(
    path: pathlib.Path,
    header: str,
    level: int = logging.INFO,
    target: logging.Logger = logger,
) -> logging.Handler:
    """Write *header* to *path*, then log the records of *target* there, from *level* on.

    Returns the handler: :func:`detach_log_file` closes it.
    """
    pathlib.Path(path).write_text(header, encoding="utf-8")
    handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    handler.setLevel(level)
    handler.setFormatter(logfile_formatter)
    target.addHandler(handler)
    return handler


def detach_log_file(handler: logging.Handler, target: logging.Logger = logger) -> None:
    """Close a log file that :func:`attach_log_file` opened."""
    target.removeHandler(handler)
    handler.close()


def elapsed(seconds: float) -> str:
    """A duration as a log's last line gives it: ``0h 17m 31s``."""
    minutes, secs = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes}m {secs}s"
