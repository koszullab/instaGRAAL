"""Tests for ``instagraal.log``: no handler on import, and the pipeline's log file (CONVENTIONS.md § 11)."""

import datetime
import importlib
import logging
import pathlib
import re
import sys

import pytest
from click.testing import CliRunner

import instagraal.log as log
from instagraal.version import __version__

REF_FASTA = pathlib.Path(__file__).parent / "data" / "yeast.contigs.fa.gz"
START = datetime.datetime(2026, 12, 5, 9, 4, 3)


@pytest.fixture
def instagraal_logger():
    """The "instagraal" logger, with the handlers and level it had before the test."""
    logger = logging.getLogger("instagraal")
    handlers, level = list(logger.handlers), logger.level
    yield logger
    for handler in [h for h in logger.handlers if h not in handlers]:
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(level)
    logging.captureWarnings(False)


def test_importing_opens_no_log_file(tmp_path, monkeypatch, instagraal_logger):
    monkeypatch.chdir(tmp_path)
    importlib.reload(log)
    assert list(tmp_path.iterdir()) == []
    assert not [h for h in instagraal_logger.handlers if isinstance(h, logging.FileHandler)]


def test_single_command_writes_no_log_file(tmp_path, monkeypatch, no_pycuda):
    """instagraal, the MCMC, imports the log module first, then stops without pycuda."""
    import instagraal
    from instagraal.cli.main import main

    # imported afresh, as the command line imports it
    monkeypatch.delitem(sys.modules, "instagraal.log")
    monkeypatch.delattr(instagraal, "log")
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(main, [str(tmp_path), str(REF_FASTA)])
    assert result.exit_code == 1, result.output
    assert list(tmp_path.iterdir()) == []


def test_setup_logging_logs_to_stderr_once(instagraal_logger, capsys):
    first = log.setup_logging(logging.WARNING)
    assert log.setup_logging(logging.DEBUG) is first
    stderr_handlers = [h for h in instagraal_logger.handlers if isinstance(h, log.StderrHandler)]
    assert stderr_handlers == [first]
    assert not isinstance(first, logging.FileHandler)
    assert instagraal_logger.level == logging.DEBUG
    instagraal_logger.info("a record")
    assert "INFO :: a record" in capsys.readouterr().err


@pytest.mark.parametrize(
    "sample,name",
    [("yeast", "yeast.instagraal_20261205090403.log"), (None, "instagraal_20261205090403.log")],
)
def test_log_file_name(sample, name):
    assert log.log_file_name(sample, START) == name


def test_log_header_is_hicstuffs():
    header = log.log_header("instagraal-endtoend a.fa b.pairs -e DpnII", {"enzyme": "DpnII", "mode": "refine"}, START)
    assert header.splitlines() == [
        f"## instagraal: v{__version__} log file",
        "## date: 2026-12-05 09:04:03",
        "## cmd: instagraal-endtoend a.fa b.pairs -e DpnII",
        "## enzyme: DpnII",
        "## mode: refine",
        "---",
    ]


def test_read_log_header_reads_back_the_header(tmp_path, instagraal_logger):
    instagraal_logger.setLevel(logging.DEBUG)
    path = tmp_path / "run.log"
    handler = log.attach_log_file(path, log.log_header("cmd", {"mode": "cpu: a, b"}, START))
    log.logger.info("## not: a header line")
    log.detach_log_file(handler)
    header = log.read_log_header(path)
    assert header["instagraal"] == f"v{__version__} log file"
    assert header["mode"] == "cpu: a, b"
    assert "not" not in header


def test_attach_log_file_writes_records_from_its_level(tmp_path, instagraal_logger):
    instagraal_logger.setLevel(logging.DEBUG)
    path = tmp_path / "run.log"
    handler = log.attach_log_file(path, "## header\n---\n", level=logging.INFO)
    instagraal_logger.debug("not this one")
    instagraal_logger.warning("this one")
    log.detach_log_file(handler)
    instagraal_logger.warning("nor this one, once detached")
    lines = path.read_text().splitlines()
    assert lines[:2] == ["## header", "---"]
    assert len(lines) == 3
    assert re.fullmatch(r"\d{4}-\d\d-\d\d,\d\d:\d\d:\d\d :: WARNING :: this one", lines[2])


@pytest.mark.parametrize("seconds,text", [(0, "0h 0m 0s"), (1051.4, "0h 17m 31s"), (7205, "2h 0m 5s")])
def test_elapsed(seconds, text):
    assert log.elapsed(seconds) == text
