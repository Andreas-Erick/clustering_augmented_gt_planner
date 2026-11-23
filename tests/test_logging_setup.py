import io
import json
import logging
import sys
import warnings

import numpy as np
import pytest

from utils import logging_setup
from utils.logging_setup import (
    JsonFormatter,
    PrettyFormatter,
    config_digest,
    configure_logging,
    log_context,
)


def capture(formatter):
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(formatter)
    logger = logging.getLogger(f"test_logging_setup.{id(stream)}")
    logger.propagate = False
    logger.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    return logger, stream


def test_json_record_carries_context_extras_and_traceback():
    logger, stream = capture(JsonFormatter())
    with log_context(scenario="DEU_Test-1", step=3):
        with log_context(ego_id=7):
            try:
                raise ValueError("outside projection domain")
            except ValueError:
                logger.warning("fallback", exc_info=True, extra={"seed": 4})
    record = json.loads(stream.getvalue())
    assert record["event"] == "fallback"
    assert record["level"] == "WARNING"
    assert record["timestamp"].endswith("Z")
    assert (record["scenario"], record["step"], record["ego_id"], record["seed"]) == (
        "DEU_Test-1",
        3,
        7,
        4,
    )
    assert record["err"]["type"] == "ValueError"
    assert "outside projection domain" in record["err"]["stack"]


def test_context_is_removed_after_the_block():
    logger, stream = capture(JsonFormatter())
    with log_context(scenario="A"):
        pass
    logger.info("after")
    assert "scenario" not in json.loads(stream.getvalue())


def test_numpy_values_are_serialised_and_large_arrays_summarised():
    logger, stream = capture(JsonFormatter())
    logger.info(
        "arrays",
        extra={
            "pos": np.array([1.5, 2.0]),
            "v": np.float64(3.25),
            "big": np.zeros((100, 2)),
        },
    )
    record = json.loads(stream.getvalue())
    assert record["pos"] == [1.5, 2.0]
    assert record["v"] == 3.25
    assert record["big"] == "<ndarray shape=(100, 2) dtype=float64>"


def test_pretty_line_has_fields_traceback_and_no_colour_off_tty():
    logger, stream = capture(PrettyFormatter(color=False))
    with log_context(scenario="S"):
        try:
            1 / 0
        except ZeroDivisionError:
            logger.error("failed", exc_info=True, extra={"ansi_color": "\033[31m"})
    out = stream.getvalue()
    assert "ERROR   test_logging_setup" in out
    assert 'failed | scenario="S"' in out
    assert "ZeroDivisionError" in out
    assert "\033[" not in out


def test_formatter_never_raises():
    logger, stream = capture(PrettyFormatter())
    logger.info("%d", "not a number")  # bad format arguments
    assert "log formatting failed" in stream.getvalue()


@pytest.fixture
def clean_root():
    root = logging.getLogger()
    saved = (root.level, list(root.handlers), sys.excepthook, list(warnings.filters))
    names = logging_setup._PROJECT_LOGGERS + logging_setup._QUIET_LOGGERS
    saved_levels = {name: logging.getLogger(name).level for name in names}
    yield root
    for handler in list(root.handlers):
        if handler not in saved[1]:
            root.removeHandler(handler)
            handler.close()
    root.setLevel(saved[0])
    sys.excepthook = saved[2]
    warnings.filters[:] = saved[3]
    for name, level in saved_levels.items():
        logging.getLogger(name).setLevel(level)
    logging.captureWarnings(False)


def test_project_loggers_survive_a_root_level_reset(clean_root, tmp_path):
    log_file = tmp_path / "run.jsonl"
    configure_logging(level="INFO", log_file=str(log_file))
    clean_root.setLevel(logging.WARNING)  # what distutils does during a pyximport build
    logging.getLogger("utils.find_players").info("interacting players")
    for handler in clean_root.handlers:
        handler.flush()
    assert json.loads(log_file.read_text())["event"] == "interacting players"


def test_configure_logging_is_idempotent_and_writes_json_file(clean_root, tmp_path):
    log_file = tmp_path / "logs" / "run.jsonl"
    configure_logging(level="DEBUG", log_file=str(log_file))
    configure_logging(level="INFO", log_file=str(log_file))
    ours = [
        h for h in clean_root.handlers if getattr(h, logging_setup._HANDLER_TAG, False)
    ]
    assert len(ours) == 2  # console + file, not duplicated
    logging.getLogger("planner.test").debug("hidden")
    logging.getLogger("planner.test").info("kept", extra={"step": 1})
    for handler in ours:
        handler.flush()
    records = [json.loads(line) for line in log_file.read_text().splitlines()]
    assert [r["event"] for r in records] == ["kept"]
    assert logging.getLogger("RP_LOGGER").level == logging.WARNING


def test_handler_level_filters_loggers_that_set_debug_themselves(clean_root, tmp_path):
    log_file = tmp_path / "run.jsonl"
    configure_logging(level="INFO", log_file=str(log_file))
    chatty = logging.getLogger("qp_planner.test_chatty")
    chatty.setLevel(logging.DEBUG)  # as QPPlanner(logger_level=logging.DEBUG) does
    chatty.debug("solver detail")
    for handler in clean_root.handlers:
        handler.flush()
    assert log_file.read_text() == ""


def test_config_digest_is_stable():
    assert config_digest({"a": 1, "b": [1, 2]}) == config_digest({"b": [1, 2], "a": 1})
