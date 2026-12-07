"""An error message carries its traceback and the versions, and stays bounded."""
from __future__ import annotations

import pytest

from de_shell import ipc
from spyde.backend import error_details
from spyde.backend.error_details import TRACEBACK_CAP, emit_error


@pytest.fixture
def sent(monkeypatch):
    messages = []
    monkeypatch.setattr(ipc, "emit", messages.append)
    return messages


def _fail():
    raise ValueError("zero-size array to reduction operation minimum which has no identity")


def test_error_inside_except_carries_the_traceback_and_versions(sent):
    try:
        _fail()
    except ValueError as e:
        emit_error(f"Generate Library failed: {e}")

    (message,) = sent
    assert message["type"] == "error"
    assert message["text"].startswith("Generate Library failed: zero-size array")
    details = message["details"]
    assert details.startswith("Traceback (most recent call last):")
    assert "in _fail" in details
    assert "ValueError: zero-size array" in details
    for label in ("SpyDE:", "numpy:", "hyperspy:", "pyxem:", "torch:", "anyplotlib:",
                  "de-shell:", "Python:", "OS:"):
        assert label in details, label


def test_error_without_exception_still_carries_versions(sent):
    emit_error("Save: no path given")
    (message,) = sent
    assert "Traceback" not in message["details"]
    assert message["details"].startswith("SpyDE: ")


def test_an_exception_caught_elsewhere_is_passed_explicitly(sent):
    try:
        _fail()
    except ValueError as e:
        caught = e
    emit_error("Strain mapping failed", exception=caught)
    assert "ValueError: zero-size array" in sent[0]["details"]


def test_a_long_traceback_is_capped_and_keeps_its_end(sent):
    try:
        try:
            raise OSError("x" * (3 * TRACEBACK_CAP))
        except OSError as cause:
            raise ValueError("zero-size array to reduction operation") from cause
    except ValueError:
        emit_error("long")
    details = sent[0]["details"]
    traceback_part = details[: details.index("SpyDE: ")]
    assert len(traceback_part) <= TRACEBACK_CAP + 1
    assert traceback_part.startswith("… (traceback truncated)")
    assert "ValueError: zero-size array" in traceback_part


def test_versions_are_read_once(monkeypatch):
    error_details._static_versions.cache_clear()
    calls = []
    real = error_details._distribution_version
    monkeypatch.setattr(error_details, "_distribution_version",
                        lambda name: calls.append(name) or real(name))
    error_details.versions_text()
    error_details.versions_text()
    assert len(calls) == len(error_details._PACKAGES)
    error_details._static_versions.cache_clear()
