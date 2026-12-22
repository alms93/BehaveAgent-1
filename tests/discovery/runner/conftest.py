"""Isolate runner tests from the report renderer subprocess."""

import pytest


@pytest.fixture(autouse=True)
def _skip_pdf_subprocess_in_runner_tests(monkeypatch):
    import core.discovery_report as discovery_report

    def _disabled(html_path, pdf_path):
        raise RuntimeError("PDF rendering disabled in tests")

    monkeypatch.setattr(discovery_report, "render_pdf", _disabled)
