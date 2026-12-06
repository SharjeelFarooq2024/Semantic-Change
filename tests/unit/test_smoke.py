"""Tests for smoke."""

from typer.testing import CliRunner

import semchange
from semchange.cli import app


def test_version_matches_package() -> None:
    """Version matches package."""
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == semchange.__version__
