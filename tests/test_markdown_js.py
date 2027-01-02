"""Runs the vanilla-JS unit tests (markdown parser, theme bootstrap) under node:test."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_vanilla_js_modules():
    result = subprocess.run(
        [
            "node",
            "--test",
            "tests/webui/markdown.test.mjs",
            "tests/webui/theme-init.test.mjs",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"node --test failed:\n{result.stdout}\n{result.stderr}"
