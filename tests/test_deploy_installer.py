"""Regression tests for the systemd system-unit installer."""

from __future__ import annotations

import getpass
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
INSTALLER = REPO / "deploy" / "install-system-service.sh"


def _render(env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(INSTALLER), "--render-only", str(REPO)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )


def test_installer_retargets_user_and_group_not_only_paths() -> None:
    result = _render()
    assert result.returncode == 0, result.stderr
    user = getpass.getuser()
    rendered = result.stdout

    assert f"User={user}\n" in rendered
    assert f"Group={user}\n" in rendered
    assert "/home/researcher" not in rendered
    assert "User=researcher" not in rendered
    assert "Group=researcher" not in rendered
    assert f"/home/{user}/deep_research" in rendered
    assert "--no-proxy-headers" in rendered
    assert "--no-access-log" in rendered


def test_installer_rejects_nonexistent_service_user() -> None:
    result = _render({"PATH": "/usr/bin:/bin", "SUDO_USER": "no-such-service-user"})
    assert result.returncode != 0
    assert "Service user does not exist: no-such-service-user" in result.stderr
    assert "User=no-such-service-user" not in result.stdout
