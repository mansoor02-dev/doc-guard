#!/usr/bin/env python3
"""Start DocGuard's local development services in separate terminals."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
POSTGRES_READY_TIMEOUT_SECONDS = 90
SERVICES = (
    ("PostgreSQL logs", ["docker", "compose", "logs", "--follow", "postgres"]),
    (
        "DocGuard API",
        ["uv", "run", "uvicorn", "app.main:app", "--reload", "--host", "127.0.0.1", "--port", "8000"],
    ),
    ("DocGuard worker", ["uv", "run", "python", "-m", "app.worker"]),
    ("DocGuard dashboard", ["uv", "run", "streamlit", "run", "streamlit_app.py"]),
)


def _ps_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _launch_terminal(title: str, command: list[str], windows_terminal: str | None) -> None:
    powershell = shutil.which("powershell.exe")
    if powershell is None:
        raise FileNotFoundError("Windows PowerShell was not found.")

    command_text = " ".join(_ps_quote(part) for part in command)
    script = (
        f"$Host.UI.RawUI.WindowTitle = {_ps_quote(title)}; "
        f"Set-Location -LiteralPath {_ps_quote(str(ROOT))}; "
        f"& {command_text}"
    )
    if windows_terminal:
        subprocess.Popen(
            [
                windows_terminal,
                "-w",
                "0",
                "new-tab",
                "--title",
                title,
                powershell,
                "-NoExit",
                "-NoLogo",
                "-Command",
                script,
            ],
            cwd=ROOT,
        )
    else:
        subprocess.Popen(
            [powershell, "-NoExit", "-NoLogo", "-Command", script],
            cwd=ROOT,
            creationflags=subprocess.CREATE_NEW_CONSOLE,
        )


def _wait_for_postgres() -> None:
    deadline = time.monotonic() + POSTGRES_READY_TIMEOUT_SECONDS
    ready_check = [
        "docker",
        "compose",
        "exec",
        "-T",
        "postgres",
        "pg_isready",
        "-h",
        "localhost",
        "-U",
        "postgres",
        "-d",
        "postgres",
    ]
    print("Waiting for PostgreSQL to become ready…", flush=True)
    while time.monotonic() < deadline:
        result = subprocess.run(
            ready_check,
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if result.returncode == 0:
            return
        time.sleep(2)
    raise TimeoutError("PostgreSQL did not become ready within 90 seconds.")


def start_local_development() -> None:
    if os.name != "nt":
        raise RuntimeError("This launcher opens Windows terminal tabs and requires Windows.")
    for executable in ("docker", "uv"):
        if shutil.which(executable) is None:
            raise FileNotFoundError(f"{executable} was not found on PATH.")

    env_file = ROOT / ".env"
    if not env_file.exists():
        shutil.copyfile(ROOT / ".env.example", env_file)
        print("Created .env from .env.example.")

    subprocess.run(["uv", "sync"], cwd=ROOT, check=True)
    subprocess.run(["docker", "compose", "up", "--detach", "postgres"], cwd=ROOT, check=True)
    _wait_for_postgres()

    windows_terminal = shutil.which("wt.exe")
    for title, command in SERVICES:
        _launch_terminal(title, command, windows_terminal)
        print(f"Started terminal: {title}")

    print("\nDocGuard is starting. The API is at http://localhost:8000.")
    print("Stop service terminals with Ctrl+C; stop PostgreSQL with 'docker compose stop postgres'.")


def main() -> int:
    try:
        start_local_development()
    except (FileNotFoundError, OSError, subprocess.CalledProcessError, TimeoutError, RuntimeError) as error:
        print(f"Could not start local DocGuard services: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
