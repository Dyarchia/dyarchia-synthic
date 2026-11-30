"""Paths the model is shown must be pasteable into its shell, and the file tools accept every spelling."""

from __future__ import annotations

import asyncio
import dataclasses
from datetime import datetime, timezone
from pathlib import Path

import pytest
from test_loop import make_policy, project
from test_proc import uses_powershell

from synthic import proc
from synthic.prompt import build_system
from synthic.sandbox import HostSandbox
from synthic.tools.files import ReadTool
from synthic.tools.jobs import JobManager
from synthic.tools.sh import ShTool
from synthic.types import EnvironmentSettings, ToolContext

BASH = EnvironmentSettings(shell=("C:/Program Files/Git/bin/bash.exe", "-c"))
POWERSHELL = EnvironmentSettings(shell=("powershell", "-NoProfile", "-Command"))
windows_only = pytest.mark.skipif(not proc.IS_WINDOWS, reason="Windows paths")


def as_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proc, "IS_WINDOWS", True)


def test_msys_drive_paths_become_windows_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    as_windows(monkeypatch)
    assert proc.native_path("/c/Users/x") == "C:/Users/x"
    assert proc.native_path("/d") == "D:/"
    assert proc.native_path(r"C:\Users\x") == r"C:\Users\x"
    assert proc.native_path("C:/Users/x") == "C:/Users/x"
    assert proc.native_path("src/c/x") == "src/c/x"
    assert proc.native_path("/cc/x") == "/cc/x"


def test_posix_never_rewrites_a_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proc, "IS_WINDOWS", False)
    assert proc.native_path("/c/Users/x") == "/c/Users/x"
    assert proc.shell_path("/home/a/b", BASH) == "/home/a/b"


def test_bash_on_windows_shows_forward_slashes_only_for_bash(monkeypatch: pytest.MonkeyPatch) -> None:
    as_windows(monkeypatch)
    raw = r"C:\Users\Usuario\Downloads"
    assert proc.shell_path(raw, BASH) == "C:/Users/Usuario/Downloads"
    assert proc.shell_path(raw, POWERSHELL) == raw
    sh = EnvironmentSettings(shell=("sh", "-c"))
    assert proc.shell_path(raw, sh) == "C:/Users/Usuario/Downloads"


def prompt_for(tmp_path: Path, settings: EnvironmentSettings, folder: Path) -> str:
    policy = make_policy(tmp_path, {}).policy
    policy = dataclasses.replace(policy, environment=settings)
    at = datetime(2026, 11, 23, 9, 5, tzinfo=timezone.utc)
    return "".join(build_system(policy, policy.roles["lead"], folder, ["done", "sh", "edit"], now=at))


def test_prompt_paths_on_windows_with_bash_with_powershell_and_on_posix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = project(tmp_path)
    folder_text = str(folder)
    monkeypatch.setattr(proc, "IS_WINDOWS", True)
    bash = prompt_for(tmp_path, BASH, folder)
    assert f"Working folder: {folder_text.replace(chr(92), '/')}\n" in bash
    assert "Memory folder: " in bash and "\\" not in bash.split("Working folder: ")[1].split("\n")[0]
    memory_line = bash.split("Memory folder: ")[1].split("\n")[0]
    assert "\\" not in memory_line
    power = prompt_for(tmp_path, POWERSHELL, folder)
    assert f"Working folder: {folder_text}\n" in power
    monkeypatch.setattr(proc, "IS_WINDOWS", False)
    posix = prompt_for(tmp_path, BASH, folder)
    assert f"Working folder: {folder_text}\n" in posix
    assert "Commands run as: " in bash and "bash.exe" in bash


def test_host_sandbox_accepts_every_spelling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    as_windows(monkeypatch)
    sandbox = HostSandbox(BASH)
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    drive = tmp_path.drive
    if not drive:
        pytest.skip("needs a drive letter")
    posix = tmp_path.as_posix()
    msys = f"/{drive[0].lower()}{posix[2:]}/a.txt"
    forms = [f"{posix}/a.txt", f"{tmp_path}{chr(92)}a.txt", msys, "a.txt"]
    hosts = {sandbox.locate(form, tmp_path).host for form in forms}
    assert hosts == {(tmp_path / "a.txt").resolve()}
    assert sandbox.locate("a.txt", tmp_path).shown == (tmp_path / "a.txt").resolve().as_posix()


@windows_only
def test_read_tool_accepts_each_spelling(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hello\n", encoding="utf-8")
    posix = tmp_path.as_posix()
    msys = f"/{tmp_path.drive[0].lower()}{posix[2:]}"
    for form in (f"{posix}/a.txt", f"{tmp_path}{chr(92)}a.txt", f"{msys}/a.txt"):
        ctx = ToolContext("t", tmp_path, {}, 30.0, asyncio.Event())
        result = asyncio.run(ReadTool().run({"path": form}, ctx))
        assert not result.is_error and result.text.endswith("1: hello"), form


@windows_only
def test_sh_can_cd_into_the_working_folder_as_the_prompt_prints_it(tmp_path: Path) -> None:
    folder = tmp_path / "work folder"
    folder.mkdir()
    (folder / "marker.txt").write_text("found", encoding="utf-8")
    settings = EnvironmentSettings()
    if uses_powershell(settings):
        pytest.skip("this machine has no bash")
    shown = HostSandbox(settings).shown(folder.resolve())
    assert "\\" not in shown

    async def scenario() -> str:
        jobs = JobManager(tmp_path / "jobs")
        try:
            ctx = ToolContext("t", tmp_path, {}, 30.0, asyncio.Event())
            result = await ShTool(settings, jobs).run({"command": f'cd "{shown}" && cat marker.txt'}, ctx)
        finally:
            await jobs.close()
        return result.text

    assert "found" in asyncio.run(scenario())
