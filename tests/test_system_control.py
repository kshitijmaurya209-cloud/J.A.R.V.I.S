"""Unit tests for Windows full system control helpers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from jarvis import system_control


def test_system_status_summary_returns_cpu_mem_disk() -> None:
    summary = system_control.get_system_status_summary()
    assert "CPU usage is" in summary
    assert "memory usage is" in summary
    assert "disk is" in summary


def test_set_volume_percent_clamps(monkeypatch) -> None:
    fake_vol = MagicMock()
    monkeypatch.setattr(system_control, "_get_volume_interface", lambda: fake_vol)

    msg = system_control.set_volume_percent(140)
    assert "100 percent" in msg
    fake_vol.SetMasterVolumeLevelScalar.assert_called_with(1.0, None)

    msg2 = system_control.set_volume_percent(-20)
    assert "0 percent" in msg2
    fake_vol.SetMasterVolumeLevelScalar.assert_called_with(0.0, None)


def test_open_application_unknown_graceful() -> None:
    ok, msg = system_control.open_application("definitely_nonexistent_app_xyz_12345")
    assert ok is False
    assert "could not find" in msg.lower()


def test_file_and_folder_helpers(tmp_path: Path) -> None:
    folder = tmp_path / "jarvis_test_dir"
    assert "Created folder" in system_control.create_folder(str(folder))
    assert folder.is_dir()

    f = folder / "hello.txt"
    assert "Created file" in system_control.create_file(str(f), content="hi")
    assert f.read_text(encoding="utf-8") == "hi"

    listing = system_control.list_files(str(folder))
    assert "hello.txt" in listing

    assert "Deleted" in system_control.delete_path(str(f))
    assert not f.exists()


def test_process_and_network_summary() -> None:
    procs = system_control.list_top_processes(limit=3)
    assert "Top memory processes:" in procs
    net = system_control.get_network_status()
    assert "local IP" in net


def test_hardware_report_and_extended_file_ops(tmp_path: Path) -> None:
    hw = system_control.get_hardware_report()
    assert "logical CPUs" in hw
    assert "RAM" in hw

    src = tmp_path / "sample_notes.txt"
    src.write_text("alpha beta gamma", encoding="utf-8")
    assert "sample_notes.txt" in system_control.search_files("sample_notes", root=str(tmp_path))
    assert "alpha beta gamma" in system_control.read_text_file(str(src))

    dst = tmp_path / "renamed_notes.txt"
    assert "Moved sample_notes.txt" in system_control.move_or_rename_path(str(src), str(dst))
    assert dst.is_file()

    sub = tmp_path / "bundle"
    sub.mkdir()
    (sub / "a.txt").write_text("123", encoding="utf-8")
    assert "Created zip archive bundle.zip" in system_control.zip_folder(str(sub))
    assert (tmp_path / "bundle.zip").is_file()
