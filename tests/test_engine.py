import subprocess
from pathlib import Path

import pytest

from worker.engine import LTXVideoEngine


def test_strip_audio_remuxes_mp4_without_reencoding_video(tmp_path, monkeypatch):
    video_path = tmp_path / "generated.mp4"
    video_path.write_bytes(b"\x00\x00\x00\x18ftypisomwith-audio")
    calls = []

    def fake_ffmpeg(command, *, check, capture_output, text):
        calls.append(command)
        Path(command[-1]).write_bytes(b"\x00\x00\x00\x18ftypisomsilent")
        assert check is True
        assert capture_output is True
        assert text is True

    monkeypatch.setattr(subprocess, "run", fake_ffmpeg)

    LTXVideoEngine._strip_audio(video_path)

    assert video_path.read_bytes() == b"\x00\x00\x00\x18ftypisomsilent"
    assert "-c:v" in calls[0]
    assert calls[0][calls[0].index("-c:v") + 1] == "copy"
    assert "-an" in calls[0]
    assert not (tmp_path / "generated.silent.mp4").exists()


def test_strip_audio_surfaces_ffmpeg_failure_and_keeps_source(tmp_path, monkeypatch):
    video_path = tmp_path / "generated.mp4"
    original = b"\x00\x00\x00\x18ftypisomwith-audio"
    video_path.write_bytes(original)

    def fail_ffmpeg(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args[0], stderr="invalid video")

    monkeypatch.setattr(subprocess, "run", fail_ffmpeg)

    with pytest.raises(RuntimeError, match="invalid video"):
        LTXVideoEngine._strip_audio(video_path)

    assert video_path.read_bytes() == original
    assert not (tmp_path / "generated.silent.mp4").exists()
