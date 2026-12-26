import sys
import subprocess
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from worker.engine import LTXVideoEngine


def test_run_pipeline_uses_torch_inference_mode(monkeypatch):
    inference_mode_active = False

    @contextmanager
    def inference_mode():
        nonlocal inference_mode_active
        inference_mode_active = True
        try:
            yield
        finally:
            inference_mode_active = False

    fake_torch = SimpleNamespace(inference_mode=inference_mode)
    fake_ltx_pipelines = ModuleType("ltx_pipelines")
    fake_utils = ModuleType("ltx_pipelines.utils")
    fake_types = ModuleType("ltx_pipelines.utils.types")
    fake_types.ImageConditioningInput = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "ltx_pipelines", fake_ltx_pipelines)
    monkeypatch.setitem(sys.modules, "ltx_pipelines.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "ltx_pipelines.utils.types", fake_types)

    class FakePipeline:
        def __call__(self, **kwargs):
            assert inference_mode_active
            return kwargs

    request = SimpleNamespace(
        prompt="test",
        width_height=(1280, 704),
        fps=24,
        num_frames=145,
    )
    result = LTXVideoEngine._run_pipeline(FakePipeline(), request, None)

    assert result["num_frames"] == 145
    assert not inference_mode_active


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
