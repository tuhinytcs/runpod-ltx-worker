from pathlib import Path

import pytest

from worker.config import WorkerConfig
from worker.handler import LTXWorker

MP4 = b"\x00\x00\x00\x18ftypisomtest"


def config(tmp_path: Path) -> WorkerConfig:
    return WorkerConfig(
        model_dir=tmp_path,
        detailing_lora_path=tmp_path / "detailing.safetensors",
        offload_mode="none",
        s3_bucket="test-bucket",
        s3_access_key_id="test-access",
        s3_secret_access_key="test-secret",
        s3_endpoint_url=None,
        s3_presign_endpoint_url=None,
        s3_region="us-east-1",
        s3_key_prefix="videos",
        s3_url_expiry_seconds=86400,
    )


def request_payload():
    return {
        "task": "text_to_video",
        "model": "ltx-2-5-fast",
        "prompt": "Test",
        "duration": 10,
        "resolution": "720p",
        "aspect_ratio": "16:9",
        "fps": 24,
        "generate_audio": False,
    }


class FakeEngine:
    def __init__(self):
        self.requests = []

    def generate(self, request, output_path):
        self.requests.append(request)
        output_path.write_bytes(MP4)


class FakeStorage:
    def __init__(self):
        self.uploaded = None

    def upload(self, video_path):
        self.uploaded = video_path.read_bytes()
        return "https://storage.example/video.mp4?signature=token"


def test_handler_runs_generation_uploads_mp4_and_returns_video_contract(tmp_path):
    engine = FakeEngine()
    storage = FakeStorage()
    worker = LTXWorker(
        config(tmp_path),
        engine=engine,
        storage=storage,
        temporary_directory=tmp_path,
    )

    result = worker.handle({"id": "job-1", "input": request_payload()})

    assert storage.uploaded == MP4
    assert engine.requests[0].generate_audio is False
    assert result == {
        "video_url": "https://storage.example/video.mp4?signature=token",
        "model": "ltx-2-5-fast",
        "duration": 10,
        "fps": 24,
        "resolution": "720p",
        "aspect_ratio": "16:9",
    }
    assert list(tmp_path.iterdir()) == []


def test_handler_fails_on_missing_job_id_or_invalid_input(tmp_path):
    worker = LTXWorker(config(tmp_path), engine=FakeEngine(), storage=FakeStorage())

    with pytest.raises(ValueError, match="non-empty id"):
        worker.handle({"input": request_payload()})
    invalid_input = request_payload()
    invalid_input["prompt"] = ""
    with pytest.raises(ValueError, match="non-empty string"):
        worker.handle({"id": "job-2", "input": invalid_input})
